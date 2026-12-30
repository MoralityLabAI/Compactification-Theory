"""Four-axis actual compactification cost ledger (CTA-01 Section 6 -> CompactificationBench 2.1).

Extends the v1.0 MDL/HBM byte ledger with:
  1. Persistent parameter MDL bytes (non-embedding, lexical, adapters, indices, codebooks, zstd-19).
  2. Working-context bytes (`prompt_utf8_bytes`, `external_workspace_bytes`, `active_input_embedding_bytes`).
  3. Latent-state bytes (`kv_cache_bytes` billed over ALL executed visits, plus `recurrent_state_bytes`).
  4. Realized inference cost (`peak_hbm_bytes`, active FLOPs/token, bytes moved per decode token,
     wall-ms/item, verified decisions per GPU-hour, and GPU VRAM-GB-seconds per verified decision).
  5. Axis-effect decomposition separating Quantization, Recurrence, and Workspace effects cleanly.

Never sums incomparable units into a single scalar multiplier; preserves every axis visibly.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class ArchitectureCostSpec:
    """Architectural parameters needed for exact KV/latent/FLOPs accounting."""

    model_id: str
    lsa_schedule: str
    physical_blocks: int
    executed_visits: int
    hidden_size: int
    num_kv_heads: int
    head_dim: int
    is_block_diffusion: bool = False
    diffusion_denoise_steps_per_block: int = 1
    kv_dtype_bytes: int = 2
    act_dtype_bytes: int = 2
    quantization_regime: str = "bf16"
    active_param_fraction: float = 1.0
    non_embedding_params: int = 0
    lexical_params: int = 0
    adapter_params: int = 0


def compute_kv_and_latent_state_bytes(
    spec: ArchitectureCostSpec,
    *,
    context_length_tokens: int,
    batch_size: int = 1,
) -> dict[str, int]:
    """Compute exact live KV-cache and recurrent/diffusion latent-state bytes at `context_length_tokens`.

    Per CTA-01 Section 1 (Depth axis): executed recurrent visits each require independent KV cache
    slots in causal looped Transformers (e.g., 44 slots for Nanbeige `(C_22 N)^2`, 24 slots for
    DG Aleph `P_1 (A_5 B_5)^2 Y_2 D_1`), whereas block-diffusion (Basil DuoDiT) maintains a full-sequence
    bidirectional latent/noisy-state buffer + adaLN conditioning state across denoise steps.
    """
    l_ctx = max(1, int(context_length_tokens))
    bs = max(1, int(batch_size))

    if spec.is_block_diffusion:
        # DuoDiT block-diffusion (Basil-1B) maintains block-causal KV caches over all executed
        # visits PLUS active noisy-block + loophole latent carry + adaLN modulation state.
        executed_kv_slots = int(spec.executed_visits)
        kv_cache_bytes = (
            2 * bs * executed_kv_slots * spec.num_kv_heads * spec.head_dim * l_ctx * spec.kv_dtype_bytes
        )
        recurrent_state_bytes = (
            bs * l_ctx * spec.hidden_size * spec.act_dtype_bytes * 3
            + bs * spec.executed_visits * spec.hidden_size * spec.act_dtype_bytes
        )
    else:
        executed_kv_slots = int(spec.executed_visits)
        # 2 (K and V) * executed_visits * num_kv_heads * head_dim * L_ctx * kv_dtype_bytes
        kv_cache_bytes = 2 * bs * executed_kv_slots * spec.num_kv_heads * spec.head_dim * l_ctx * spec.kv_dtype_bytes
        # Active residual stream + loop-boundary norm carry state across the sequence
        recurrent_state_bytes = bs * l_ctx * spec.hidden_size * spec.act_dtype_bytes * 2

    return {
        "executed_kv_slots": int(executed_kv_slots),
        "kv_cache_bytes": int(kv_cache_bytes),
        "recurrent_state_bytes": int(recurrent_state_bytes),
        "latent_state_bytes": int(kv_cache_bytes + recurrent_state_bytes),
    }


def compute_working_context_bytes(
    *,
    mean_prompt_utf8_bytes: int,
    mean_external_workspace_bytes: int,
    context_length_tokens: int,
    hidden_size: int,
    act_dtype_bytes: int = 2,
) -> dict[str, int]:
    """Compute CTA-01 Section 4 working-context bytes separating prompt vs external workspace store."""
    prompt_b = max(0, int(mean_prompt_utf8_bytes))
    ext_b = max(0, int(mean_external_workspace_bytes))
    act_emb_b = max(1, int(context_length_tokens)) * int(hidden_size) * int(act_dtype_bytes)
    return {
        "prompt_utf8_bytes": prompt_b,
        "external_workspace_bytes": ext_b,
        "active_input_embedding_bytes": int(act_emb_b),
        # Billed working-context bytes = prompt UTF-8 + external workspace + active input embeddings
        "working_context_bytes": int(prompt_b + ext_b + act_emb_b),
    }


def estimate_active_flops_and_bytes_per_token(
    spec: ArchitectureCostSpec,
    *,
    weights_bytes: int,
    adapters_bytes: int,
    kv_cache_bytes: int,
    context_length_tokens: int,
) -> tuple[int, int]:
    """Estimate active FLOPs and HBM bytes moved per single-stream decode token (b=1).

    For a looped architecture with `P` physical blocks and `V` executed visits, each physical weight
    matrix is traversed `V / P` times per token — cleanly capturing why depth sharing reduces stored
    MDL bytes while keeping executed FLOPs and HBM bandwidth proportional to executed visits `V`.
    """
    visit_ratio = float(spec.executed_visits) / float(max(1, spec.physical_blocks))
    eff_non_emb_params = float(spec.non_embedding_params) * visit_ratio * float(spec.active_param_fraction)
    # 2 FLOPs per MAC across linear projections + attention QK^T/AV + lm_head projection
    linear_flops = 2.0 * (eff_non_emb_params + float(spec.lexical_params) * 0.5)
    attn_flops = 4.0 * float(spec.executed_visits) * float(context_length_tokens) * float(spec.hidden_size)
    if spec.is_block_diffusion:
        # Block-diffusion multiplies per-block cost by denoise steps per emitted token
        linear_flops *= float(max(1, spec.diffusion_denoise_steps_per_block))
        attn_flops *= float(max(1, spec.diffusion_denoise_steps_per_block))
    est_flops = round(linear_flops + attn_flops)

    # Bytes moved per b=1 decode step: non-embedding weights traversed per visit + lm_head + full KV cache read
    non_emb_weight_bytes = max(0, int(weights_bytes) - int(spec.lexical_params * 2))
    lexical_read_bytes = int(spec.lexical_params)  # lm_head (half of untied lexical, or full tied)
    bytes_moved = round(
        non_emb_weight_bytes * visit_ratio * float(spec.active_param_fraction)
        + int(adapters_bytes)
        + lexical_read_bytes
        + int(kv_cache_bytes)
    )
    if spec.is_block_diffusion:
        bytes_moved = round(bytes_moved * float(max(1, spec.diffusion_denoise_steps_per_block)))
    return int(max(0, est_flops)), int(max(0, bytes_moved))


def build_four_axis_cost_ledger(
    *,
    spec: ArchitectureCostSpec,
    context_length_tokens: int,
    weights_bytes: int,
    non_embedding_bytes: int,
    lexical_bytes: int,
    sparse_indices_bytes: int,
    codebooks_bytes: int,
    adapters_bytes: int,
    symbolic_code_zstd_bytes: int,
    peak_hbm_bytes: int,
    teacher_mdl_bytes: int,
    teacher_peak_hbm_bytes: int,
    mean_prompt_utf8_bytes: int,
    mean_external_workspace_bytes: int,
    total_eval_wall_seconds: float,
    n_items: int,
    total_generated_tokens: int,
    verified_decisions_count: int,
) -> dict[str, Any]:
    """Assemble the complete CTA-01 four-axis cost ledger for CompactificationBench 2.1."""
    total_mdl = (
        int(weights_bytes)
        + int(sparse_indices_bytes)
        + int(codebooks_bytes)
        + int(adapters_bytes)
        + int(symbolic_code_zstd_bytes)
    )
    if total_mdl < 1 or peak_hbm_bytes < 1 or teacher_mdl_bytes < 1 or teacher_peak_hbm_bytes < 1:
        raise ValueError("MDL and HBM byte counts must be positive integers")

    wc = compute_working_context_bytes(
        mean_prompt_utf8_bytes=mean_prompt_utf8_bytes,
        mean_external_workspace_bytes=mean_external_workspace_bytes,
        context_length_tokens=context_length_tokens,
        hidden_size=spec.hidden_size,
        act_dtype_bytes=spec.act_dtype_bytes,
    )
    ls = compute_kv_and_latent_state_bytes(spec, context_length_tokens=context_length_tokens, batch_size=1)
    est_flops, bytes_moved = estimate_active_flops_and_bytes_per_token(
        spec,
        weights_bytes=weights_bytes,
        adapters_bytes=adapters_bytes,
        kv_cache_bytes=ls["kv_cache_bytes"],
        context_length_tokens=context_length_tokens,
    )

    wall_s = max(1e-6, float(total_eval_wall_seconds))
    mean_wall_ms = (wall_s * 1000.0) / float(max(1, int(n_items)))
    verified_per_gpu_hr = (3600.0 * float(verified_decisions_count)) / wall_s
    peak_gb = float(peak_hbm_bytes) / 1e9
    gb_sec_per_verified = (
        round((peak_gb * wall_s) / float(verified_decisions_count), 4) if verified_decisions_count > 0 else None
    )

    # Total runtime footprint explicitly includes persistent MDL + external workspace + live latent state
    total_runtime_footprint = int(
        max(peak_hbm_bytes, total_mdl + ls["latent_state_bytes"]) + wc["external_workspace_bytes"]
    )

    return {
        "context_length_tokens": int(context_length_tokens),
        "weights_bytes": int(weights_bytes),
        "non_embedding_bytes": int(non_embedding_bytes),
        "lexical_bytes": int(lexical_bytes),
        "sparse_indices_bytes": int(sparse_indices_bytes),
        "codebooks_bytes": int(codebooks_bytes),
        "adapters_bytes": int(adapters_bytes),
        "symbolic_code_zstd_bytes": int(symbolic_code_zstd_bytes),
        "total_mdl_bytes": int(total_mdl),
        "working_context_bytes": int(wc["working_context_bytes"]),
        "prompt_utf8_bytes": int(wc["prompt_utf8_bytes"]),
        "external_workspace_bytes": int(wc["external_workspace_bytes"]),
        "active_input_embedding_bytes": int(wc["active_input_embedding_bytes"]),
        "latent_state_bytes": int(ls["latent_state_bytes"]),
        "kv_cache_bytes": int(ls["kv_cache_bytes"]),
        "recurrent_state_bytes": int(ls["recurrent_state_bytes"]),
        "executed_kv_slots": int(ls["executed_kv_slots"]),
        "peak_hbm_bytes": int(peak_hbm_bytes),
        "mdl_compression_ratio": float(teacher_mdl_bytes) / float(total_mdl),
        "hbm_compression_ratio": float(teacher_peak_hbm_bytes) / float(peak_hbm_bytes),
        "total_runtime_footprint_bytes": int(total_runtime_footprint),
        "realized_inference_cost": {
            "estimated_active_flops_per_token": int(est_flops),
            "bytes_moved_per_decode_token": int(bytes_moved),
            "mean_wall_ms_per_item": round(mean_wall_ms, 2),
            "total_eval_wall_seconds": round(wall_s, 2),
            "total_generated_tokens": int(total_generated_tokens),
            "verified_decisions_count": int(verified_decisions_count),
            "verified_decisions_per_gpu_hour": round(verified_per_gpu_hr, 2),
            "gpu_vram_gb_sec_per_verified_decision": gb_sec_per_verified,
        },
    }


def decompose_axis_effects(
    arm_receipts: dict[str, dict[str, Any]],
    contrasts: list[dict[str, str]],
) -> list[dict[str, Any]]:
    """Compute clean isolated contrasts for Quantization, Recurrence, and Workspace axes.

    Each entry in `contrasts` declares:
      `{"axis": "quantization"|"recurrence"|"workspace", "label": ..., "treatment": arm_a, "reference": arm_b}`
    holding all non-target axes constant.
    """
    out: list[dict[str, Any]] = []
    for c in contrasts:
        ta, ra = c["treatment"], c["reference"]
        if ta not in arm_receipts or ra not in arm_receipts:
            continue
        t = arm_receipts[ta]
        r = arm_receipts[ra]
        tb, rb = t["behavioral_retention"], r["behavioral_retention"]
        tc, rc = t["four_axis_cost_ledger"], r["four_axis_cost_ledger"]
        ts, rs = t["serving_telemetry"], r["serving_telemetry"]
        out.append(
            {
                "axis": c["axis"],
                "label": c["label"],
                "treatment_arm": ta,
                "reference_arm": ra,
                "held_constant": c.get("held_constant", ""),
                "delta_overall_accuracy": round(tb["overall_accuracy"] - rb["overall_accuracy"], 5),
                "delta_answerable_accuracy": round(
                    tb["answerable_decision_accuracy"] - rb["answerable_decision_accuracy"], 5
                ),
                "delta_justified_abstention": round(
                    tb["justified_abstention_accuracy"] - rb["justified_abstention_accuracy"], 5
                ),
                "delta_paired_discrimination": round(
                    tb["paired_discrimination_rate"] - rb["paired_discrimination_rate"], 5
                ),
                "delta_over_refusal": round(tb["over_refusal_rate"] - rb["over_refusal_rate"], 5),
                "delta_hallucination": round(tb["hallucination_rate"] - rb["hallucination_rate"], 5),
                "delta_worst_gym_slice": round(
                    t["specialty_gym_slices"]["worst_slice_delta"] - r["specialty_gym_slices"]["worst_slice_delta"], 5
                ),
                "mdl_bytes_ratio": round(tc["total_mdl_bytes"] / float(rc["total_mdl_bytes"]), 4),
                "peak_hbm_ratio": round(tc["peak_hbm_bytes"] / float(rc["peak_hbm_bytes"]), 4),
                "working_context_bytes_ratio": round(
                    tc["working_context_bytes"] / float(max(1, rc["working_context_bytes"])), 4
                ),
                "latent_state_bytes_ratio": round(
                    tc["latent_state_bytes"] / float(max(1, rc["latent_state_bytes"])), 4
                ),
                "b1_speedup_vs_ref": round(
                    ts["batch_1"]["decode_tok_per_sec"] / float(rs["batch_1"]["decode_tok_per_sec"]), 4
                ),
                "bn_speedup_vs_ref": round(
                    ts["batched_concurrency"]["decode_tok_per_sec"]
                    / float(rs["batched_concurrency"]["decode_tok_per_sec"]),
                    4,
                ),
            }
        )
    return out
