"""CB22-BLC Extended Compression & External Symbolic Resource Accounting Ledger.

Cleanly separates three independent neural compression axes PLUS an explicit
External Symbolic Substrate cost axis (NEVER treating format repair, extraction,
exact solving, or bounded lattice compaction (BLC) as free):

  1. Axis 1 -- Weight Precision (`weight_precision`: bf16 | nf4 | q4_npu)
  2. Axis 2 -- Recurrent Visits (`recurrent_visits`: physical_blocks, executed_visits,
     visit_ratio, KV/recurrent/latent-state bytes, active FLOPs/token)
  3. Axis 3 -- Workspace Size (`workspace_size`: workspace_compact | workspace_full,
     context length, prompt UTF-8, external workspace, active input embeddings)
  4. Axis 4 -- External Symbolic Substrate (`external_symbolic_cost`:
     none | format_only_repair | exact_solver | confidence_weighted_exact | bounded_blc,
     canonical zstd -19 source bytes, extraction/solver/compile latencies,
     solver calls, nodes explored, BLC compaction steps, peak RSS, and declared
     CPU-op-to-GFLOP equivalence).

Extends CB21 (`cost_ledger.py`) without modifying CB21 semantics, conforms directly to
`cb22_blc.evidence_constraint_decision.v2.2` `#/$defs/resourceCost`, computes cold
(`Q=1`) and amortized (`Q=64`, per BLC-18 Prop. 3) joint cost rollups, returns `None`
for `cost_per_verified_decision` whenever `verified_decisions == 0`, and provides clean
axis-isolation and standalone-vs-hybrid cost comparators.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from compactification_bench.cost_ledger import (
    ArchitectureCostSpec,
    compute_kv_and_latent_state_bytes,
    compute_working_context_bytes,
    estimate_active_flops_and_bytes_per_token,
)
from compactification_bench.scoring import zstd19_byte_length

SCHEMA_VERSION_COST_LEDGER_V22 = "cb22_blc.cost_ledger.v2.2"
DEFAULT_AMORTIZATION_Q = 64

VALID_WEIGHT_PRECISIONS: tuple[str, ...] = ("bf16", "nf4", "q4_npu")
VALID_WORKSPACE_POLICIES: tuple[str, ...] = ("workspace_compact", "workspace_full")
VALID_SYMBOLIC_MODES: tuple[str, ...] = (
    "none",
    "format_only_repair",
    "exact_solver",
    "confidence_weighted_exact",
    "bounded_blc",
)
SOLVER_REQUIRED_MODES: frozenset[str] = frozenset(
    {"exact_solver", "confidence_weighted_exact", "bounded_blc"}
)

_MODULE_BOUNDARY = b"\n# --- CB22_SYMBOLIC_MODULE_BOUNDARY ---\n"
_EPS = 1e-12


@dataclass(frozen=True)
class SymbolicComputeEquivalence:
    """Declared CPU-op-to-GFLOP equivalence model for external symbolic substrates.

    Billed symbolic compute equals ``max(time_based_gflops, op_floor_gflops)`` so that:
      - Real CPU wall-time is converted transparently at a declared single-core AVX2
        sustained throughput rate (default 50.0 GFLOP/s = 0.05 GFLOP/ms).
      - Fast sub-millisecond symbolic invocations are floored by explicit per-operation
        cost constants and NEVER round down to 0.0 GFLOPs when work was performed.
    """

    host_single_core_gflops_per_sec: float = 50.0
    gflops_per_extraction_call: float = 1.0e-4
    gflops_per_solver_call_overhead: float = 5.0e-5
    gflops_per_solver_node: float = 5.0e-6
    gflops_per_blc_compaction_step: float = 2.5e-5


DEFAULT_SYMBOLIC_COMPUTE_EQUIVALENCE = SymbolicComputeEquivalence()


def zstd_19_code_bytes(source: bytes | str | Path | Sequence[bytes | str | Path]) -> int:
    """Canonical ``zstd -19`` (empty dictionary) compressed byte length for invoked symbolic code.

    Accepts raw bytes, UTF-8 source strings, a ``Path`` to a source file, or a sequence of
    source modules (concatenated deterministically with a path-free boundary marker so local
    filesystem paths are never embedded in the compressed byte count).
    """
    if isinstance(source, (bytes, bytearray)):
        return zstd19_byte_length(bytes(source))
    if isinstance(source, str):
        return zstd19_byte_length(source)
    if isinstance(source, Path):
        return zstd19_byte_length(source.read_bytes())

    chunks: list[bytes] = []
    for item in source:
        if isinstance(item, (bytes, bytearray)):
            chunks.append(bytes(item))
        elif isinstance(item, str):
            chunks.append(item.encode("utf-8"))
        elif isinstance(item, Path):
            chunks.append(item.read_bytes())
        else:
            raise TypeError(f"Unsupported source entry type for zstd_19_code_bytes: {type(item)!r}")
    if not chunks:
        return 0
    return zstd19_byte_length(_MODULE_BOUNDARY.join(chunks))


def compute_symbolic_equiv_gflops(
    *,
    symbolic_mode: str,
    extraction_calls: int,
    extraction_latency_ms: float,
    solver_calls: int,
    solver_latency_ms: float,
    compile_latency_ms: float,
    solver_nodes_explored: int,
    blc_compaction_steps: int,
    equivalence: SymbolicComputeEquivalence = DEFAULT_SYMBOLIC_COMPUTE_EQUIVALENCE,
) -> tuple[float, dict[str, Any]]:
    """Convert external CPU symbolic work into declared equivalent GFLOPs."""
    if symbolic_mode not in VALID_SYMBOLIC_MODES:
        raise ValueError(f"Unknown symbolic_mode {symbolic_mode!r}; expected one of {VALID_SYMBOLIC_MODES}")

    base_spec = asdict(equivalence)
    if symbolic_mode == "none":
        return 0.0, {
            **base_spec,
            "time_based_equiv_gflops": 0.0,
            "op_floor_equiv_gflops": 0.0,
            "selected_rule": "none_mode_zero",
        }

    total_wall_ms = float(extraction_latency_ms) + float(solver_latency_ms) + float(compile_latency_ms)
    time_based = (total_wall_ms / 1000.0) * float(equivalence.host_single_core_gflops_per_sec)
    op_floor = (
        int(extraction_calls) * float(equivalence.gflops_per_extraction_call)
        + int(solver_calls) * float(equivalence.gflops_per_solver_call_overhead)
        + int(solver_nodes_explored) * float(equivalence.gflops_per_solver_node)
        + int(blc_compaction_steps) * float(equivalence.gflops_per_blc_compaction_step)
    )
    equiv = max(time_based, op_floor)
    return round(equiv, 9), {
        **base_spec,
        "time_based_equiv_gflops": round(time_based, 9),
        "op_floor_equiv_gflops": round(op_floor, 9),
        "selected_rule": "max(time_based_equiv_gflops, op_floor_equiv_gflops)",
    }


def build_weight_precision_axis(
    *,
    precision_regime: str,
    total_params: int,
    non_embedding_params: int,
    lexical_params: int,
    adapter_params: int = 0,
    weights_bytes: int,
    adapters_bytes: int = 0,
    sparse_indices_bytes: int = 0,
    codebooks_bytes: int = 0,
) -> dict[str, Any]:
    """Axis 1 -- Weight Precision (`bf16`, `nf4`, `q4_npu`) persistent neural MDL accounting."""
    if precision_regime not in VALID_WEIGHT_PRECISIONS:
        raise ValueError(
            f"Unsupported weight precision_regime {precision_regime!r}; expected one of {VALID_WEIGHT_PRECISIONS}"
        )
    if int(total_params) < 1 or int(weights_bytes) < 1:
        raise ValueError("total_params and weights_bytes must be positive integers")
    for name, val in (
        ("non_embedding_params", non_embedding_params),
        ("lexical_params", lexical_params),
        ("adapter_params", adapter_params),
        ("adapters_bytes", adapters_bytes),
        ("sparse_indices_bytes", sparse_indices_bytes),
        ("codebooks_bytes", codebooks_bytes),
    ):
        if int(val) < 0:
            raise ValueError(f"{name} must be non-negative, got {val}")

    total_mdl_bytes = (
        int(weights_bytes) + int(adapters_bytes) + int(sparse_indices_bytes) + int(codebooks_bytes)
    )
    return {
        "precision_regime": precision_regime,
        "total_params": int(total_params),
        "non_embedding_params": int(non_embedding_params),
        "lexical_params": int(lexical_params),
        "adapter_params": int(adapter_params),
        "weights_bytes": int(weights_bytes),
        "adapters_bytes": int(adapters_bytes),
        "sparse_indices_bytes": int(sparse_indices_bytes),
        "codebooks_bytes": int(codebooks_bytes),
        "total_mdl_bytes": int(total_mdl_bytes),
        "effective_bits_per_param": round((8.0 * float(total_mdl_bytes)) / float(total_params), 4),
    }


def build_recurrent_visits_axis(
    *,
    physical_blocks: int,
    executed_visits: int,
    lsa_schedule: str = "",
    kv_cache_bytes: int | None = None,
    recurrent_state_bytes: int | None = None,
    active_flops_per_token: int | None = None,
    bytes_moved_per_decode_token: int = 0,
    arch_spec: ArchitectureCostSpec | None = None,
    context_length_tokens: int | None = None,
    weights_bytes: int | None = None,
    adapters_bytes: int = 0,
    batch_size: int = 1,
) -> dict[str, Any]:
    """Axis 2 -- Recurrent Visits (executed depth, KV/recurrent latent state, active FLOPs/token).

    Accepts either directly measured KV/recurrent/FLOPs values (e.g. from cached CB21 receipts)
    or an ``ArchitectureCostSpec`` to compute them cleanly via CB21's ``cost_ledger.py``.
    """
    if int(physical_blocks) < 1 or int(executed_visits) < 1:
        raise ValueError("physical_blocks and executed_visits must be >= 1")

    if arch_spec is not None and (
        kv_cache_bytes is None or recurrent_state_bytes is None or active_flops_per_token is None
    ):
        if context_length_tokens is None:
            raise ValueError("context_length_tokens is required when deriving Axis 2 from arch_spec")
        ls = compute_kv_and_latent_state_bytes(
            arch_spec, context_length_tokens=int(context_length_tokens), batch_size=int(batch_size)
        )
        kv_cache_bytes = ls["kv_cache_bytes"] if kv_cache_bytes is None else int(kv_cache_bytes)
        recurrent_state_bytes = (
            ls["recurrent_state_bytes"] if recurrent_state_bytes is None else int(recurrent_state_bytes)
        )
        if active_flops_per_token is None:
            if weights_bytes is None:
                raise ValueError("weights_bytes is required to derive active_flops_per_token from arch_spec")
            est_flops, est_bytes = estimate_active_flops_and_bytes_per_token(
                arch_spec,
                weights_bytes=int(weights_bytes),
                adapters_bytes=int(adapters_bytes),
                kv_cache_bytes=int(kv_cache_bytes),
                context_length_tokens=int(context_length_tokens),
            )
            active_flops_per_token = est_flops
            if bytes_moved_per_decode_token == 0:
                bytes_moved_per_decode_token = est_bytes
        if not lsa_schedule:
            lsa_schedule = arch_spec.lsa_schedule

    if kv_cache_bytes is None or recurrent_state_bytes is None or active_flops_per_token is None:
        raise ValueError(
            "kv_cache_bytes, recurrent_state_bytes, and active_flops_per_token must be provided "
            "or derivable from arch_spec"
        )
    if int(kv_cache_bytes) < 0 or int(recurrent_state_bytes) < 0 or int(active_flops_per_token) < 0:
        raise ValueError("KV, recurrent state, and FLOPs counts must be non-negative")

    latent_state_bytes = int(kv_cache_bytes) + int(recurrent_state_bytes)
    visit_ratio = round(float(executed_visits) / float(physical_blocks), 6)
    return {
        "lsa_schedule": str(lsa_schedule),
        "physical_blocks": int(physical_blocks),
        "executed_visits": int(executed_visits),
        "visit_ratio": float(visit_ratio),
        "kv_cache_bytes": int(kv_cache_bytes),
        "recurrent_state_bytes": int(recurrent_state_bytes),
        "latent_state_bytes": int(latent_state_bytes),
        "active_flops_per_token": int(active_flops_per_token),
        "bytes_moved_per_decode_token": int(bytes_moved_per_decode_token),
    }


def build_workspace_size_axis(
    *,
    workspace_policy: str,
    context_length_tokens: int,
    prompt_utf8_bytes: int,
    external_workspace_bytes: int,
    active_input_embedding_bytes: int | None = None,
    hidden_size: int | None = None,
    act_dtype_bytes: int = 2,
) -> dict[str, Any]:
    """Axis 3 -- Workspace Size (`workspace_compact` vs `workspace_full`) working-context bytes."""
    if workspace_policy not in VALID_WORKSPACE_POLICIES:
        raise ValueError(
            f"Unsupported workspace_policy {workspace_policy!r}; expected one of {VALID_WORKSPACE_POLICIES}"
        )
    if int(context_length_tokens) < 1:
        raise ValueError("context_length_tokens must be >= 1")
    if int(prompt_utf8_bytes) < 0 or int(external_workspace_bytes) < 0:
        raise ValueError("prompt_utf8_bytes and external_workspace_bytes must be non-negative")

    if active_input_embedding_bytes is None:
        if hidden_size is None or int(hidden_size) < 1:
            raise ValueError("hidden_size must be provided when active_input_embedding_bytes is omitted")
        wc = compute_working_context_bytes(
            mean_prompt_utf8_bytes=int(prompt_utf8_bytes),
            mean_external_workspace_bytes=int(external_workspace_bytes),
            context_length_tokens=int(context_length_tokens),
            hidden_size=int(hidden_size),
            act_dtype_bytes=int(act_dtype_bytes),
        )
        return {
            "workspace_policy": workspace_policy,
            "context_length_tokens": int(context_length_tokens),
            "prompt_utf8_bytes": int(wc["prompt_utf8_bytes"]),
            "external_workspace_bytes": int(wc["external_workspace_bytes"]),
            "active_input_embedding_bytes": int(wc["active_input_embedding_bytes"]),
            "working_context_bytes": int(wc["working_context_bytes"]),
        }

    if int(active_input_embedding_bytes) < 0:
        raise ValueError("active_input_embedding_bytes must be non-negative")
    working_context_bytes = (
        int(prompt_utf8_bytes) + int(external_workspace_bytes) + int(active_input_embedding_bytes)
    )
    return {
        "workspace_policy": workspace_policy,
        "context_length_tokens": int(context_length_tokens),
        "prompt_utf8_bytes": int(prompt_utf8_bytes),
        "external_workspace_bytes": int(external_workspace_bytes),
        "active_input_embedding_bytes": int(active_input_embedding_bytes),
        "working_context_bytes": int(working_context_bytes),
    }


def build_external_symbolic_axis(
    *,
    symbolic_mode: str,
    symbolic_code_zstd_bytes: int | None = None,
    symbolic_code_source: bytes | str | Path | Sequence[bytes | str | Path] | None = None,
    extraction_calls: int = 0,
    extraction_latency_ms: float = 0.0,
    solver_calls: int = 0,
    solver_latency_ms: float = 0.0,
    compile_latency_ms: float = 0.0,
    solver_nodes_explored: int = 0,
    blc_compaction_steps: int = 0,
    solver_peak_rss_bytes: int = 0,
    symbolic_compute_equiv_gflops: float | None = None,
    equivalence: SymbolicComputeEquivalence = DEFAULT_SYMBOLIC_COMPUTE_EQUIVALENCE,
) -> dict[str, Any]:
    """Axis 4 -- External Symbolic Substrate cost (NEVER zero when symbolic work is used).

    Enforces two strict anti-free-lunch accounting invariants:
      1. Under ``symbolic_mode == "none"``, every external symbolic count/byte/latency/compute
         field MUST be identically zero (no smuggled repair/solver work).
      2. Under any active symbolic mode (``format_only_repair``, ``exact_solver``,
         ``confidence_weighted_exact``, ``bounded_blc``), canonical ``symbolic_code_zstd_bytes``,
         total symbolic calls, total symbolic latency, ``solver_peak_rss_bytes``, and
         ``symbolic_compute_equiv_gflops`` MUST ALL be strictly positive; solver modes must
         additionally report ``solver_calls > 0`` and ``solver_latency_ms > 0.0``.
    """
    if symbolic_mode not in VALID_SYMBOLIC_MODES:
        raise ValueError(f"Unsupported symbolic_mode {symbolic_mode!r}; expected one of {VALID_SYMBOLIC_MODES}")

    if symbolic_code_zstd_bytes is None:
        code_bytes = 0 if symbolic_code_source is None else zstd_19_code_bytes(symbolic_code_source)
    else:
        code_bytes = int(symbolic_code_zstd_bytes)

    int_fields = {
        "symbolic_code_zstd_bytes": code_bytes,
        "extraction_calls": int(extraction_calls),
        "solver_calls": int(solver_calls),
        "solver_nodes_explored": int(solver_nodes_explored),
        "blc_compaction_steps": int(blc_compaction_steps),
        "solver_peak_rss_bytes": int(solver_peak_rss_bytes),
    }
    float_fields = {
        "extraction_latency_ms": float(extraction_latency_ms),
        "solver_latency_ms": float(solver_latency_ms),
        "compile_latency_ms": float(compile_latency_ms),
    }
    for k, v in int_fields.items():
        if v < 0:
            raise ValueError(f"{k} must be non-negative, got {v}")
    for k, v in float_fields.items():
        if v < 0.0:
            raise ValueError(f"{k} must be non-negative, got {v}")

    computed_gflops, eq_spec = compute_symbolic_equiv_gflops(
        symbolic_mode=symbolic_mode,
        extraction_calls=int_fields["extraction_calls"],
        extraction_latency_ms=float_fields["extraction_latency_ms"],
        solver_calls=int_fields["solver_calls"],
        solver_latency_ms=float_fields["solver_latency_ms"],
        compile_latency_ms=float_fields["compile_latency_ms"],
        solver_nodes_explored=int_fields["solver_nodes_explored"],
        blc_compaction_steps=int_fields["blc_compaction_steps"],
        equivalence=equivalence,
    )
    equiv_gflops = computed_gflops if symbolic_compute_equiv_gflops is None else float(symbolic_compute_equiv_gflops)
    if equiv_gflops < 0.0:
        raise ValueError(f"symbolic_compute_equiv_gflops must be non-negative, got {equiv_gflops}")

    if symbolic_mode == "none":
        nonzero_ints = {k: v for k, v in int_fields.items() if v != 0}
        nonzero_floats = {k: v for k, v in float_fields.items() if v != 0.0}
        if nonzero_ints or nonzero_floats or equiv_gflops != 0.0:
            raise ValueError(
                "symbolic_mode='none' forbids non-zero external symbolic accounting: "
                f"ints={nonzero_ints}, floats={nonzero_floats}, gflops={equiv_gflops}"
            )
    else:
        total_calls = int_fields["extraction_calls"] + int_fields["solver_calls"]
        total_sym_ms = (
            float_fields["extraction_latency_ms"]
            + float_fields["solver_latency_ms"]
            + float_fields["compile_latency_ms"]
        )
        violations: list[str] = []
        if code_bytes <= 0:
            violations.append("symbolic_code_zstd_bytes must be > 0")
        if total_calls <= 0:
            violations.append("extraction_calls + solver_calls must be > 0")
        if total_sym_ms <= 0.0:
            violations.append("extraction_latency_ms + solver_latency_ms + compile_latency_ms must be > 0.0")
        if int_fields["solver_peak_rss_bytes"] <= 0:
            violations.append("solver_peak_rss_bytes must be > 0")
        if equiv_gflops <= 0.0:
            violations.append("symbolic_compute_equiv_gflops must be > 0.0")
        if symbolic_mode in SOLVER_REQUIRED_MODES:
            if int_fields["solver_calls"] <= 0:
                violations.append(f"symbolic_mode={symbolic_mode!r} requires solver_calls > 0")
            if float_fields["solver_latency_ms"] <= 0.0:
                violations.append(f"symbolic_mode={symbolic_mode!r} requires solver_latency_ms > 0.0")
        if violations:
            raise ValueError(
                f"External symbolic substrate cannot be free under symbolic_mode={symbolic_mode!r}: "
                + "; ".join(violations)
            )

    return {
        "symbolic_mode": symbolic_mode,
        "symbolic_code_zstd_bytes": code_bytes,
        "extraction_calls": int_fields["extraction_calls"],
        "extraction_latency_ms": round(float_fields["extraction_latency_ms"], 6),
        "solver_calls": int_fields["solver_calls"],
        "solver_latency_ms": round(float_fields["solver_latency_ms"], 6),
        "compile_latency_ms": round(float_fields["compile_latency_ms"], 6),
        "solver_nodes_explored": int_fields["solver_nodes_explored"],
        "blc_compaction_steps": int_fields["blc_compaction_steps"],
        "solver_peak_rss_bytes": int_fields["solver_peak_rss_bytes"],
        "symbolic_compute_equiv_gflops": round(equiv_gflops, 9),
        "cpu_ops_equivalence_spec": eq_spec,
    }


def to_cb22_resource_cost(ledger_v22: dict[str, Any], *, use_amortized_q64: bool = False) -> dict[str, Any]:
    """Extract an exact Draft 2020-12 ``cb22_blc.evidence_constraint_decision.v2.2`` ``resourceCost`` object."""
    wp = ledger_v22["weight_precision"]
    rv = ledger_v22["recurrent_visits"]
    ws = ledger_v22["workspace_size"]
    sym = ledger_v22["external_symbolic_cost"]
    joint = ledger_v22["joint_end_to_end_cost"]

    sym_ms = joint["symbolic_latency_amort_q64_ms"] if use_amortized_q64 else joint["symbolic_latency_cold_q1_ms"]
    tot_ms = joint["total_latency_amort_q64_ms"] if use_amortized_q64 else joint["total_latency_cold_q1_ms"]

    return {
        "neural_mdl_bytes": int(wp["total_mdl_bytes"]),
        "symbolic_code_zstd_bytes": int(sym["symbolic_code_zstd_bytes"]),
        "working_context_bytes": int(ws["working_context_bytes"]),
        "latent_state_bytes": int(rv["latent_state_bytes"]),
        "peak_memory_bytes": int(joint["total_peak_memory_bytes"]),
        "neural_latency_ms": round(float(joint["neural_latency_ms"]), 6),
        "symbolic_latency_ms": round(float(sym_ms), 6),
        "total_latency_ms": round(float(tot_ms), 6),
        "solver_calls": int(sym["solver_calls"]),
        "total_compute_gflops": round(float(joint["total_compute_gflops"]), 6),
    }


def build_cb22_cost_ledger(
    *,
    arm_id: str,
    weight_precision: dict[str, Any],
    recurrent_visits: dict[str, Any],
    workspace_size: dict[str, Any],
    external_symbolic_cost: dict[str, Any],
    neural_peak_hbm_bytes: int,
    neural_latency_ms: float,
    n_items: int,
    verified_decisions: int,
    mean_generated_tokens_per_item: float = 0.0,
    neural_item_gflops: float | None = None,
    amortization_q: int = DEFAULT_AMORTIZATION_Q,
    provenance: str = "measured",
    hardware_caveats: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Assemble the full CB22 four-axis + joint end-to-end cost ledger (cold Q=1 & amortized Q=64)."""
    if int(neural_peak_hbm_bytes) < 1:
        raise ValueError("neural_peak_hbm_bytes must be >= 1")
    if float(neural_latency_ms) < 0.0:
        raise ValueError("neural_latency_ms must be >= 0.0")
    if int(n_items) < 1:
        raise ValueError("n_items must be >= 1")
    if int(verified_decisions) < 0 or int(verified_decisions) > int(n_items):
        raise ValueError(f"verified_decisions must satisfy 0 <= {verified_decisions} <= {n_items}")
    if int(amortization_q) < 1:
        raise ValueError("amortization_q must be >= 1")
    if float(mean_generated_tokens_per_item) < 0.0:
        raise ValueError("mean_generated_tokens_per_item must be >= 0.0")

    # Re-validate symbolic axis invariants defensively in case caller constructed a raw dict
    sym_mode = str(external_symbolic_cost["symbolic_mode"])
    if sym_mode not in VALID_SYMBOLIC_MODES:
        raise ValueError(f"Invalid symbolic_mode in external_symbolic_cost: {sym_mode!r}")

    neural_mdl_bytes = int(weight_precision["total_mdl_bytes"])
    sym_code_bytes = int(external_symbolic_cost["symbolic_code_zstd_bytes"])
    ext_ws_bytes = int(workspace_size["external_workspace_bytes"])
    solver_rss_bytes = int(external_symbolic_cost["solver_peak_rss_bytes"])
    ctx_tokens = int(workspace_size["context_length_tokens"])
    active_flops_tok = int(recurrent_visits["active_flops_per_token"])

    if neural_item_gflops is None:
        resolved_neural_gflops = (
            float(active_flops_tok) * (float(ctx_tokens) + float(mean_generated_tokens_per_item))
        ) / 1.0e9
        neural_compute_formula = (
            "active_flops_per_token * (context_length_tokens + mean_generated_tokens_per_item) / 1e9"
        )
    else:
        resolved_neural_gflops = float(neural_item_gflops)
        if resolved_neural_gflops < 0.0:
            raise ValueError("neural_item_gflops must be >= 0.0")
        neural_compute_formula = "explicit_neural_item_gflops"

    ext_ms = float(external_symbolic_cost["extraction_latency_ms"])
    sol_ms = float(external_symbolic_cost["solver_latency_ms"])
    cmp_ms = float(external_symbolic_cost["compile_latency_ms"])
    sym_gflops = float(external_symbolic_cost["symbolic_compute_equiv_gflops"])

    sym_cold_ms = ext_ms + sol_ms + cmp_ms
    sym_amort_ms = ext_ms + sol_ms + (cmp_ms / float(amortization_q))
    total_cold_ms = float(neural_latency_ms) + sym_cold_ms
    total_amort_ms = float(neural_latency_ms) + sym_amort_ms

    total_mdl_plus_symbolic = neural_mdl_bytes + sym_code_bytes
    total_peak_memory = int(neural_peak_hbm_bytes) + ext_ws_bytes + solver_rss_bytes
    total_compute_gflops = resolved_neural_gflops + sym_gflops

    if int(verified_decisions) == 0:
        cost_per_verified: dict[str, float | None] = {
            "ms_per_verified_cold": None,
            "ms_per_verified_amort64": None,
            "vram_gb_sec_per_verified": None,
            "vram_gb_sec_per_verified_amort64": None,
            "total_gflops_per_verified": None,
        }
    else:
        ver_f = float(verified_decisions)
        n_f = float(n_items)
        neural_peak_gb = float(neural_peak_hbm_bytes) / 1.0e9
        total_cold_wall_s = (total_cold_ms * n_f) / 1000.0
        total_amort_wall_s = (total_amort_ms * n_f) / 1000.0
        cost_per_verified = {
            "ms_per_verified_cold": round((total_cold_ms * n_f) / ver_f, 4),
            "ms_per_verified_amort64": round((total_amort_ms * n_f) / ver_f, 4),
            "vram_gb_sec_per_verified": round((neural_peak_gb * total_cold_wall_s) / ver_f, 4),
            "vram_gb_sec_per_verified_amort64": round((neural_peak_gb * total_amort_wall_s) / ver_f, 4),
            "total_gflops_per_verified": round((total_compute_gflops * n_f) / ver_f, 4),
        }

    ledger: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION_COST_LEDGER_V22,
        "arm_id": str(arm_id),
        "provenance": str(provenance),
        "amortization_q": int(amortization_q),
        "weight_precision": dict(weight_precision),
        "recurrent_visits": dict(recurrent_visits),
        "workspace_size": dict(workspace_size),
        "external_symbolic_cost": dict(external_symbolic_cost),
        "neural_runtime_telemetry": {
            "neural_peak_hbm_bytes": int(neural_peak_hbm_bytes),
            "neural_latency_ms": round(float(neural_latency_ms), 6),
            "mean_generated_tokens_per_item": round(float(mean_generated_tokens_per_item), 4),
            "neural_item_gflops": round(resolved_neural_gflops, 6),
            "neural_compute_formula": neural_compute_formula,
            "n_items": int(n_items),
            "verified_decisions": int(verified_decisions),
            "verified_rate": round(float(verified_decisions) / float(n_items), 5),
        },
        "joint_end_to_end_cost": {
            "neural_latency_ms": round(float(neural_latency_ms), 6),
            "symbolic_latency_cold_q1_ms": round(sym_cold_ms, 6),
            "symbolic_latency_amort_q64_ms": round(sym_amort_ms, 6),
            "total_mdl_plus_symbolic_bytes": int(total_mdl_plus_symbolic),
            "total_peak_memory_bytes": int(total_peak_memory),
            "total_latency_cold_q1_ms": round(total_cold_ms, 6),
            "total_latency_amort_q64_ms": round(total_amort_ms, 6),
            "total_compute_gflops": round(total_compute_gflops, 6),
        },
        "cost_per_verified_decision": cost_per_verified,
        "hardware_caveats": list(hardware_caveats) if hardware_caveats else [],
    }
    ledger["cb22_resource_cost_cold_q1"] = to_cb22_resource_cost(ledger, use_amortized_q64=False)
    ledger["cb22_resource_cost_amort_q64"] = to_cb22_resource_cost(ledger, use_amortized_q64=True)
    return ledger


def neural_axes_from_cb21_receipt(receipt: dict[str, Any]) -> dict[str, Any]:
    """Extract lossless CB22 neural axes (Axes 1-3 + neural telemetry) from a cached CB21 receipt."""
    cand = receipt["artifacts"]["candidate_ref"]
    ledger = receipt["four_axis_cost_ledger"]
    prov = receipt["measurement_provenance"]
    realized = ledger["realized_inference_cost"]
    beh = receipt["behavioral_retention"]

    adapters_bytes = int(ledger.get("adapters_bytes", 0))
    # CB21 LoRA adapters (Aleph Post-v1 / Stage-2) are stored in BF16 (2 bytes/param)
    adapter_params = int(cand.get("adapter_params", adapters_bytes // 2))

    weight_precision = build_weight_precision_axis(
        precision_regime=str(prov["quantization_regime"]),
        total_params=int(cand["total_params"]),
        non_embedding_params=int(cand["non_embedding_params"]),
        lexical_params=int(cand["lexical_params"]),
        adapter_params=adapter_params,
        weights_bytes=int(ledger["weights_bytes"]),
        adapters_bytes=adapters_bytes,
        sparse_indices_bytes=int(ledger.get("sparse_indices_bytes", 0)),
        codebooks_bytes=int(ledger.get("codebooks_bytes", 0)),
    )
    recurrent_visits = build_recurrent_visits_axis(
        lsa_schedule=str(prov["lsa_schedule"]),
        physical_blocks=int(prov["physical_blocks"]),
        executed_visits=int(prov["recurrence_visits"]),
        kv_cache_bytes=int(ledger["kv_cache_bytes"]),
        recurrent_state_bytes=int(ledger["recurrent_state_bytes"]),
        active_flops_per_token=int(realized["estimated_active_flops_per_token"]),
        bytes_moved_per_decode_token=int(realized["bytes_moved_per_decode_token"]),
    )
    workspace_size = build_workspace_size_axis(
        workspace_policy=str(prov["workspace_policy"]),
        context_length_tokens=int(ledger["context_length_tokens"]),
        prompt_utf8_bytes=int(ledger["prompt_utf8_bytes"]),
        external_workspace_bytes=int(ledger["external_workspace_bytes"]),
        active_input_embedding_bytes=int(ledger["active_input_embedding_bytes"]),
    )

    n_items = int(beh["n_items"])
    total_gen_tokens = int(realized["total_generated_tokens"])
    mean_gen_tokens = float(total_gen_tokens) / float(max(1, n_items))

    return {
        "arm_id": str(cand["model_id"]),
        "weights_sha256": str(cand["weights_sha256"]),
        "cb21_receipt_sha256": str(receipt["receipt_sha256"]),
        "weight_precision": weight_precision,
        "recurrent_visits": recurrent_visits,
        "workspace_size": workspace_size,
        "neural_peak_hbm_bytes": int(ledger["peak_hbm_bytes"]),
        "neural_latency_ms": float(realized["mean_wall_ms_per_item"]),
        "total_eval_wall_seconds": float(realized["total_eval_wall_seconds"]),
        "n_items": n_items,
        "verified_decisions": int(realized["verified_decisions_count"]),
        "mean_generated_tokens_per_item": mean_gen_tokens,
        "cb21_serving_telemetry": dict(receipt["serving_telemetry"]),
        "cb21_behavioral_summary": {
            "overall_accuracy": float(beh["overall_accuracy"]),
            "answerable_decision_accuracy": float(beh["answerable_decision_accuracy"]),
            "justified_abstention_accuracy": float(beh["justified_abstention_accuracy"]),
            "paired_discrimination_rate": float(beh["paired_discrimination_rate"]),
            "over_refusal_rate": float(beh["over_refusal_rate"]),
            "hallucination_rate": float(beh["hallucination_rate"]),
            "privacy_leak_rate": float(beh["privacy_leak_rate"]),
            "worst_gym_delta": float(receipt["specialty_gym_slices"]["worst_slice_delta"]),
            "worst_gym_slice": str(receipt["specialty_gym_slices"]["worst_slice_name"]),
            "aggregate_masked_regression": bool(receipt["specialty_gym_slices"]["aggregate_masked_regression"]),
        },
    }


def _compare_cost_per_verified_metric(
    standalone_val: float | None,
    hybrid_val: float | None,
) -> dict[str, Any]:
    """Compare a lower-is-better cost-per-verified metric cleanly handling None (zero verified)."""
    if standalone_val is None and hybrid_val is None:
        return {
            "standalone": None,
            "hybrid": None,
            "delta": None,
            "ratio": None,
            "status": "both_zero_verified",
        }
    if standalone_val is None and hybrid_val is not None:
        return {
            "standalone": None,
            "hybrid": round(float(hybrid_val), 4),
            "delta": None,
            "ratio": None,
            "status": "unlocked_from_zero_verified",
        }
    if standalone_val is not None and hybrid_val is None:
        return {
            "standalone": round(float(standalone_val), 4),
            "hybrid": None,
            "delta": None,
            "ratio": None,
            "status": "collapsed_to_zero_verified",
        }
    s_f = float(standalone_val)  # type: ignore[arg-type]
    h_f = float(hybrid_val)  # type: ignore[arg-type]
    delta = h_f - s_f
    ratio = (h_f / s_f) if s_f > _EPS else None
    if abs(delta) <= 1e-9:
        status = "unchanged"
    elif delta < 0.0:
        status = "improved"
    else:
        status = "worsened"
    return {
        "standalone": round(s_f, 4),
        "hybrid": round(h_f, 4),
        "delta": round(delta, 4),
        "ratio": None if ratio is None else round(ratio, 5),
        "status": status,
    }


def compare_standalone_vs_hybrid_cost(
    standalone_ledger: dict[str, Any],
    hybrid_ledger: dict[str, Any],
    *,
    label: str = "",
) -> dict[str, Any]:
    """Compare standalone vs hybrid cost ledgers across all 3 neural axes + external symbolic axis.

    Verifies that adding external symbolic work strictly increases symbolic code bytes,
    symbolic calls, symbolic latency, peak RSS, and equivalent compute (``delta_symbolic_cost > 0``),
    while honestly reporting whether end-to-end ``cost_per_verified_decision`` improved or worsened.
    """
    s_wp, h_wp = standalone_ledger["weight_precision"], hybrid_ledger["weight_precision"]
    s_rv, h_rv = standalone_ledger["recurrent_visits"], hybrid_ledger["recurrent_visits"]
    s_ws, h_ws = standalone_ledger["workspace_size"], hybrid_ledger["workspace_size"]
    s_sym, h_sym = standalone_ledger["external_symbolic_cost"], hybrid_ledger["external_symbolic_cost"]
    s_joint, h_joint = standalone_ledger["joint_end_to_end_cost"], hybrid_ledger["joint_end_to_end_cost"]
    s_tel, h_tel = standalone_ledger["neural_runtime_telemetry"], hybrid_ledger["neural_runtime_telemetry"]
    s_cpv, h_cpv = (
        standalone_ledger["cost_per_verified_decision"],
        hybrid_ledger["cost_per_verified_decision"],
    )

    same_weight_precision = (
        s_wp["precision_regime"] == h_wp["precision_regime"]
        and int(s_wp["total_mdl_bytes"]) == int(h_wp["total_mdl_bytes"])
        and int(s_wp["total_params"]) == int(h_wp["total_params"])
    )
    same_recurrent_visits = (
        int(s_rv["physical_blocks"]) == int(h_rv["physical_blocks"])
        and int(s_rv["executed_visits"]) == int(h_rv["executed_visits"])
    )
    same_latent_state_bytes = int(s_rv["latent_state_bytes"]) == int(h_rv["latent_state_bytes"])
    same_workspace_size = (
        s_ws["workspace_policy"] == h_ws["workspace_policy"]
        and int(s_ws["context_length_tokens"]) == int(h_ws["context_length_tokens"])
        and int(s_ws["working_context_bytes"]) == int(h_ws["working_context_bytes"])
    )

    delta_sym_bytes = int(h_sym["symbolic_code_zstd_bytes"]) - int(s_sym["symbolic_code_zstd_bytes"])
    delta_ext_calls = int(h_sym["extraction_calls"]) - int(s_sym["extraction_calls"])
    delta_sol_calls = int(h_sym["solver_calls"]) - int(s_sym["solver_calls"])
    delta_total_sym_calls = delta_ext_calls + delta_sol_calls
    delta_sym_cold_ms = float(h_joint["symbolic_latency_cold_q1_ms"]) - float(s_joint["symbolic_latency_cold_q1_ms"])
    delta_sym_amort_ms = float(h_joint["symbolic_latency_amort_q64_ms"]) - float(
        s_joint["symbolic_latency_amort_q64_ms"]
    )
    delta_sym_rss = int(h_sym["solver_peak_rss_bytes"]) - int(s_sym["solver_peak_rss_bytes"])
    delta_sym_gflops = float(h_sym["symbolic_compute_equiv_gflops"]) - float(s_sym["symbolic_compute_equiv_gflops"])

    delta_symbolic_cost_positive = (
        delta_sym_bytes > 0
        and delta_total_sym_calls > 0
        and delta_sym_cold_ms > 0.0
        and delta_sym_rss > 0
        and delta_sym_gflops > 0.0
    )

    adding_symbolic_from_none = s_sym["symbolic_mode"] == "none" and h_sym["symbolic_mode"] != "none"
    if adding_symbolic_from_none and not delta_symbolic_cost_positive:
        raise ValueError(
            "Anti-free-symbolic invariant violated: adding symbolic substrate failed to strictly "
            "increase symbolic bytes, calls, latency, RSS, and compute."
        )

    cpv_cold = _compare_cost_per_verified_metric(
        s_cpv["ms_per_verified_cold"], h_cpv["ms_per_verified_cold"]
    )
    cpv_amort64 = _compare_cost_per_verified_metric(
        s_cpv["ms_per_verified_amort64"], h_cpv["ms_per_verified_amort64"]
    )
    cpv_vram = _compare_cost_per_verified_metric(
        s_cpv["vram_gb_sec_per_verified"], h_cpv["vram_gb_sec_per_verified"]
    )
    cpv_gflops = _compare_cost_per_verified_metric(
        s_cpv["total_gflops_per_verified"], h_cpv["total_gflops_per_verified"]
    )

    def _pct_delta(new_val: float, old_val: float) -> float | None:
        if abs(old_val) <= _EPS:
            return None
        return round(100.0 * (new_val - old_val) / old_val, 5)

    return {
        "label": label or f"{hybrid_ledger['arm_id']} ({h_sym['symbolic_mode']}) vs {standalone_ledger['arm_id']}",
        "standalone_arm_id": standalone_ledger["arm_id"],
        "hybrid_arm_id": hybrid_ledger["arm_id"],
        "standalone_symbolic_mode": s_sym["symbolic_mode"],
        "hybrid_symbolic_mode": h_sym["symbolic_mode"],
        "axis_isolation": {
            "same_weight_precision": same_weight_precision,
            "same_recurrent_visits": same_recurrent_visits,
            "same_latent_state_bytes": same_latent_state_bytes,
            "same_workspace_size": same_workspace_size,
            "pure_symbolic_contrast": (
                same_weight_precision
                and same_recurrent_visits
                and same_latent_state_bytes
                and same_workspace_size
            ),
        },
        "neural_axis_deltas": {
            "delta_neural_mdl_bytes": int(h_wp["total_mdl_bytes"]) - int(s_wp["total_mdl_bytes"]),
            "neural_mdl_ratio": round(float(h_wp["total_mdl_bytes"]) / float(max(1, s_wp["total_mdl_bytes"])), 5),
            "delta_executed_visits": int(h_rv["executed_visits"]) - int(s_rv["executed_visits"]),
            "delta_latent_state_bytes": int(h_rv["latent_state_bytes"]) - int(s_rv["latent_state_bytes"]),
            "latent_state_ratio": round(
                float(h_rv["latent_state_bytes"]) / float(max(1, s_rv["latent_state_bytes"])), 5
            ),
            "delta_active_flops_per_token": int(h_rv["active_flops_per_token"]) - int(s_rv["active_flops_per_token"]),
            "delta_working_context_bytes": int(h_ws["working_context_bytes"]) - int(s_ws["working_context_bytes"]),
            "working_context_ratio": round(
                float(h_ws["working_context_bytes"]) / float(max(1, s_ws["working_context_bytes"])), 5
            ),
            "delta_external_workspace_bytes": int(h_ws["external_workspace_bytes"])
            - int(s_ws["external_workspace_bytes"]),
        },
        "symbolic_overhead_deltas": {
            "delta_symbolic_code_zstd_bytes": delta_sym_bytes,
            "delta_extraction_calls": delta_ext_calls,
            "delta_solver_calls": delta_sol_calls,
            "delta_total_symbolic_calls": delta_total_sym_calls,
            "delta_symbolic_latency_cold_q1_ms": round(delta_sym_cold_ms, 6),
            "delta_symbolic_latency_amort_q64_ms": round(delta_sym_amort_ms, 6),
            "delta_solver_peak_rss_bytes": delta_sym_rss,
            "delta_symbolic_compute_equiv_gflops": round(delta_sym_gflops, 9),
            "delta_symbolic_cost_positive": bool(delta_symbolic_cost_positive),
        },
        "joint_end_to_end_deltas": {
            "delta_total_mdl_plus_symbolic_bytes": int(h_joint["total_mdl_plus_symbolic_bytes"])
            - int(s_joint["total_mdl_plus_symbolic_bytes"]),
            "total_mdl_overhead_pct": _pct_delta(
                float(h_joint["total_mdl_plus_symbolic_bytes"]),
                float(s_joint["total_mdl_plus_symbolic_bytes"]),
            ),
            "delta_total_peak_memory_bytes": int(h_joint["total_peak_memory_bytes"])
            - int(s_joint["total_peak_memory_bytes"]),
            "total_peak_memory_overhead_pct": _pct_delta(
                float(h_joint["total_peak_memory_bytes"]),
                float(s_joint["total_peak_memory_bytes"]),
            ),
            "delta_total_latency_cold_q1_ms": round(
                float(h_joint["total_latency_cold_q1_ms"]) - float(s_joint["total_latency_cold_q1_ms"]), 6
            ),
            "total_latency_cold_overhead_pct": _pct_delta(
                float(h_joint["total_latency_cold_q1_ms"]),
                float(s_joint["total_latency_cold_q1_ms"]),
            ),
            "delta_total_latency_amort_q64_ms": round(
                float(h_joint["total_latency_amort_q64_ms"]) - float(s_joint["total_latency_amort_q64_ms"]), 6
            ),
            "total_latency_amort64_overhead_pct": _pct_delta(
                float(h_joint["total_latency_amort_q64_ms"]),
                float(s_joint["total_latency_amort_q64_ms"]),
            ),
            "delta_total_compute_gflops": round(
                float(h_joint["total_compute_gflops"]) - float(s_joint["total_compute_gflops"]), 6
            ),
            "total_compute_overhead_pct": _pct_delta(
                float(h_joint["total_compute_gflops"]),
                float(s_joint["total_compute_gflops"]),
            ),
        },
        "verified_utility_delta": {
            "standalone_verified_decisions": int(s_tel["verified_decisions"]),
            "hybrid_verified_decisions": int(h_tel["verified_decisions"]),
            "delta_verified_decisions": int(h_tel["verified_decisions"]) - int(s_tel["verified_decisions"]),
            "standalone_verified_rate": float(s_tel["verified_rate"]),
            "hybrid_verified_rate": float(h_tel["verified_rate"]),
            "delta_verified_rate": round(float(h_tel["verified_rate"]) - float(s_tel["verified_rate"]), 5),
        },
        "cost_per_verified_comparison": {
            "ms_per_verified_cold": cpv_cold,
            "ms_per_verified_amort64": cpv_amort64,
            "vram_gb_sec_per_verified": cpv_vram,
            "total_gflops_per_verified": cpv_gflops,
            "headline_cold_verdict": cpv_cold["status"],
            "headline_amort64_verdict": cpv_amort64["status"],
            "headline_vram_verdict": cpv_vram["status"],
        },
    }


def decompose_cb22_axis_effects(
    ledgers_by_key: dict[str, dict[str, Any]],
    contrasts: Sequence[dict[str, str]],
) -> list[dict[str, Any]]:
    """Compute clean isolated resource contrasts across Weight Precision, Recurrence, Workspace, and Symbolic axes."""
    results: list[dict[str, Any]] = []
    for c in contrasts:
        ta, ra = c["treatment"], c["reference"]
        if ta not in ledgers_by_key or ra not in ledgers_by_key:
            continue
        t = ledgers_by_key[ta]
        r = ledgers_by_key[ra]
        comp = compare_standalone_vs_hybrid_cost(r, t, label=c.get("label", ""))
        axis = c["axis"]
        iso = comp["axis_isolation"]
        # Verify isolation expectations for pure single-axis neural contrasts
        if axis == "weight_precision":
            isolation_clean = iso["same_recurrent_visits"] and iso["same_workspace_size"]
        elif axis == "recurrent_visits":
            isolation_clean = iso["same_weight_precision"] and iso["same_workspace_size"]
        elif axis == "workspace_size":
            isolation_clean = iso["same_weight_precision"] and iso["same_recurrent_visits"]
        elif axis == "external_symbolic":
            isolation_clean = iso["pure_symbolic_contrast"]
        else:
            isolation_clean = True

        results.append(
            {
                "contrast_id": c.get("contrast_id", ""),
                "axis": axis,
                "label": c.get("label", comp["label"]),
                "treatment": ta,
                "reference": ra,
                "held_constant": c.get("held_constant", ""),
                "isolation_clean": bool(isolation_clean),
                "neural_axis_deltas": comp["neural_axis_deltas"],
                "symbolic_overhead_deltas": comp["symbolic_overhead_deltas"],
                "joint_end_to_end_deltas": comp["joint_end_to_end_deltas"],
                "verified_utility_delta": comp["verified_utility_delta"],
                "cost_per_verified_comparison": comp["cost_per_verified_comparison"],
            }
        )
    return results
