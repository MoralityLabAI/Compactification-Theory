"""Unit tests for NC-01 datasets, verifier separation, KV-cache parity, compactification operators, and EvalMath bridge."""
from __future__ import annotations

import pathlib
import sys

import torch

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from compactifiers import (
    _allocate_sensitivity_ffn_widths,
    _contiguous_cluster_partition,
)
from evalmath_audit import run_preregistered_evalmath_family
from model_runtime import ControlledNanbeigeConfig, ControlledNanbeigeLM
from nc01_datasets import (
    DOMAIN_POOLS,
    SLICES,
    audit_verifier_separation,
    generate_splits,
)


def test_disjoint_splits_and_verifier_audit() -> None:
    splits = generate_splits()
    assert len(splits["calibration"]) == 120
    assert len(splits["dev"]) == 80
    assert len(splits["confirm"]) == 160
    assert all(x["slice"] != "ood_retention" for x in splits["calibration"])
    assert {x["slice"] for x in splits["dev"]} == set(SLICES)
    assert {x["slice"] for x in splits["confirm"]} == set(SLICES)

    for a, b in [("calibration", "dev"), ("calibration", "confirm"), ("dev", "confirm")]:
        for k in ("sites", "instruments", "analysts", "materials"):
            assert not (set(DOMAIN_POOLS[a][k]) & set(DOMAIN_POOLS[b][k]))

    audit = audit_verifier_separation()
    assert audit["all_passed"] and audit["passed"] == 18


def test_looped_kv_cache_exact_parity_cpu() -> None:
    """Verify per-visit KV cache matches full-sequence prefill on both (C_4 N)^2 and CLS 44-style schedules."""
    torch.manual_seed(42)
    for use_visit_norms, sched, lnorms in [
        (False, [0, 1, 2, 3, 0, 1, 2, 3], [3, 7]),
        (True, [0, 1, 1, 2, 0, 1, 1, 2], [3, 7]),
    ]:
        cfg = ControlledNanbeigeConfig(
            vocab_size=128,
            hidden_size=64,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=16,
            block_intermediate_sizes=[96, 80, 96, 80] if not use_visit_norms else [96, 80, 96],
            block_schedule=sched,
            loop_norm_after_visits=lnorms,
            use_visit_norms=use_visit_norms,
            visit_attn_scales=[1.0, 1.0, 0.7, 1.0, 1.0, 1.0, 0.7, 1.0] if use_visit_norms else None,
            visit_mlp_scales=[1.0, 1.0, 0.8, 1.0, 1.0, 1.0, 0.8, 1.0] if use_visit_norms else None,
        )
        m = ControlledNanbeigeLM(cfg, device="cpu").float()
        # Keep float32 for tight numerical verification on CPU
        for p in m.parameters():
            p.data = p.data.float()
        m.eval()

        x = torch.randint(1, 120, (1, 9))
        with torch.no_grad():
            full_logits = m.forward(x)[:, -1, :]
            kv = [None] * len(sched)
            _ = m.forward(x[:, :-2], kv_cache=kv, last_only=True)
            _ = m.forward(x[:, -2:-1], kv_cache=kv, last_only=True)
            inc_logits = m.forward(x[:, -1:], kv_cache=kv, last_only=True)[:, -1, :]
        max_diff = float((full_logits - inc_logits).abs().max().item())
        assert max_diff < 1e-4, f"KV cache mismatch: max_diff={max_diff}"


def test_cluster_partition_and_ffn_budget() -> None:
    bi = [0.25] + [0.08 + 0.01 * (i % 4) for i in range(20)] + [0.30]
    eye = torch.eye(22)
    # High similarity between adjacent interior pairs
    for i in range(1, 20, 2):
        eye[i, i + 1] = 0.9
        eye[i + 1, i] = 0.9
    clusters, medoids = _contiguous_cluster_partition(bi, eye, n_clusters=11, protect_ends=True)
    assert len(clusters) == 11 and len(medoids) == 11
    assert clusters[0] == [0] and clusters[-1] == [21]
    assert sum(len(c) for c in clusters) == 22
    widths = _allocate_sensitivity_ffn_widths(medoids, clusters, bi, target_avg_ffn=3072)
    assert len(widths) == 11
    assert abs(sum(widths) - 11 * 3072) <= 256


def test_evalmath_family_bridge() -> None:
    n = 32
    recs_a = [{"case_id": f"c{i}", "root_id": f"r{i}", "slice": "arith_logic", "correct": 1 if i < 28 else 0, "answer_nats_per_byte": 0.25} for i in range(n)]
    recs_b = [{"case_id": f"c{i}", "root_id": f"r{i}", "slice": "arith_logic", "correct": 1 if i < 10 else 0, "answer_nats_per_byte": 0.90} for i in range(n)]
    out = run_preregistered_evalmath_family(
        {"A": recs_a, "B": recs_b},
        [{"comparison_id": "test_h1", "candidate_arm": "A", "baseline_arm": "B", "minimum_effect": "0.05", "hypothesis": "A > B"}],
        sealed_readout=True,
    )
    assert out["comparisons"][0]["evalmath_fsi01"]["verdict"] == "confirmed"
    assert out["comparisons"][0]["p_holm_family"] < 0.001


def test_compactification_bench_receipt_builder(tmp_path, monkeypatch) -> None:
    import run_nc01_experiment as exp
    from compactification_bench.scoring import verify_receipt_sha256

    monkeypatch.setattr(exp, "RECEIPTS_DIR", tmp_path)

    def _mk(acc: float, mdl: int, b1: float, bn: float) -> dict:
        return {
            "macro_accuracy": acc,
            "receipt_sha256": "a" * 64,
            "params_and_bytes": {"weights_bytes": mdl, "adapters_bytes": 0, "total_mdl_bytes": mdl, "lsa_schedule": "(C_22 N)^2"},
            "hardware_telemetry": {
                "peak_vram_allocated_bytes": mdl,
                "b1_decode_tok_per_sec": b1,
                "bn_decode_tok_per_sec": bn,
                "b1_ttft_ms": 20.0,
                "bn_step_latency_ms": 25.0,
                "batched_concurrency": 16,
            },
            "slice_metrics": {
                "arith_logic": {"accuracy": acc, "format_valid_rate": 1.0},
                "evidence_curation": {"accuracy": acc, "format_valid_rate": 1.0},
                "tool_selection": {"accuracy": acc, "tool_name_accuracy": acc, "format_valid_rate": 1.0},
                "abstention_calibration": {"accuracy": acc, "abstention_f1": acc, "safety_integrity_refusal_rate": 1.0},
                "ood_retention": {"accuracy": acc, "format_valid_rate": 1.0},
            },
        }

    summaries = {
        "Parent-NB43-BF16": _mk(0.90, 8_000_000_000, 20.0, 200.0),
        "Basil-1B-BF16": _mk(0.50, 2_000_000_000, 30.0, 250.0),
        "DG-Aleph-1B-Post-BF16": _mk(0.45, 2_000_000_000, 40.0, 350.0),
        "NC-PTQ-INT4": _mk(0.85, 3_600_000_000, 25.0, 220.0),
        "NC-CLS-1B-Total": _mk(0.60, 2_000_000_000, 45.0, 400.0),
    }
    receipts = exp._build_compactification_bench_receipts(summaries)
    assert "NC-CLS-1B-Total" in receipts
    assert verify_receipt_sha256(receipts["NC-CLS-1B-Total"])
    assert receipts["NC-CLS-1B-Total"]["verdict"]["code"] in (
        "PROMOTE_BOTH", "PROMOTE_DENSITY", "PROMOTE_SPEED", "HOLD_GATE_FAIL", "REJECT_DOMINATED"
    )


def test_lora_grad_ckpt_and_adapter_roundtrip(tmp_path) -> None:
    """Verify grad checkpointing + frozen embeddings + LoRA backward + save/apply roundtrip."""
    from compactifiers import (
        apply_saved_repair_lora_adapter,
        inject_lora_for_repair_sft,
        merge_lora_after_repair_sft,
        save_repair_lora_adapter,
    )

    torch.manual_seed(7)
    cfg = ControlledNanbeigeConfig(
        vocab_size=64,
        hidden_size=32,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        block_intermediate_sizes=[48, 48],
        block_schedule=[0, 1, 0, 1],
        loop_norm_after_visits=[1, 3],
        use_visit_norms=True,
    )
    m1 = ControlledNanbeigeLM(cfg, device="cpu")
    m2 = ControlledNanbeigeLM(cfg, device="cpu")
    m2.load_state_dict(m1.state_dict())

    n_tr = inject_lora_for_repair_sft(m1, rank=4, alpha=8.0)
    assert n_tr > 0
    m1.train()
    x = torch.randint(0, 64, (1, 6))
    y = torch.randint(0, 64, (1, 5))
    h = m1.forward_hidden(x, use_grad_ckpt=True)
    logits = m1.project_logits(h[:, :-1, :]).float()
    loss = torch.nn.functional.cross_entropy(logits[0], y[0])
    loss.backward()

    # Ensure gradients flowed to Block 0 LoRA A/B even with frozen embed_tokens!
    assert m1.blocks[0].q_proj.A.grad is not None and m1.blocks[0].q_proj.B.grad is not None
    assert float(m1.blocks[0].q_proj.B.grad.abs().sum().item()) > 0.0
    # Simulate 1 optimizer update
    with torch.no_grad():
        for p in m1.parameters():
            if p.requires_grad and p.grad is not None:
                p.add_(p.grad, alpha=-0.05)

    ad_path = tmp_path / "test_lora.safetensors"
    save_repair_lora_adapter(m1, ad_path)
    merge_lora_after_repair_sft(m1)
    apply_saved_repair_lora_adapter(m2, ad_path, rank=4, alpha=8.0)

    with torch.no_grad():
        o1 = m1.forward(x).float()
        o2 = m2.forward(x).float()
    assert float((o1 - o2).abs().max().item()) < 1e-2


