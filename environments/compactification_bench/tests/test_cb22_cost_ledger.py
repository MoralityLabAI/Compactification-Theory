"""Comprehensive unit tests for CB22-BLC Compression & External Symbolic Cost Accounting."""

from __future__ import annotations

import copy
import json
import math
from pathlib import Path

import pytest

from compactification_bench.cb22_schema import (
    canonical_cb22_sha256,
    make_cb22_record,
    make_constraint_clause,
    make_evidence_item,
    validate_cb22_record,
)
from compactification_bench.cost_ledger import ArchitectureCostSpec
from compactification_bench.cost_ledger_v22 import (
    DEFAULT_AMORTIZATION_Q,
    build_cb22_cost_ledger,
    build_external_symbolic_axis,
    build_recurrent_visits_axis,
    build_weight_precision_axis,
    build_workspace_size_axis,
    compare_standalone_vs_hybrid_cost,
    decompose_cb22_axis_effects,
    neural_axes_from_cb21_receipt,
    to_cb22_resource_cost,
    zstd_19_code_bytes,
)

REPO_ROOT = Path(__file__).resolve().parents[3]
CB21_CONFIRM_DIR = REPO_ROOT / "research" / "cb21_native_behavioral_retention" / "receipts" / "confirm"
CB22_ROOT = REPO_ROOT / "research" / "cb22_blc_constraint_compactification"
PANEL_JSON = CB22_ROOT / "receipts" / "agent_c_cost_panel.json"
MANIFEST_JSON = CB22_ROOT / "manifests" / "gpu_npu_preregistered_manifest.json"


def _sample_axes(
    *,
    precision: str = "bf16",
    weights_bytes: int = 8_339_601_408,
    adapters_bytes: int = 0,
    executed_visits: int = 44,
    workspace_policy: str = "workspace_compact",
    context_length_tokens: int = 265,
    external_workspace_bytes: int = 1006,
) -> tuple[dict, dict, dict]:
    spec = ArchitectureCostSpec(
        model_id="NB43-Test",
        lsa_schedule="(C_22 N)^2" if executed_visits == 44 else "(C_22 N)^1",
        physical_blocks=22,
        executed_visits=executed_visits,
        hidden_size=3072,
        num_kv_heads=8,
        head_dim=128,
        quantization_regime=precision,
        non_embedding_params=3_149_011_968,
        lexical_params=1_020_788_736,
        adapter_params=adapters_bytes // 2,
    )
    wp = build_weight_precision_axis(
        precision_regime=precision,
        total_params=4_169_800_704,
        non_embedding_params=3_149_011_968,
        lexical_params=1_020_788_736,
        adapter_params=adapters_bytes // 2,
        weights_bytes=weights_bytes,
        adapters_bytes=adapters_bytes,
    )
    rv = build_recurrent_visits_axis(
        physical_blocks=22,
        executed_visits=executed_visits,
        arch_spec=spec,
        context_length_tokens=context_length_tokens,
        weights_bytes=weights_bytes,
        adapters_bytes=adapters_bytes,
    )
    ws = build_workspace_size_axis(
        workspace_policy=workspace_policy,
        context_length_tokens=context_length_tokens,
        prompt_utf8_bytes=891 if workspace_policy == "workspace_compact" else 1924,
        external_workspace_bytes=external_workspace_bytes,
        hidden_size=3072,
    )
    return wp, rv, ws


def test_three_neural_compression_axes_isolate_independently() -> None:
    """Axes 1 (weight precision), 2 (recurrent visits), and 3 (workspace size) separate cleanly."""
    sym_none = build_external_symbolic_axis(symbolic_mode="none")

    wp_bf16, rv_44, ws_c = _sample_axes(precision="bf16", weights_bytes=8_339_601_408, executed_visits=44)
    wp_nf4, rv_44_nf4, ws_c_nf4 = _sample_axes(precision="nf4", weights_bytes=3_665_491_968, executed_visits=44)
    wp_q4, rv_44_q4, ws_c_q4 = _sample_axes(precision="q4_npu", weights_bytes=2_150_000_000, executed_visits=44)
    wp_l1, rv_22, ws_c_l1 = _sample_axes(precision="bf16", weights_bytes=8_339_601_408, executed_visits=22)
    wp_fw, rv_44_fw, ws_full = _sample_axes(
        precision="bf16",
        weights_bytes=8_339_601_408,
        executed_visits=44,
        workspace_policy="workspace_full",
        context_length_tokens=647,
        external_workspace_bytes=0,
    )

    assert wp_q4["precision_regime"] == "q4_npu"
    assert wp_nf4["total_mdl_bytes"] < wp_bf16["total_mdl_bytes"]
    assert math.isclose(rv_44["visit_ratio"], 2.0, rel_tol=1e-9)
    assert math.isclose(rv_22["visit_ratio"], 1.0, rel_tol=1e-9)
    assert rv_22["kv_cache_bytes"] * 2 == rv_44["kv_cache_bytes"]
    assert ws_full["working_context_bytes"] > ws_c["working_context_bytes"]

    ledgers = {
        "bf16_44v_compact": build_cb22_cost_ledger(
            arm_id="bf16_44v_compact",
            weight_precision=wp_bf16,
            recurrent_visits=rv_44,
            workspace_size=ws_c,
            external_symbolic_cost=sym_none,
            neural_peak_hbm_bytes=9_712_482_816,
            neural_latency_ms=2345.86,
            n_items=128,
            verified_decisions=114,
            mean_generated_tokens_per_item=18.4,
        ),
        "nf4_44v_compact": build_cb22_cost_ledger(
            arm_id="nf4_44v_compact",
            weight_precision=wp_nf4,
            recurrent_visits=rv_44_nf4,
            workspace_size=ws_c_nf4,
            external_symbolic_cost=sym_none,
            neural_peak_hbm_bytes=4_990_440_960,
            neural_latency_ms=2782.11,
            n_items=128,
            verified_decisions=112,
            mean_generated_tokens_per_item=19.05,
        ),
        "q4npu_44v_compact": build_cb22_cost_ledger(
            arm_id="q4npu_44v_compact",
            weight_precision=wp_q4,
            recurrent_visits=rv_44_q4,
            workspace_size=ws_c_q4,
            external_symbolic_cost=sym_none,
            neural_peak_hbm_bytes=2_600_000_000,
            neural_latency_ms=1100.0,
            n_items=128,
            verified_decisions=100,
            mean_generated_tokens_per_item=18.0,
        ),
        "bf16_22v_compact": build_cb22_cost_ledger(
            arm_id="bf16_22v_compact",
            weight_precision=wp_l1,
            recurrent_visits=rv_22,
            workspace_size=ws_c_l1,
            external_symbolic_cost=sym_none,
            neural_peak_hbm_bytes=9_343_385_088,
            neural_latency_ms=7859.53,
            n_items=128,
            verified_decisions=0,
            mean_generated_tokens_per_item=64.0,
        ),
        "bf16_44v_fullws": build_cb22_cost_ledger(
            arm_id="bf16_44v_fullws",
            weight_precision=wp_fw,
            recurrent_visits=rv_44_fw,
            workspace_size=ws_full,
            external_symbolic_cost=sym_none,
            neural_peak_hbm_bytes=11_017_076_224,
            neural_latency_ms=1967.27,
            n_items=128,
            verified_decisions=109,
            mean_generated_tokens_per_item=18.16,
        ),
    }

    contrasts = decompose_cb22_axis_effects(
        ledgers,
        [
            {
                "contrast_id": "Q1",
                "axis": "weight_precision",
                "treatment": "nf4_44v_compact",
                "reference": "bf16_44v_compact",
            },
            {
                "contrast_id": "Q_NPU",
                "axis": "weight_precision",
                "treatment": "q4npu_44v_compact",
                "reference": "bf16_44v_compact",
            },
            {
                "contrast_id": "R1",
                "axis": "recurrent_visits",
                "treatment": "bf16_22v_compact",
                "reference": "bf16_44v_compact",
            },
            {
                "contrast_id": "W1",
                "axis": "workspace_size",
                "treatment": "bf16_44v_fullws",
                "reference": "bf16_44v_compact",
            },
        ],
    )
    assert len(contrasts) == 4
    assert all(c["isolation_clean"] for c in contrasts)
    # Quantization leaves latent & working context at 1.0x
    assert math.isclose(contrasts[0]["neural_axis_deltas"]["latent_state_ratio"], 1.0, rel_tol=1e-6)
    assert math.isclose(contrasts[0]["neural_axis_deltas"]["working_context_ratio"], 1.0, rel_tol=1e-6)
    assert contrasts[0]["neural_axis_deltas"]["neural_mdl_ratio"] < 0.5
    # Recurrence leaves MDL & working context at 1.0x while halving latent state
    assert math.isclose(contrasts[2]["neural_axis_deltas"]["neural_mdl_ratio"], 1.0, rel_tol=1e-6)
    assert math.isclose(contrasts[2]["neural_axis_deltas"]["working_context_ratio"], 1.0, rel_tol=1e-6)
    assert contrasts[2]["neural_axis_deltas"]["latent_state_ratio"] < 0.6
    # Workspace leaves MDL at 1.0x while scaling working context & KV latent state > 2x
    assert math.isclose(contrasts[3]["neural_axis_deltas"]["neural_mdl_ratio"], 1.0, rel_tol=1e-6)
    assert contrasts[3]["neural_axis_deltas"]["working_context_ratio"] > 2.3
    assert contrasts[3]["neural_axis_deltas"]["latent_state_ratio"] > 2.3


def test_external_symbolic_work_is_never_free() -> None:
    """External symbolic repair/solving/BLC MUST bill non-zero code, calls, latency, RSS, and compute."""
    # 1. Smuggling non-zero work under mode="none" is strictly forbidden
    with pytest.raises(ValueError, match="forbids non-zero"):
        build_external_symbolic_axis(symbolic_mode="none", symbolic_code_zstd_bytes=128)
    with pytest.raises(ValueError, match="forbids non-zero"):
        build_external_symbolic_axis(symbolic_mode="none", extraction_calls=1)

    # 2. Active modes cannot have zero code bytes, zero calls, zero latency, zero RSS, or zero compute
    for mode in ("format_only_repair", "exact_solver", "confidence_weighted_exact", "bounded_blc"):
        with pytest.raises(ValueError, match="cannot be free"):
            build_external_symbolic_axis(
                symbolic_mode=mode,
                symbolic_code_zstd_bytes=0,
                extraction_calls=1,
                extraction_latency_ms=0.05,
                solver_calls=1 if mode != "format_only_repair" else 0,
                solver_latency_ms=0.1 if mode != "format_only_repair" else 0.0,
                solver_peak_rss_bytes=65536,
            )
        with pytest.raises(ValueError, match="cannot be free"):
            build_external_symbolic_axis(
                symbolic_mode=mode,
                symbolic_code_source="def repair(x): return x",
                extraction_calls=1,
                extraction_latency_ms=0.05,
                solver_calls=1 if mode != "format_only_repair" else 0,
                solver_latency_ms=0.1 if mode != "format_only_repair" else 0.0,
                solver_peak_rss_bytes=0,
            )

    # 3. Solver modes strictly require solver_calls > 0 and solver_latency_ms > 0
    for solver_mode in ("exact_solver", "confidence_weighted_exact", "bounded_blc"):
        with pytest.raises(ValueError, match="requires solver_calls > 0"):
            build_external_symbolic_axis(
                symbolic_mode=solver_mode,
                symbolic_code_source="def solve(c): return True",
                extraction_calls=1,
                extraction_latency_ms=0.1,
                solver_calls=0,
                solver_latency_ms=0.0,
                solver_peak_rss_bytes=65536,
            )

    # 4. Canonical zstd_19_code_bytes is deterministic and strictly positive on source code
    src_a = "def repair(raw: str) -> str:\n    return raw.strip()\n"
    src_b = "def solve(clauses: list[str]) -> bool:\n    return len(clauses) > 0\n"
    b_single = zstd_19_code_bytes(src_a)
    b_multi = zstd_19_code_bytes([src_a, src_b])
    assert b_single > 0
    assert b_multi > b_single
    assert b_single == zstd_19_code_bytes(src_a.encode("utf-8"))

    # 5. Valid bounded_blc billing produces strictly positive symbolic deltas vs standalone
    wp, rv, ws = _sample_axes()
    sym_none = build_external_symbolic_axis(symbolic_mode="none")
    sym_blc = build_external_symbolic_axis(
        symbolic_mode="bounded_blc",
        symbolic_code_source=[src_a, src_b],
        extraction_calls=1,
        extraction_latency_ms=0.2,
        solver_calls=1,
        solver_latency_ms=0.05,
        compile_latency_ms=3.2,
        solver_nodes_explored=4,
        blc_compaction_steps=6,
        solver_peak_rss_bytes=131_072,
    )
    assert sym_blc["symbolic_compute_equiv_gflops"] > 0.0
    assert sym_blc["symbolic_code_zstd_bytes"] == b_multi

    standalone = build_cb22_cost_ledger(
        arm_id="NB43-BF16",
        weight_precision=wp,
        recurrent_visits=rv,
        workspace_size=ws,
        external_symbolic_cost=sym_none,
        neural_peak_hbm_bytes=9_712_482_816,
        neural_latency_ms=2000.0,
        n_items=128,
        verified_decisions=100,
    )
    hybrid = build_cb22_cost_ledger(
        arm_id="NB43-BF16+bounded_blc",
        weight_precision=wp,
        recurrent_visits=rv,
        workspace_size=ws,
        external_symbolic_cost=sym_blc,
        neural_peak_hbm_bytes=9_712_482_816,
        neural_latency_ms=2000.0,
        n_items=128,
        verified_decisions=110,
    )
    comp = compare_standalone_vs_hybrid_cost(standalone, hybrid)
    assert comp["axis_isolation"]["pure_symbolic_contrast"] is True
    assert comp["symbolic_overhead_deltas"]["delta_symbolic_cost_positive"] is True
    assert comp["symbolic_overhead_deltas"]["delta_symbolic_code_zstd_bytes"] == b_multi
    assert comp["symbolic_overhead_deltas"]["delta_total_symbolic_calls"] == 2
    assert comp["cost_per_verified_comparison"]["headline_cold_verdict"] == "improved"


def test_cold_q1_vs_amortized_q64_rollup_math() -> None:
    """Verify exact cold (Q=1) and amortized (Q=64, BLC-18 Prop. 3) joint cost equations."""
    wp, rv, ws = _sample_axes(external_workspace_bytes=1024)
    sym_blc = build_external_symbolic_axis(
        symbolic_mode="bounded_blc",
        symbolic_code_zstd_bytes=4096,
        extraction_calls=1,
        extraction_latency_ms=1.5,
        solver_calls=1,
        solver_latency_ms=0.5,
        compile_latency_ms=64.0,
        solver_nodes_explored=3,
        blc_compaction_steps=8,
        solver_peak_rss_bytes=262_144,
    )
    ledger = build_cb22_cost_ledger(
        arm_id="Test-BLC",
        weight_precision=wp,
        recurrent_visits=rv,
        workspace_size=ws,
        external_symbolic_cost=sym_blc,
        neural_peak_hbm_bytes=5_000_000_000,
        neural_latency_ms=100.0,
        n_items=100,
        verified_decisions=80,
        neural_item_gflops=500.0,
        amortization_q=DEFAULT_AMORTIZATION_Q,
    )
    j = ledger["joint_end_to_end_cost"]
    cpv = ledger["cost_per_verified_decision"]

    assert j["total_mdl_plus_symbolic_bytes"] == wp["total_mdl_bytes"] + 4096
    assert j["total_peak_memory_bytes"] == 5_000_000_000 + 1024 + 262_144
    # Cold Q=1: 100.0 + 1.5 + 0.5 + 64.0 = 166.0 ms
    assert math.isclose(j["symbolic_latency_cold_q1_ms"], 66.0, rel_tol=1e-9)
    assert math.isclose(j["total_latency_cold_q1_ms"], 166.0, rel_tol=1e-9)
    # Amortized Q=64: 100.0 + 1.5 + 0.5 + 64.0/64.0 = 103.0 ms
    assert math.isclose(j["symbolic_latency_amort_q64_ms"], 3.0, rel_tol=1e-9)
    assert math.isclose(j["total_latency_amort_q64_ms"], 103.0, rel_tol=1e-9)
    assert j["total_latency_amort_q64_ms"] < j["total_latency_cold_q1_ms"]
    # Joint compute: neural + symbolic equiv
    assert math.isclose(
        j["total_compute_gflops"],
        500.0 + sym_blc["symbolic_compute_equiv_gflops"],
        rel_tol=1e-9,
    )
    # Cost per verified decision (100 items, 80 verified)
    assert math.isclose(cpv["ms_per_verified_cold"], 166.0 * 100.0 / 80.0, rel_tol=1e-6)
    assert math.isclose(cpv["ms_per_verified_amort64"], 103.0 * 100.0 / 80.0, rel_tol=1e-6)
    assert math.isclose(cpv["vram_gb_sec_per_verified"], (5.0 * (166.0 * 100.0 / 1000.0)) / 80.0, rel_tol=1e-5)
    assert math.isclose(cpv["total_gflops_per_verified"], j["total_compute_gflops"] * 100.0 / 80.0, rel_tol=1e-5)


def test_zero_verified_decisions_returns_none_never_zero() -> None:
    """When verified_decisions == 0, every cost_per_verified metric MUST be None (never 0 or ZeroDivisionError)."""
    wp, rv, ws = _sample_axes()
    sym_none = build_external_symbolic_axis(symbolic_mode="none")
    sym_rep = build_external_symbolic_axis(
        symbolic_mode="format_only_repair",
        symbolic_code_zstd_bytes=1200,
        extraction_calls=1,
        extraction_latency_ms=0.05,
        solver_peak_rss_bytes=32_768,
    )
    zero_stand = build_cb22_cost_ledger(
        arm_id="Zero-Stand",
        weight_precision=wp,
        recurrent_visits=rv,
        workspace_size=ws,
        external_symbolic_cost=sym_none,
        neural_peak_hbm_bytes=4_000_000_000,
        neural_latency_ms=500.0,
        n_items=128,
        verified_decisions=0,
    )
    for k in (
        "ms_per_verified_cold",
        "ms_per_verified_amort64",
        "vram_gb_sec_per_verified",
        "vram_gb_sec_per_verified_amort64",
        "total_gflops_per_verified",
    ):
        assert zero_stand["cost_per_verified_decision"][k] is None

    zero_hyb = build_cb22_cost_ledger(
        arm_id="Zero-Hyb",
        weight_precision=wp,
        recurrent_visits=rv,
        workspace_size=ws,
        external_symbolic_cost=sym_rep,
        neural_peak_hbm_bytes=4_000_000_000,
        neural_latency_ms=500.0,
        n_items=128,
        verified_decisions=0,
    )
    c_both_zero = compare_standalone_vs_hybrid_cost(zero_stand, zero_hyb)
    assert c_both_zero["cost_per_verified_comparison"]["headline_cold_verdict"] == "both_zero_verified"

    unlocked_hyb = build_cb22_cost_ledger(
        arm_id="Unlocked-Hyb",
        weight_precision=wp,
        recurrent_visits=rv,
        workspace_size=ws,
        external_symbolic_cost=sym_rep,
        neural_peak_hbm_bytes=4_000_000_000,
        neural_latency_ms=500.0,
        n_items=128,
        verified_decisions=16,
    )
    c_unlock = compare_standalone_vs_hybrid_cost(zero_stand, unlocked_hyb)
    assert c_unlock["cost_per_verified_comparison"]["headline_cold_verdict"] == "unlocked_from_zero_verified"

    # Overhead with zero verified gain strictly worsens cost_per_verified_decision
    nonzero_stand = build_cb22_cost_ledger(
        arm_id="NonZero-Stand",
        weight_precision=wp,
        recurrent_visits=rv,
        workspace_size=ws,
        external_symbolic_cost=sym_none,
        neural_peak_hbm_bytes=4_000_000_000,
        neural_latency_ms=500.0,
        n_items=128,
        verified_decisions=50,
    )
    same_ver_hyb = build_cb22_cost_ledger(
        arm_id="SameVer-Hyb",
        weight_precision=wp,
        recurrent_visits=rv,
        workspace_size=ws,
        external_symbolic_cost=sym_rep,
        neural_peak_hbm_bytes=4_000_000_000,
        neural_latency_ms=500.0,
        n_items=128,
        verified_decisions=50,
    )
    c_worse = compare_standalone_vs_hybrid_cost(nonzero_stand, same_ver_hyb)
    assert c_worse["cost_per_verified_comparison"]["headline_cold_verdict"] == "worsened"


def test_cb22_schema_resource_cost_conformance() -> None:
    """`to_cb22_resource_cost` produces exact Draft 2020-12 schema-valid `resourceCost` dicts."""
    wp, rv, ws = _sample_axes()
    sym_blc = build_external_symbolic_axis(
        symbolic_mode="bounded_blc",
        symbolic_code_zstd_bytes=2048,
        extraction_calls=1,
        extraction_latency_ms=0.25,
        solver_calls=1,
        solver_latency_ms=0.1,
        compile_latency_ms=6.4,
        solver_nodes_explored=2,
        blc_compaction_steps=5,
        solver_peak_rss_bytes=65_536,
    )
    ledger = build_cb22_cost_ledger(
        arm_id="Schema-Check",
        weight_precision=wp,
        recurrent_visits=rv,
        workspace_size=ws,
        external_symbolic_cost=sym_blc,
        neural_peak_hbm_bytes=4_990_440_960,
        neural_latency_ms=2782.11,
        n_items=128,
        verified_decisions=116,
    )

    ev = make_evidence_item(
        evidence_id="ev_1",
        pillar="west",
        source_doc_id="DOC-1",
        verbatim_span="verified=true reading=350",
    )
    cl = make_constraint_clause(
        clause_id="cl_1",
        kind="hard_fact",
        variables=["reading"],
        predicate="reading == 350",
        evidence_ids=["ev_1"],
    )

    for use_amort in (False, True):
        rc = to_cb22_resource_cost(ledger, use_amortized_q64=use_amort)
        rec = make_cb22_record(
            case_id=f"cb22:test:west:amort_{use_amort}",
            root_id="root_test_01",
            pillar="west",
            regime="clean_grounded",
            split="dev",
            evidence=[ev],
            constraints=[cl],
            decision={
                "status": "ANSWER",
                "solver_mode": "bounded_blc",
                "raw_output": '{"status":"ANSWER","answer":"350"}',
                "repaired_output": None,
                "answer_payload": {"answer": "350"},
                "evidence_citations": ["ev_1"],
                "stage_attribution": "VERIFIED_CORRECT",
                "verified_correct": True,
                "false_consistency": False,
                "privacy_leak": False,
                "is_oracle_upper_bound": False,
            },
            contract_metrics={
                "syntactic_valid": True,
                "enum_compliant": True,
                "evidence_grounded": True,
                "semantic_correct_given_valid": True,
                "unconditional_verified_utility": 1.0,
            },
            resource_cost=rc,
        )
        errors = validate_cb22_record(rec)
        assert errors == [], f"Schema validation failed for use_amort={use_amort}: {errors}"

    # Amortized latency is strictly lower than cold latency in exported resourceCost
    assert ledger["cb22_resource_cost_amort_q64"]["total_latency_ms"] < (
        ledger["cb22_resource_cost_cold_q1"]["total_latency_ms"]
    )


def test_cb21_receipt_adapter_matches_exact_v21_numbers() -> None:
    """Lossless extraction from cached CB21 NB43-BF16 receipt preserves exact MDL/HBM/VRAM-GB-s."""
    nb43_path = CB21_CONFIRM_DIR / "cb21_receipt_NB43-BF16.json"
    receipt = json.loads(nb43_path.read_text(encoding="utf-8"))
    axes = neural_axes_from_cb21_receipt(receipt)
    sym_none = build_external_symbolic_axis(symbolic_mode="none")
    ledger = build_cb22_cost_ledger(
        arm_id=axes["arm_id"],
        weight_precision=axes["weight_precision"],
        recurrent_visits=axes["recurrent_visits"],
        workspace_size=axes["workspace_size"],
        external_symbolic_cost=sym_none,
        neural_peak_hbm_bytes=axes["neural_peak_hbm_bytes"],
        neural_latency_ms=axes["neural_latency_ms"],
        n_items=axes["n_items"],
        verified_decisions=axes["verified_decisions"],
        mean_generated_tokens_per_item=axes["mean_generated_tokens_per_item"],
    )
    v21_ledger = receipt["four_axis_cost_ledger"]
    assert ledger["weight_precision"]["total_mdl_bytes"] == v21_ledger["total_mdl_bytes"]
    assert ledger["recurrent_visits"]["latent_state_bytes"] == v21_ledger["latent_state_bytes"]
    assert ledger["workspace_size"]["working_context_bytes"] == v21_ledger["working_context_bytes"]
    assert math.isclose(
        ledger["cost_per_verified_decision"]["vram_gb_sec_per_verified"],
        v21_ledger["realized_inference_cost"]["gpu_vram_gb_sec_per_verified_decision"],
        rel_tol=1e-3,
    )


def test_generated_cost_panel_and_gpu_npu_manifest_completeness() -> None:
    """Verify freshly generated Agent C panel and Phase-2 GPU/NPU manifest integrity and path hygiene."""
    assert PANEL_JSON.is_file(), f"Missing generated panel receipt: {PANEL_JSON}"
    assert MANIFEST_JSON.is_file(), f"Missing generated manifest: {MANIFEST_JSON}"

    panel_raw = PANEL_JSON.read_text(encoding="utf-8")
    manifest_raw = MANIFEST_JSON.read_text(encoding="utf-8")

    # Strict path hygiene: never embed local Windows paths
    for label, raw_txt in (
        ("agent_c_cost_panel.json", panel_raw),
        ("gpu_npu_preregistered_manifest.json", manifest_raw),
    ):
        for forbidden in ("C:\\", "D:\\", "C:/", "D:/", "\\Users\\", "/Users/", "OneDrive"):
            assert forbidden not in raw_txt, f"Forbidden local path fragment {forbidden!r} found in {label}"

    panel = json.loads(panel_raw)
    manifest = json.loads(manifest_raw)

    # Verify canonical SHA-256 seals on both artifacts
    panel_check = copy.deepcopy(panel)
    panel_sha = panel_check["receipt_sha256"]
    panel_check["receipt_sha256"] = None
    assert panel_sha == canonical_cb22_sha256(panel_check)

    manifest_check = copy.deepcopy(manifest)
    manifest_sha = manifest_check["manifest_sha256"]
    manifest_check["manifest_sha256"] = None
    assert manifest_sha == canonical_cb22_sha256(manifest_check)

    # Panel checks: all 14 CB21 arms, both hardware caveats, all 9 isolation contrasts clean
    assert panel["cb21_confirm_arms_count"] == 14
    assert len(panel["arms"]) == 14
    assert panel["provenance"] in ("cached_cb21_plus_cpu_microbench", "cached_cb21_plus_agent_ab_receipts")
    assert panel["cpu_only_phase_1_enforced"] is True
    assert panel["blc17_72_world_reserve_untouched"] is True
    assert "NB43-BF16" in panel["hardware_caveats_registry"]
    assert "DG-Aleph-1B-Stage2-Loop1" in panel["hardware_caveats_registry"]
    assert "DG-Aleph-1B-Stage2-FullWS" in panel["hardware_caveats_registry"]
    assert len(panel["axis_isolation_contrasts"]) == 9
    assert all(c["isolation_clean"] for c in panel["axis_isolation_contrasts"])

    # Every hybrid profile on every arm must strictly bill non-zero symbolic cost
    for arm_id, entry in panel["arms"].items():
        assert entry["standalone"]["external_symbolic_cost"]["symbolic_mode"] == "none"
        for mode in ("format_only_repair", "exact_solver", "confidence_weighted_exact", "bounded_blc"):
            prof = entry["hybrid_profiles"][mode]
            sym = prof["ledger"]["external_symbolic_cost"]
            assert sym["symbolic_code_zstd_bytes"] > 0, f"{arm_id}:{mode} zero zstd bytes"
            assert sym["solver_peak_rss_bytes"] > 0, f"{arm_id}:{mode} zero RSS"
            assert sym["symbolic_compute_equiv_gflops"] > 0.0, f"{arm_id}:{mode} zero GFLOPs"
            assert prof["standalone_vs_hybrid"]["symbolic_overhead_deltas"]["delta_symbolic_cost_positive"] is True

    # Zero-verified arms must report None cost/verified
    for zero_arm in ("NB43-BF16-Loop1", "DG-Aleph-1B-Stage2-NF4", "DG-Aleph-1B-Stage2-Loop1"):
        assert panel["arms"][zero_arm]["standalone"]["cost_per_verified_decision"]["ms_per_verified_cold"] is None

    # Manifest checks: preregistered only, NPU-first lane, RTX 5080 vramorama lane, custody, MAM-02 gates
    assert manifest["execution_status"] == "PREREGISTERED_NOT_EXECUTED"
    assert manifest["phase_1_cpu_only_enforced"] is True
    assert manifest["custody_and_split_rules"]["blc17_72_world_reserve"]["sealed"] is True
    assert manifest["custody_and_split_rules"]["blc17_72_world_reserve"]["access_policy"] == "STRICTLY_FORBIDDEN"

    npu = manifest["npu_first_lane"]
    assert npu["gpu_vram_usage_mib"] == 0
    npu_ids = {m["model_id"] for m in npu["models"]}
    assert {"nanbeige-4.2-3b", "dory-1.0-4b", "bonsai-2:2b", "bonsai-2:4b", "bonsai-2:9b"} <= npu_ids

    gpu = manifest["rtx5080_cuda_lane"]
    sched = gpu["scheduler"]
    assert sched["tool"] == "vramorama"
    assert sched["modern_standby_guard"] is True
    assert "--max-commit" in sched["mandatory_flags"]
    assert "--guard-power" in sched["mandatory_flags"]
    assert "--restart" in sched["mandatory_flags"]
    ckpt_keys = {c["checkpoint_key"] for c in gpu["immutable_checkpoints"]}
    assert ckpt_keys == {"nanbeige43_3b", "basil_1b", "dg_aleph_1b_stage2"}
    for ckpt in gpu["immutable_checkpoints"]:
        assert len(ckpt["weights_sha256"]) == 64

    gates = manifest["evalmath_mam02_promotion_gates"]
    assert gates["external_symbolic_accounting_gates"]["symbolic_never_free"] is True
    assert gates["non_compensatory_four_pillar_gates"]["forbid_aggregate_masked_regression"] is True
    assert gates["cross_bench_handoff_gates"]["agonist_observer"]["writes_enabled"] is False
