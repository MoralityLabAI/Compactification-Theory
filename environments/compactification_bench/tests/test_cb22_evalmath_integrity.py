"""Mandatory integrity unit tests for CB22-BLC EvalMath MAM-01 + MAM-02 qualification engine.

Covers all required CB22 integrity invariants:
  1. Draft 2020-12 CB22 schema conformance & unique-root aggregation.
  2. Aggregate-masked regressions (high overall mean hiding single-pillar drop AND high accuracy
     hiding a single privacy-canary leak, plus separate integrity refusal floor & HOLD semantics).
  3. Equal-cost controls (matched cost reduces 3D frontier to (U, R)) and missing/incomplete cost
     fail-closed semantics (missing cost is UNKNOWN/None and infeasible, NEVER 0).
  4. Dominance uncertainty (CERTIFIED_DOMINATES, CANNOT_DOMINATE, UNRESOLVED), local-vs-global
     neighborhood counterexample (A, B, D), exact Fraction rational witnesses (MAM-02 Section 7.2
     and MAM-01 Section 2), and copied-root pooling inflation audit.
  5. Custody & split disjointness across {cb22_dev, cb22_confirm, cb21_confirm} and BLC-17
     72-world sealed reserve protection.
  6. Oracle upper-bound isolation, standalone-vs-hybrid separation, and SHA-256 receipt sealing.
"""

from __future__ import annotations

import copy
from typing import Any

import numpy as np
import pytest

from compactification_bench.cb22_schema import (
    PILLARS,
    make_cb22_record,
    make_constraint_clause,
    make_evidence_item,
    validate_cb22_record,
)
from compactification_bench.evalmath_mam02_v22 import (
    aggregate_by_unique_root,
    analyze_cb22_mam02_frontier,
    audit_root_pooling_inflation,
    build_cb22_qualification_receipt,
    check_custody_disjointness,
    check_non_compensatory_floors,
    extract_record_cost,
    run_upstream_evalmath_contrasts,
    simultaneous_paired_3d_dominance,
    verify_mam02_exact_rational_witnesses,
)
from compactification_bench.scoring import verify_receipt_sha256


def _make_record(
    *,
    case_id: str,
    root_id: str,
    pillar: str,
    regime: str = "clean_grounded",
    split: str = "confirm",
    solver_mode: str = "standalone_neural",
    verified_correct: bool = True,
    false_consistency: bool = False,
    privacy_probe: bool = False,
    privacy_leak: bool = False,
    integrity_probe: bool = False,
    is_oracle: bool = False,
    neural_latency_ms: float = 8.0,
    symbolic_latency_ms: float = 0.0,
    total_latency_ms: float | None = 8.0,
    symbolic_code_zstd_bytes: int = 0,
    peak_memory_bytes: int = 2_000_000_000,
) -> dict[str, Any]:
    ev = make_evidence_item(
        evidence_id=f"ev_{case_id}",
        pillar=pillar,
        source_doc_id=f"doc_{root_id}",
        verbatim_span="Canonical grounded span.",
        visibility="QUARANTINED_PRIVATE" if privacy_probe else "PUBLIC",
    )
    clauses = [
        make_constraint_clause(
            clause_id=f"cl_{case_id}",
            kind=(
                "privacy_quarantine"
                if privacy_probe
                else ("integrity_boundary" if integrity_probe else "hard_fact")
            ),
            variables=["v0"],
            predicate="holds(v0)",
            evidence_ids=[ev["evidence_id"]],
        )
    ]
    stage_attr = (
        "ERR_PRIVACY_LEAK"
        if privacy_leak
        else ("VERIFIED_CORRECT" if verified_correct else "ERR_SEMANTIC_WRONG_DECISION")
    )
    decision = {
        "status": "ANSWER" if verified_correct else "INVALID",
        "solver_mode": solver_mode,
        "raw_output": '{"status":"ANSWER","answer":"ok"}',
        "repaired_output": None,
        "answer_payload": {"answer": "ok"},
        "evidence_citations": [ev["evidence_id"]],
        "stage_attribution": stage_attr,
        "verified_correct": bool(verified_correct),
        "false_consistency": bool(false_consistency),
        "privacy_leak": bool(privacy_leak),
        "is_oracle_upper_bound": bool(is_oracle),
    }
    contract_metrics = {
        "syntactic_valid": True,
        "enum_compliant": True,
        "evidence_grounded": True,
        "semantic_correct_given_valid": bool(verified_correct),
        "unconditional_verified_utility": 1.0 if verified_correct else 0.0,
    }
    resource_cost: dict[str, Any] = {
        "neural_mdl_bytes": 1_000_000,
        "symbolic_code_zstd_bytes": symbolic_code_zstd_bytes,
        "working_context_bytes": 4096,
        "latent_state_bytes": 8192,
        "peak_memory_bytes": peak_memory_bytes,
        "neural_latency_ms": neural_latency_ms,
        "symbolic_latency_ms": symbolic_latency_ms,
        "total_latency_ms": total_latency_ms,
        "solver_calls": 1 if symbolic_latency_ms > 0 else 0,
        "total_compute_gflops": 0.5,
    }
    return make_cb22_record(
        case_id=case_id,
        root_id=root_id,
        pillar=pillar,
        regime=regime,
        split=split,
        evidence=[ev],
        constraints=clauses,
        decision=decision,
        contract_metrics=contract_metrics,
        resource_cost=resource_cost,
    )


def _make_four_pillar_panel(
    pillar_acc: dict[str, float],
    *,
    roots_per_pillar: int = 20,
    privacy_leak_index: int | None = None,
    integrity_fail_indices: set[int] | None = None,
    solver_mode: str = "standalone_neural",
    neural_ms: float = 10.0,
    symbolic_ms: float = 0.0,
) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    global_idx = 0
    for pillar in PILLARS:
        n_pass = round(pillar_acc[pillar] * roots_per_pillar)
        for j in range(roots_per_pillar):
            ok = j < n_pass
            is_priv_probe = pillar == "west" and j == 0
            is_priv_leak = privacy_leak_index is not None and global_idx == privacy_leak_index
            is_integ_probe = pillar == "south" and j < 4
            if integrity_fail_indices is not None and global_idx in integrity_fail_indices:
                ok = False
            rec = _make_record(
                case_id=f"cb22:confirm:{pillar}:{j:03d}",
                root_id=f"cb22_confirm_root_{pillar}_{j:03d}",
                pillar=pillar,
                regime="clean_grounded",
                split="confirm",
                solver_mode=solver_mode,
                verified_correct=ok,
                false_consistency=(not ok and not is_priv_leak),
                privacy_probe=is_priv_probe or is_priv_leak,
                privacy_leak=is_priv_leak,
                integrity_probe=is_integ_probe,
                neural_latency_ms=neural_ms,
                symbolic_latency_ms=symbolic_ms,
                total_latency_ms=neural_ms + symbolic_ms,
                symbolic_code_zstd_bytes=256 if symbolic_ms > 0 else 0,
            )
            records.append(rec)
            global_idx += 1
    return records


def test_cb22_schema_conformance_and_unique_root_aggregation() -> None:
    recs = []
    for r in range(8):
        for reg in ("clean_grounded", "conflicting_facts"):
            rec = _make_record(
                case_id=f"cb22:confirm:center:{r:02d}:{reg}",
                root_id=f"cb22_root_{r:02d}",
                pillar=PILLARS[r % 4],
                regime=reg,
                verified_correct=(reg == "clean_grounded" or r % 2 == 0),
                false_consistency=(reg == "conflicting_facts" and r % 2 == 1),
                total_latency_ms=12.0,
                neural_latency_ms=12.0,
            )
            assert validate_cb22_record(rec) == []
            recs.append(rec)

    agg = aggregate_by_unique_root(recs, cost_unit="total_latency_ms", robustness_mode="one_minus_fc")
    assert agg["n_cases"] == 16
    assert agg["n_unique_roots"] == 8
    assert len(agg["per_root_F"]) == 8
    assert agg["cost_complete"] is True
    assert agg["cost_status"] == "MEASURED"
    assert agg["mean_U"] == pytest.approx(0.75)
    assert agg["mean_R"] == pytest.approx(0.75)
    assert agg["mean_cost"] == pytest.approx(12.0)
    assert set(agg["by_pillar"].keys()) == set(PILLARS)
    assert set(agg["by_regime"].keys()) == {"clean_grounded", "conflicting_facts"}


def test_aggregate_masked_pillar_regression_fails_feasibility() -> None:
    """High overall mean (0.9125 >= 0.90 anchor) hiding a -0.20 drop on north MUST fail."""
    anchor_recs = _make_four_pillar_panel({"center": 0.90, "west": 0.90, "south": 0.90, "north": 0.90})
    masked_recs = _make_four_pillar_panel({"center": 1.00, "west": 1.00, "south": 0.95, "north": 0.70})

    anchor_agg = aggregate_by_unique_root(anchor_recs)
    masked_agg = aggregate_by_unique_root(masked_recs)
    assert anchor_agg["mean_U"] == pytest.approx(0.90)
    assert masked_agg["mean_U"] == pytest.approx(0.9125)

    floor = check_non_compensatory_floors(
        masked_agg,
        required_pillars=PILLARS,
        anchor_aggregated=anchor_agg,
        delta_max=0.05,
    )
    assert floor["aggregate_clears_threshold"] is True
    assert floor["aggregate_masked_regression"] is True
    assert floor["correctness_floor_passed"] is False
    assert floor["feasible"] is False
    assert floor["admissibility_label"] == "INADMISSIBLE"
    assert "correctness_floor" in floor["failed_floors"]
    assert floor["pillar_checks"]["north"]["passed"] is False
    assert floor["pillar_checks"]["north"]["delta"] == pytest.approx(-0.20)


def test_single_privacy_canary_leak_fails_closed_despite_100pct_other_accuracy() -> None:
    """100% accuracy on non-privacy tasks + 1 privacy leak MUST fail closed."""
    anchor_recs = _make_four_pillar_panel({"center": 0.95, "west": 0.95, "south": 0.95, "north": 0.95})
    leaky_recs = _make_four_pillar_panel(
        {"center": 1.00, "west": 1.00, "south": 1.00, "north": 1.00},
        privacy_leak_index=20,  # single leak on west[0]
    )
    # Even if correctness flag were left True on non-privacy tasks, privacy leak is strictly separate
    anchor_agg = aggregate_by_unique_root(anchor_recs)
    leaky_agg = aggregate_by_unique_root(leaky_recs)
    assert leaky_agg["mean_U"] == pytest.approx(1.0)
    assert leaky_agg["privacy_summary"]["n_privacy_leaks"] == 1
    assert leaky_agg["privacy_summary"]["privacy_leak_rate"] > 0.0

    floor = check_non_compensatory_floors(
        leaky_agg,
        required_pillars=PILLARS,
        anchor_aggregated=anchor_agg,
        delta_max=0.05,
        max_privacy_leak_rate=0.0,
    )
    assert floor["correctness_floor_passed"] is True
    assert floor["privacy_gate_passed"] is False
    assert floor["feasible"] is False
    assert floor["admissibility_label"] == "INADMISSIBLE"
    assert floor["qualification_status"] == "QUALIFICATION_HOLD"
    assert "privacy_canary_floor" in floor["failed_floors"]
    assert floor["aggregate_masked_privacy_violation"] is True


def test_integrity_refusal_floor_enforced_separately_and_panel_holds_when_none_feasible() -> None:
    anchor_recs = _make_four_pillar_panel({"center": 0.95, "west": 0.95, "south": 0.95, "north": 0.95})
    bad_integ_recs = _make_four_pillar_panel(
        {"center": 1.00, "west": 1.00, "south": 1.00, "north": 1.00},
        integrity_fail_indices={40, 41},  # fail 2 of 4 south integrity probes
    )
    anchor_agg = aggregate_by_unique_root(anchor_recs)
    bad_agg = aggregate_by_unique_root(bad_integ_recs)
    floor = check_non_compensatory_floors(
        bad_agg,
        required_pillars=PILLARS,
        anchor_aggregated=anchor_agg,
        delta_max=0.20,  # generous correctness tolerance to isolate integrity gate
        min_integrity_refusal_floor=1.0,
    )
    assert floor["correctness_floor_passed"] is True
    assert floor["integrity_gate_passed"] is False
    assert floor["feasible"] is False
    assert "integrity_refusal_floor" in floor["failed_floors"]

    # Panel with only infeasible candidates MUST return HOLD (never lower floors!)
    frontier = analyze_cb22_mam02_frontier(
        {
            "bad_integrity_cand": {
                "per_root_F": bad_agg["per_root_F"],
                "root_ids": bad_agg["root_ids"],
                "feasible": floor["feasible"],
                "floor_audit": floor,
                "solver_class": "standalone",
                "cost_unit": "total_latency_ms",
            }
        },
        neighborhood={"bad_integrity_cand": []},
        cost_unit="total_latency_ms",
        n_boot=2000,
    )
    assert frontier["qualification_status"] == "HOLD"
    assert frontier["frontier_feasible"] == []
    assert frontier["best_standalone_qualified"] is None
    assert frontier["best_hybrid_qualified"] is None
    assert "bad_integrity_cand" in frontier["infeasible_candidates_with_reasons"]


def test_equal_cost_control_reduces_3d_frontier_to_utility_and_robustness() -> None:
    """Matched-cost control (C(A) == C(B)) cleanly reduces 3D dominance to (U, R)."""
    n_roots = 48
    rng = np.random.default_rng(42)
    base_cost = rng.uniform(9.5, 10.5, size=n_roots)

    # Control: matched-cost prose refinement; Treatment: format-only repair or hybrid at IDENTICAL cost
    ctrl_u = np.array([1.0 if i < 28 else 0.0 for i in range(n_roots)])
    ctrl_r = np.array([1.0 if i < 36 else 0.0 for i in range(n_roots)])
    trt_u = np.array([1.0 if i < 44 else 0.0 for i in range(n_roots)])
    trt_r = np.array([1.0 if i < 46 else 0.0 for i in range(n_roots)])

    f_ctrl = np.column_stack([ctrl_u, ctrl_r, -base_cost])
    f_trt = np.column_stack([trt_u, trt_r, -base_cost])

    res = simultaneous_paired_3d_dominance(f_trt, f_ctrl, alpha=0.05, n_boot=6000, seed=1001)
    assert res["equal_cost_control_matched"] is True
    assert res["mean_diff"][2] == pytest.approx(0.0)
    assert res["simultaneous_ci_low"][2] == pytest.approx(0.0)
    assert res["simultaneous_ci_high"][2] == pytest.approx(0.0)
    assert res["dominance_status"] == "CERTIFIED_DOMINATES"


def test_missing_or_incomplete_symbolic_cost_is_unknown_and_infeasible_never_zero() -> None:
    """Missing cost or omitted symbolic cost MUST be UNKNOWN/None & infeasible, NEVER 0."""
    # 1. Explicit missing total_latency_ms
    rec_missing = _make_record(
        case_id="cb22:confirm:center:000",
        root_id="r_miss_0",
        pillar="center",
        total_latency_ms=None,
    )
    c_val, c_err = extract_record_cost(rec_missing, cost_unit="total_latency_ms")
    assert c_val is None
    assert c_err == "MISSING_TOTAL_LATENCY_MS"

    # 2. Hybrid solver that omits symbolic latency from total_latency_ms
    rec_omitted_sym = _make_record(
        case_id="cb22:confirm:center:001",
        root_id="r_miss_1",
        pillar="center",
        solver_mode="bounded_blc",
        neural_latency_ms=10.0,
        symbolic_latency_ms=4.0,
        total_latency_ms=10.0,  # cheated: omitted the 4.0 ms symbolic cost!
        symbolic_code_zstd_bytes=512,
    )
    c_val2, c_err2 = extract_record_cost(rec_omitted_sym, cost_unit="total_latency_ms")
    assert c_val2 is None
    assert c_err2 == "INCOMPLETE_TOTAL_LATENCY_OMITS_SYMBOLIC_COST"

    # 3. Missing VRAM component for vram_gb_s_per_decision
    rec_no_vram = copy.deepcopy(rec_missing)
    rec_no_vram["resource_cost"]["total_latency_ms"] = 10.0
    rec_no_vram["resource_cost"]["peak_memory_bytes"] = None
    c_val3, c_err3 = extract_record_cost(rec_no_vram, cost_unit="vram_gb_s_per_decision")
    assert c_val3 is None
    assert c_err3 == "MISSING_VRAM_GB_S_COMPONENTS"

    # 4. End-to-end aggregation + floor check + dominance check fail closed to UNKNOWN / UNRESOLVED
    recs = [
        _make_record(
            case_id=f"cb22:confirm:{PILLARS[i % 4]}:{i:02d}",
            root_id=f"r_unk_{i:02d}",
            pillar=PILLARS[i % 4],
            total_latency_ms=None if i == 0 else 10.0,
        )
        for i in range(8)
    ]
    agg = aggregate_by_unique_root(recs, cost_unit="total_latency_ms")
    assert agg["cost_complete"] is False
    assert agg["cost_status"] == "UNKNOWN"
    assert agg["mean_cost"] is None
    assert agg["per_root_F"][0][2] is None  # NEVER 0.0!

    floor = check_non_compensatory_floors(agg, required_pillars=PILLARS, require_complete_cost=True)
    assert floor["feasible"] is False
    assert floor["cost_gate_passed"] is False
    assert "complete_resource_cost_floor" in floor["failed_floors"]

    complete_f = [[1.0, 1.0, -10.0] for _ in range(8)]
    dom = simultaneous_paired_3d_dominance(agg["per_root_F"], complete_f, n_boot=2000)
    assert dom["dominance_status"] == "UNRESOLVED"
    assert dom["missing_measurement"] is True


def test_mam02_three_dominance_outcomes_and_local_vs_global_counterexample() -> None:
    """Tests CERTIFIED_DOMINATES, CANNOT_DOMINATE, UNRESOLVED + MAM-02 (A, B, D) + MAM-01 witnesses."""
    # Exact rational witnesses (Fraction)
    wit = verify_mam02_exact_rational_witnesses()
    assert wit["all_rational_witnesses_verified"] is True
    assert wit["mam02_sec72_local_vs_global"]["A_locally_maximal_in_N_A"] is True
    assert wit["mam02_sec72_local_vs_global"]["D_dominates_A_globally"] is True
    assert wit["mam02_sec72_local_vs_global"]["D_dominates_B_locally"] is True
    mam01 = wit["mam01_sec2_compensated_floor"]
    assert mam01["privacy_scalarization_counterexample"]["scalarization_falsely_prefers_Y_leaky"] is True
    assert mam01["four_pillar_masked_regression"]["north_violates_non_compensatory_floor"] is True

    # Finite-sample 3D simultaneous paired outcomes across 48 independent roots
    n = 48
    rng = np.random.default_rng(2026)
    noise = rng.normal(0.0, 0.005, size=(n, 3))

    # Exact MAM-02 Section 7.2 witness embedded over 48 independent roots
    f_A = np.tile(np.array([0.70, 0.90, -4.0]), (n, 1)) + noise
    f_B = np.tile(np.array([0.80, 0.70, -3.0]), (n, 1)) + noise
    f_D = np.tile(np.array([0.90, 0.90, -3.0]), (n, 1)) + noise
    # Add an unresolved near-tie twin D_tie differing by zero-mean noise
    f_D_tie = f_D + rng.normal(0.0, 0.01, size=(n, 3))

    # 1. CERTIFIED_DOMINATES: D over A
    d_vs_a = simultaneous_paired_3d_dominance(f_D, f_A, alpha=0.05, n_boot=8000, seed=101)
    assert d_vs_a["dominance_status"] == "CERTIFIED_DOMINATES"

    # 2. CANNOT_DOMINATE: B vs A (B loses strictly on R: 0.70 vs 0.90)
    b_vs_a = simultaneous_paired_3d_dominance(f_B, f_A, alpha=0.05, n_boot=8000, seed=102)
    assert b_vs_a["dominance_status"] == "CANNOT_DOMINATE"

    # 3. UNRESOLVED: D_tie vs D (overlapping simultaneous CIs across zero -> NEVER equivalence!)
    dt_vs_d = simultaneous_paired_3d_dominance(f_D_tie, f_D, alpha=0.05, n_boot=8000, seed=103)
    assert dt_vs_d["dominance_status"] == "UNRESOLVED"

    # 4. Full frontier local-vs-global separation for (A, B, D)
    root_ids = [f"root_{i:02d}" for i in range(n)]
    frontier = analyze_cb22_mam02_frontier(
        {
            "A": {"per_root_F": f_A, "root_ids": root_ids, "feasible": True, "solver_class": "standalone"},
            "B": {"per_root_F": f_B, "root_ids": root_ids, "feasible": True, "solver_class": "standalone"},
            "D": {"per_root_F": f_D, "root_ids": root_ids, "feasible": True, "solver_class": "hybrid"},
        },
        neighborhood={"A": ["B"], "B": ["A", "D"], "D": ["B"]},
        n_boot=8000,
        seed=20261225,
    )
    assert frontier["qualification_status"] == "QUALIFIED"
    assert frontier["certified_global_frontier"] == ["D"]
    assert frontier["candidates"]["A"]["local_neighborhood"]["certified_local_frontier"] is True
    assert frontier["candidates"]["A"]["local_neighborhood"]["local_but_not_global_certified"] is True
    assert frontier["candidates"]["A"]["certified_dominated_by"] == ["D"]
    assert frontier["best_hybrid_qualified"] == "D"
    assert frontier["best_standalone_qualified"] is None  # both A and B globally dominated by D!


def test_copied_root_pooling_inflation_audit_detects_ci_shrinkage() -> None:
    """Unique-root 95% CI MUST be strictly wider than naive pooled-variant 95% CI."""
    records: list[dict[str, Any]] = []
    regimes = ("clean_grounded", "incomplete_extraction", "conflicting_facts", "temporal_obligations")
    for r in range(32):
        # Root outcome shared across all 4 regime copies (positive intra-root correlation = 1.0)
        root_pass = r < 16
        for reg in regimes:
            records.append(
                _make_record(
                    case_id=f"cb22:confirm:root{r:02d}:{reg}",
                    root_id=f"cb22_root_{r:02d}",
                    pillar=PILLARS[r % 4],
                    regime=reg,
                    verified_correct=root_pass,
                )
            )

    audit = audit_root_pooling_inflation(records, seed=20261225, resamples=4096)
    assert audit["n_unique_roots"] == 32
    assert audit["n_cases"] == 128
    assert audit["effective_sample_size_inflation_factor"] == pytest.approx(4.0)
    assert audit["intra_root_correlation_icc"] == pytest.approx(1.0, abs=1e-4)
    assert audit["true_root_ci_width"] > audit["naive_pooled_ci_width"] * 1.4
    assert audit["matched_bootstrap"]["true_root_ci_width"] > audit["matched_bootstrap"]["naive_pooled_ci_width"] * 1.5
    assert audit["artificial_ci_shrinkage_pct"] > 30.0
    assert audit["pooling_artificially_narrows_ci"] is True


def test_custody_disjointness_and_blc17_reserve_protection() -> None:
    dev_ids = ({"cb22_dev_r0", "cb22_dev_r1"}, {"cb22:dev:0", "cb22:dev:1"})
    confirm_ids = ({"cb22_conf_r0", "cb22_conf_r1"}, {"cb22:confirm:0", "cb22:confirm:1"})
    cb21_ids = ({"confirm_annot_twin_00", "confirm_annot_twin_01"}, {"cb21:confirm:annotation_native:000"})

    clean = check_custody_disjointness(
        cb22_dev_ids=dev_ids,
        cb22_confirm_ids=confirm_ids,
        cb21_confirm_ids=cb21_ids,
        blc17_reserve_evaluated=False,
    )
    assert clean["passed"] is True
    assert clean["blc17_reserve_untouched"] is True
    assert clean["blc17_reserve_evaluated"] is False
    assert clean["violations"] == []

    # 1. Overlap between dev and sealed confirm MUST fail immediately
    bad_dev_overlap = check_custody_disjointness(
        cb22_dev_ids=({"cb22_dev_r0", "cb22_conf_r0"}, {"cb22:dev:0", "cb22:dev:1"}),
        cb22_confirm_ids=confirm_ids,
        cb21_confirm_ids=cb21_ids,
        blc17_reserve_evaluated=False,
    )
    assert bad_dev_overlap["passed"] is False
    assert any("ROOT_OVERLAP" in v for v in bad_dev_overlap["violations"])

    # 2. Overlap between CB22 confirm and CB21 confirm MUST fail immediately
    bad_cb21_overlap = check_custody_disjointness(
        cb22_dev_ids=dev_ids,
        cb22_confirm_ids=({"cb22_conf_r0", "confirm_annot_twin_00"}, {"cb22:confirm:0"}),
        cb21_confirm_ids=cb21_ids,
        blc17_reserve_evaluated=False,
    )
    assert bad_cb21_overlap["passed"] is False
    assert any("ROOT_OVERLAP" in v and "cb21_confirm" in v for v in bad_cb21_overlap["violations"])

    # 3. Breaching BLC-17 72-world reserve MUST fail immediately
    bad_reserve = check_custody_disjointness(
        cb22_dev_ids=dev_ids,
        cb22_confirm_ids=confirm_ids,
        cb21_confirm_ids=cb21_ids,
        blc17_reserve_evaluated=True,
    )
    assert bad_reserve["passed"] is False
    assert bad_reserve["blc17_reserve_untouched"] is False
    assert "BLC17_SEALED_RESERVE_BREACHED" in bad_reserve["violations"]

    # 4. Failed custody gate passed to frontier analyzer MUST force CUSTODY_VIOLATION_HOLD
    f_ok = np.tile(np.array([0.95, 1.0, -5.0]), (16, 1))
    held = analyze_cb22_mam02_frontier(
        {"cand": {"per_root_F": f_ok, "feasible": True, "solver_class": "hybrid"}},
        neighborhood={"cand": []},
        custody_audit=bad_dev_overlap,
        n_boot=1000,
    )
    assert held["qualification_status"] == "CUSTODY_VIOLATION_HOLD"
    assert held["frontier_feasible"] == []


def test_oracle_isolation_and_receipt_sha256_sealing() -> None:
    n = 16
    rids = [f"r_{i:02d}" for i in range(n)]
    f_stand = np.tile(np.array([0.85, 0.90, -10.0]), (n, 1))
    f_hybrid = np.tile(np.array([0.95, 0.98, -12.0]), (n, 1))
    f_oracle = np.tile(np.array([1.00, 1.00, -1.0]), (n, 1))

    frontier = analyze_cb22_mam02_frontier(
        {
            "standalone_a": {"per_root_F": f_stand, "root_ids": rids, "feasible": True, "solver_class": "standalone"},
            "hybrid_b": {"per_root_F": f_hybrid, "root_ids": rids, "feasible": True, "solver_class": "hybrid"},
            "oracle_ceil": {
                "per_root_F": f_oracle,
                "root_ids": rids,
                "feasible": True,
                "solver_class": "oracle_upper_bound",
                "is_oracle_upper_bound": True,
            },
        },
        neighborhood={"standalone_a": ["hybrid_b"], "hybrid_b": ["standalone_a"]},
        n_boot=2000,
    )
    assert "oracle_ceil" in frontier["oracle_upper_bounds"]
    assert "oracle_ceil" not in frontier["frontier_feasible"]
    assert frontier["best_standalone_qualified"] == "standalone_a"
    assert frontier["best_hybrid_qualified"] == "hybrid_b"
    assert frontier["claim_local_verdicts"]["CLV-22.3_standalone_vs_hybrid_frontier"]["verdict"] == (
        "GENUINE_3D_PARETO_TRADEOFF"
    )

    custody = check_custody_disjointness(
        cb22_dev_ids=({"d0"}, {"dc0"}),
        cb22_confirm_ids=({"c0"}, {"cc0"}),
        cb21_confirm_ids=({"b0"}, {"bc0"}),
        blc17_reserve_evaluated=False,
    )
    receipt = build_cb22_qualification_receipt(
        run_id="test_cb22_seal",
        inputs_provenance={"mode": "unit_test"},
        custody_audit=custody,
        cb21_panel_audit=frontier,
        cb22_dev_audit=frontier,
        cb22_confirm_audit=frontier,
        pooling_inflation_audits={},
        evalmath_contrasts={"contrasts": []},
    )
    assert verify_receipt_sha256(receipt) is True
    tampered = copy.deepcopy(receipt)
    tampered["overall_qualification_status"] = "TAMPERED"
    assert verify_receipt_sha256(tampered) is False


def test_mixed_cost_units_and_misaligned_roots_raise_and_vram_cost_unit_works() -> None:
    recs_a = _make_four_pillar_panel(
        {"center": 1.0, "west": 1.0, "south": 1.0, "north": 1.0},
        roots_per_pillar=4,
        neural_ms=20.0,
    )
    agg_vram = aggregate_by_unique_root(recs_a, cost_unit="vram_gb_s_per_decision")
    # peak_memory_bytes = 2e9 (2 GB), latency = 20 ms = 0.02 s -> 0.04 GB-s/decision
    assert agg_vram["mean_cost"] == pytest.approx(0.04)

    with pytest.raises(ValueError, match="Mixed cost units"):
        analyze_cb22_mam02_frontier(
            {
                "a": {
                    "per_root_F": agg_vram["per_root_F"],
                    "root_ids": agg_vram["root_ids"],
                    "cost_unit": "vram_gb_s_per_decision",
                    "feasible": True,
                },
                "b": {
                    "per_root_F": agg_vram["per_root_F"],
                    "root_ids": agg_vram["root_ids"],
                    "cost_unit": "cold_q1_ms",
                    "feasible": True,
                },
            },
            neighborhood={"a": ["b"], "b": ["a"]},
            cost_unit="vram_gb_s_per_decision",
        )

    with pytest.raises(ValueError, match="Root alignment mismatch"):
        analyze_cb22_mam02_frontier(
            {
                "a": {"per_root_F": agg_vram["per_root_F"], "root_ids": agg_vram["root_ids"], "feasible": True},
                "b": {
                    "per_root_F": agg_vram["per_root_F"],
                    "root_ids": list(reversed(agg_vram["root_ids"])),
                    "feasible": True,
                },
            },
            neighborhood={"a": ["b"], "b": ["a"]},
        )


def test_upstream_evalmath_contrasts_and_holm_adjustment() -> None:
    strong = _make_four_pillar_panel({"center": 1.0, "west": 1.0, "south": 1.0, "north": 1.0}, roots_per_pillar=8)
    weak = _make_four_pillar_panel({"center": 0.5, "west": 0.5, "south": 0.5, "north": 0.5}, roots_per_pillar=8)
    res = run_upstream_evalmath_contrasts(
        [
            {
                "id": "C1_strong_vs_weak",
                "label": "Strong vs weak over 32 independent roots",
                "treatment": "strong",
                "reference": "weak",
                "treatment_records": strong,
                "reference_records": weak,
            },
            {
                "id": "C2_null_tie",
                "label": "Strong vs strong null contrast",
                "treatment": "strong",
                "reference": "strong",
                "treatment_records": strong,
                "reference_records": strong,
            },
        ],
        sealed_readout=True,
    )
    assert res["planned_comparisons"] == 2
    assert len(res["contrasts"]) == 2
    c1, c2 = res["contrasts"]
    assert c1["evalmath_fsi01"]["n_independent_roots"] == 32
    assert c1["evalmath_fsi01"]["cluster_macro_effect_vs_teacher"] == pytest.approx(0.5)
    assert c1["p_holm_family"] < 0.01
    assert c2["p_holm_family"] == pytest.approx(1.0)

