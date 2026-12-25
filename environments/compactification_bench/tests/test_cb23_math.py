"""Comprehensive deterministic unit tests for CB23 Math Pillar (`cb23_math.py`)."""

from __future__ import annotations

import ast
import math
from fractions import Fraction
from pathlib import Path
from typing import Any

import pytest

from compactification_bench.cb23_math import (
    CROSS_TIER_ERROR_MSG,
    DEFAULT_5D_OBJECTIVES,
    DEFAULT_RESOURCE_BUDGET_SLICES,
    GIB,
    HARD_GATES,
    compare_candidates_interval_pareto,
    compare_interval_metric,
    compute_adaptation_breakeven,
    compute_interval_pareto_frontier,
    compute_lifecycle_cost,
    evaluate_resource_budget_slices,
    exact_compression_masked_regression_witness,
    exact_deployment_vs_adaptation_witness,
    exact_non_compensatory_impossibility_witness,
    qualify_non_compensatory,
)


def _metric(
    value: float | int | None,
    ci_95: list[float] | None = None,
    unit: str | None = None,
    measurement_class: str | None = "measured",
) -> dict[str, Any]:
    return {
        "value": value,
        "ci_95": ci_95,
        "unit": unit,
        "measurement_class": measurement_class,
    }


def _make_record(
    candidate_id: str = "cand_a",
    *,
    evidence_tier: str | None = "CB21",
    utility: float | None = 0.88,
    utility_ci: list[float] | None = None,
    semantic: float | None = 0.85,
    semantic_ci: list[float] | None = None,
    ood: float | None = 0.80,
    ood_ci: list[float] | None = None,
    gpu_s: float | None = 0.012,
    gpu_s_ci: list[float] | None = None,
    gpu_s_class: str | None = "measured",
    peak_hbm: int | None = 6 * GIB,
    peak_hbm_class: str | None = "measured",
    mdl_bytes: int | None = 3_500_000_000,
    mdl_class: str | None = "measured",
    latency_ms: float | None = 1500.0,
    latency_ci: list[float] | None = None,
    latency_class: str | None = "measured",
    adapt_gpuh: float | None = 0.0,
    adapt_ci: list[float] | None = None,
    adapt_class: str | None = None,
    accelerator_class: str | None = "rtx_5080_gpu",
    correctness: Any = True,
    authorization: Any = True,
    provenance: Any = True,
    privacy: Any = True,
    cost_complete: Any = True,
    worst_slice_delta: float | None = 0.0,
    delta_max: float = 0.05,
    aggregate_masked_regression: bool = False,
    anchor_utility: float | None = None,
) -> dict[str, Any]:
    resolved_adapt_cls = adapt_class
    if resolved_adapt_cls is None:
        if adapt_gpuh is None:
            resolved_adapt_cls = "not_measured"
        elif adapt_gpuh == 0.0:
            resolved_adapt_cls = "zero_exact"
        else:
            resolved_adapt_cls = "measured"

    vru: dict[str, Any] = {
        "value": utility,
        "ci_95": utility_ci,
        "unit": "ratio",
        "measurement_class": "measured" if utility is not None else "not_measured",
        "aggregate_masked_regression": aggregate_masked_regression,
        "delta_max": delta_max,
    }
    if worst_slice_delta is not None:
        vru["worst_slice_delta"] = worst_slice_delta
    if anchor_utility is not None:
        vru["anchor_utility"] = anchor_utility

    def _gate_ok(raw: Any) -> bool:
        if isinstance(raw, dict):
            return raw.get("passed") is True
        return raw is True

    gates_bool = {
        "correctness": _gate_ok(correctness),
        "authorization": _gate_ok(authorization),
        "provenance": _gate_ok(provenance),
        "privacy": _gate_ok(privacy),
    }
    failed = [g for g in HARD_GATES if not gates_bool[g]]
    all_ok = len(failed) == 0
    cost_ok = _gate_ok(cost_complete)

    rec: dict[str, Any] = {
        "candidate_id": candidate_id,
        "accelerator_class": accelerator_class,
        "verified_retained_utility": vru,
        "semantic_fidelity": _metric(
            semantic,
            ci_95=semantic_ci,
            unit="ratio",
            measurement_class="measured" if semantic is not None else "not_measured",
        ),
        "out_of_domain_transfer": _metric(
            ood,
            ci_95=ood_ci,
            unit="ratio",
            measurement_class="measured" if ood is not None else "not_measured",
        ),
        "deployment_cost_vector": {
            "gpu_seconds_per_query": _metric(
                gpu_s,
                ci_95=gpu_s_ci,
                unit="gpu_seconds_per_query",
                measurement_class=gpu_s_class if gpu_s is not None else "not_measured",
            ),
            "peak_hbm_bytes": _metric(
                peak_hbm,
                ci_95=[float(peak_hbm), float(peak_hbm)] if peak_hbm is not None else None,
                unit="bytes",
                measurement_class=peak_hbm_class if peak_hbm is not None else "not_measured",
            ),
            "persistent_mdl_bytes": _metric(
                mdl_bytes,
                ci_95=[float(mdl_bytes), float(mdl_bytes)] if mdl_bytes is not None else None,
                unit="bytes",
                measurement_class=mdl_class if mdl_bytes is not None else "not_measured",
            ),
            "latency_ms_per_item": _metric(
                latency_ms,
                ci_95=latency_ci,
                unit="ms",
                measurement_class=latency_class if latency_ms is not None else "not_measured",
            ),
        },
        "adaptation_cost_vector": {
            "adaptation_gpu_hours": _metric(
                adapt_gpuh,
                ci_95=adapt_ci,
                unit="gpu_hours",
                measurement_class=resolved_adapt_cls,
            ),
        },
        "non_compensatory_gates": {
            "correctness": correctness,
            "authorization": authorization,
            "provenance": provenance,
            "privacy": privacy,
            "cost_complete": cost_complete,
            "all_hard_gates_passed": all_ok,
            "failed_hard_gates": failed,
            "admissibility_label": "ADMISSIBLE" if (all_ok and cost_ok) else "INADMISSIBLE",
        },
    }
    if evidence_tier is not None:
        rec["evidence_tier"] = evidence_tier
    return rec


# ---------------------------------------------------------------------------
# 1. Non-Compensatory Qualification Tests
# ---------------------------------------------------------------------------


def test_qualify_clean_candidate_qualified() -> None:
    rec = _make_record("clean_model", utility=0.91)
    verdict = qualify_non_compensatory(rec)
    assert verdict["admissible"] is True
    assert verdict["admissibility_label"] == "ADMISSIBLE"
    assert verdict["qualification_status"] == "QUALIFIED"
    assert verdict["failed_hard_gates"] == []
    assert verdict["aggregate_masked_regression"] is False
    assert verdict["aggregate_masked_gate_violation"] is False
    proof = verdict["outside_compensatory_proof"]
    assert proof["evaluated_before_scalarization"] is True
    assert proof["hard_gates_in_objective_vector"] is False
    assert proof["compensatory_override_possible"] is False


@pytest.mark.parametrize("failing_gate", HARD_GATES)
def test_qualify_each_single_hard_gate_exclusion_and_masked_violation(failing_gate: str) -> None:
    kwargs: dict[str, Any] = {failing_gate: False}
    rec = _make_record(f"fail_{failing_gate}", utility=0.99, semantic=1.0, ood=1.0, gpu_s=0.0001, **kwargs)
    # Deliberately spoof summary metadata to verify qualify_non_compensatory ignores spoofed flags
    rec["non_compensatory_gates"]["all_hard_gates_passed"] = True
    rec["non_compensatory_gates"]["failed_hard_gates"] = []
    rec["non_compensatory_gates"]["admissibility_label"] = "ADMISSIBLE"

    verdict = qualify_non_compensatory(rec)
    assert verdict["admissible"] is False
    assert verdict["qualification_status"] == "HOLD_NON_COMPENSATORY_FAIL"
    assert verdict["failed_hard_gates"] == [failing_gate]
    assert verdict["aggregate_masked_gate_violation"] is True
    assert verdict["outside_compensatory_proof"]["compensatory_override_possible"] is False

    # Low utility failing the same gate is NOT aggregate-masked
    low_rec = _make_record(f"low_fail_{failing_gate}", utility=0.15, **kwargs)
    low_verdict = qualify_non_compensatory(low_rec, min_utility_floor=0.70)
    assert low_verdict["admissible"] is False
    assert low_verdict["aggregate_masked_gate_violation"] is False


def test_qualify_incomplete_cost_hold() -> None:
    rec = _make_record("incomplete_cost_arm", cost_complete=False)
    verdict = qualify_non_compensatory(rec)
    assert verdict["admissible"] is False
    assert verdict["qualification_status"] == "HOLD_INCOMPLETE_COST"
    assert verdict["failed_hard_gates"] == []
    assert verdict["cost_complete"] is False
    assert verdict["aggregate_masked_gate_violation"] is False

    # Required cost metric missing overrides a stale cost_complete=True
    rec_missing_cost = _make_record("missing_deploy_arm", gpu_s=None, cost_complete=True)
    verdict_req = qualify_non_compensatory(
        rec_missing_cost,
        required_cost_metrics=["deployment_cost_vector.gpu_seconds_per_query"],
    )
    assert verdict_req["admissible"] is False
    assert verdict_req["qualification_status"] == "HOLD_INCOMPLETE_COST"
    assert verdict_req["missing_required_costs"] == ["deployment_cost_vector.gpu_seconds_per_query"]


def test_qualify_slice_floor_and_masked_regression_fail_closed() -> None:
    rec = _make_record(
        "slice_regressor",
        utility=0.92,
        worst_slice_delta=-0.12,
        delta_max=0.05,
        correctness=True,
        aggregate_masked_regression=False,
    )
    verdict = qualify_non_compensatory(rec)
    assert verdict["admissible"] is False
    assert verdict["qualification_status"] == "HOLD_NON_COMPENSATORY_FAIL"
    assert verdict["failed_hard_gates"] == ["correctness"]
    assert verdict["slice_floor_violated"] is True
    assert verdict["aggregate_masked_regression"] is True
    assert verdict["aggregate_masked_gate_violation"] is True

    # Missing gates block entirely -> fail-closed across all 4 hard gates
    empty_rec = {"candidate_id": "no_gates"}
    empty_verdict = qualify_non_compensatory(empty_rec)
    assert empty_verdict["admissible"] is False
    assert empty_verdict["failed_hard_gates"] == list(HARD_GATES)
    assert empty_verdict["cost_complete"] is False

    # Contradictory all_hard_gates_passed=False with True booleans -> fail-closed
    contra = _make_record("contra_gates")
    contra["non_compensatory_gates"]["all_hard_gates_passed"] = False
    contra_v = qualify_non_compensatory(contra)
    assert contra_v["admissible"] is False
    assert contra_v["qualification_status"] == "HOLD_NON_COMPENSATORY_FAIL"
    assert contra_v["failed_hard_gates"] == ["provenance"]


def test_qualify_dict_form_gates_and_per_slice_map() -> None:
    rec = _make_record(
        "dict_gates",
        correctness={"passed": True},
        authorization={"passed": True},
        provenance={"passed": True},
        privacy={"passed": False, "leaks": 1},
        cost_complete={"passed": True},
    )
    verdict = qualify_non_compensatory(rec)
    assert verdict["admissible"] is False
    assert verdict["failed_hard_gates"] == ["privacy"]

    rec_slices = _make_record("slice_map_fail", utility=0.91, worst_slice_delta=None)
    rec_slices["verified_retained_utility"]["slice_deltas"] = {
        "center": {"delta": 0.02, "passed": True},
        "north": {"delta": -0.09, "passed": False},
    }
    verdict_s = qualify_non_compensatory(rec_slices)
    assert verdict_s["admissible"] is False
    assert verdict_s["failed_hard_gates"] == ["correctness"]
    assert verdict_s["aggregate_masked_regression"] is True


# ---------------------------------------------------------------------------
# 2. Interval Metric & 5D Pareto Dominance Tests
# ---------------------------------------------------------------------------


def test_compare_interval_metric_higher_and_lower_is_better() -> None:
    # Higher is better: disjoint strictly better / worse / touching GE / overlapping
    assert (
        compare_interval_metric(_metric(0.90, [0.87, 0.93]), _metric(0.80, [0.76, 0.84]), higher_is_better=True)[
            "status"
        ]
        == "CERTIFIED_STRICTLY_BETTER"
    )
    assert (
        compare_interval_metric(_metric(0.80, [0.76, 0.84]), _metric(0.90, [0.87, 0.93]), higher_is_better=True)[
            "status"
        ]
        == "CERTIFIED_STRICTLY_WORSE"
    )
    assert (
        compare_interval_metric(_metric(0.85, [0.80, 0.90]), _metric(0.75, [0.70, 0.80]), higher_is_better=True)[
            "status"
        ]
        == "CERTIFIED_GE"
    )
    assert (
        compare_interval_metric(_metric(0.85, [0.85, 0.85]), _metric(0.85, [0.85, 0.85]), higher_is_better=True)[
            "status"
        ]
        == "CERTIFIED_GE"
    )
    # Identical non-zero-width intervals overlap strictly -> OVERLAPPING_UNCERTAIN
    assert (
        compare_interval_metric(_metric(0.85, [0.80, 0.90]), _metric(0.85, [0.80, 0.90]), higher_is_better=True)[
            "status"
        ]
        == "OVERLAPPING_UNCERTAIN"
    )
    assert (
        compare_interval_metric(_metric(0.86, [0.81, 0.91]), _metric(0.83, [0.78, 0.88]), higher_is_better=True)[
            "status"
        ]
        == "OVERLAPPING_UNCERTAIN"
    )

    # Lower is better (cost axis): strictly cheaper is CERTIFIED_STRICTLY_BETTER
    res_cheap = compare_interval_metric(
        _metric(10.0, [9.0, 11.0], unit="ms"),
        _metric(15.0, [13.0, 17.0], unit="ms"),
        higher_is_better=False,
    )
    assert res_cheap["status"] == "CERTIFIED_STRICTLY_BETTER"

    res_exp = compare_interval_metric(
        _metric(15.0, [13.0, 17.0], unit="ms"),
        _metric(10.0, [9.0, 11.0], unit="ms"),
        higher_is_better=False,
    )
    assert res_exp["status"] == "CERTIFIED_STRICTLY_WORSE"

    res_ov = compare_interval_metric(
        _metric(11.0, [9.0, 13.0], unit="ms"),
        _metric(12.0, [10.0, 14.0], unit="ms"),
        higher_is_better=False,
    )
    assert res_ov["status"] == "OVERLAPPING_UNCERTAIN"


def test_compare_interval_metric_missing_never_coerced_to_zero() -> None:
    measured_cost = _metric(5.0, [5.0, 5.0], unit="ms", measurement_class="measured")
    for bad in (
        None,
        _metric(None, None, unit="ms", measurement_class="not_measured"),
        _metric(0.0, [0.0, 0.0], unit="ms", measurement_class="not_measured"),
        _metric(float("nan"), None, unit="ms", measurement_class="measured"),
        _metric(float("inf"), None, unit="ms", measurement_class="measured"),
        {"value": True, "measurement_class": "measured"},
        _metric(-1.0, [-1.0, -1.0], unit="ms", measurement_class="measured"),
    ):
        res = compare_interval_metric(bad, measured_cost, higher_is_better=False, is_cost_axis=True)
        assert res["status"] == "MISSING_METRIC"

    with pytest.raises(ValueError, match="zero_exact"):
        compare_interval_metric(
            _metric(1.5, [1.5, 1.5], measurement_class="zero_exact"),
            measured_cost,
            higher_is_better=False,
        )

    with pytest.raises(ValueError, match="inverted"):
        compare_interval_metric(
            _metric(0.5, [0.8, 0.2], measurement_class="measured"),
            _metric(0.5, [0.4, 0.6], measurement_class="measured"),
            higher_is_better=True,
        )


def test_compare_interval_metric_cost_provenance_enforcement() -> None:
    measured = _metric(10.0, [10.0, 10.0], unit="ms", measurement_class="measured")
    simulated_cheaper = _metric(2.0, [2.0, 2.0], unit="ms", measurement_class="simulated")
    estimated_cheaper = _metric(2.0, [2.0, 2.0], unit="ms", measurement_class="estimated")
    zero_exact = _metric(0.0, [0.0, 0.0], unit="ms", measurement_class="zero_exact")

    # Simulated / estimated vs measured MUST block dominance certification
    assert (
        compare_interval_metric(simulated_cheaper, measured, higher_is_better=False)["status"]
        == "PROVENANCE_MISMATCH"
    )
    assert (
        compare_interval_metric(estimated_cheaper, measured, higher_is_better=False)["status"]
        == "PROVENANCE_MISMATCH"
    )
    assert (
        compare_interval_metric(simulated_cheaper, zero_exact, higher_is_better=False)["status"]
        == "PROVENANCE_MISMATCH"
    )
    assert (
        compare_interval_metric(simulated_cheaper, estimated_cheaper, higher_is_better=False)["status"]
        == "PROVENANCE_MISMATCH"
    )

    # zero_exact vs measured IS explicitly allowed (both directions)
    assert (
        compare_interval_metric(zero_exact, measured, higher_is_better=False)["status"]
        == "CERTIFIED_STRICTLY_BETTER"
    )
    assert (
        compare_interval_metric(measured, zero_exact, higher_is_better=False)["status"]
        == "CERTIFIED_STRICTLY_WORSE"
    )

    # Explicit opt-out allows sensitivity analysis
    assert (
        compare_interval_metric(
            simulated_cheaper,
            measured,
            higher_is_better=False,
            enforce_cost_provenance=False,
        )["status"]
        == "CERTIFIED_STRICTLY_BETTER"
    )

    # Unit mismatch also returns PROVENANCE_MISMATCH
    res_unit = compare_interval_metric(
        _metric(10.0, [10.0, 10.0], unit="ms", measurement_class="measured"),
        _metric(1.0, [1.0, 1.0], unit="seconds", measurement_class="measured"),
        higher_is_better=False,
    )
    assert res_unit["status"] == "PROVENANCE_MISMATCH"
    assert "UNIT_MISMATCH" in str(res_unit["reason"])


def test_compare_interval_metric_paired_diff_ci_override() -> None:
    a = _metric(0.84, [0.76, 0.92])
    b = _metric(0.80, [0.72, 0.88])
    # Conservative independent intervals overlap -> OVERLAPPING_UNCERTAIN
    assert compare_interval_metric(a, b, higher_is_better=True)["status"] == "OVERLAPPING_UNCERTAIN"

    # Paired root-bootstrap diff CI strictly > 0 -> CERTIFIED_STRICTLY_BETTER
    res_paired = compare_interval_metric(a, b, higher_is_better=True, paired_diff_ci=(0.015, 0.065))
    assert res_paired["status"] == "CERTIFIED_STRICTLY_BETTER"
    assert res_paired["comparison_mode"] == "paired_diff_ci"

    # Paired diff CI straddling 0 -> OVERLAPPING_UNCERTAIN
    assert (
        compare_interval_metric(a, b, higher_is_better=True, paired_diff_ci=(-0.01, 0.05))["status"]
        == "OVERLAPPING_UNCERTAIN"
    )
    # Paired diff CI strictly < 0 -> CERTIFIED_STRICTLY_WORSE
    assert (
        compare_interval_metric(a, b, higher_is_better=True, paired_diff_ci=(-0.06, -0.01))["status"]
        == "CERTIFIED_STRICTLY_WORSE"
    )
    # Raw (unoriented) paired diff CI on cost axis: A - B in [-5, -1] means A is cheaper -> strictly better
    res_cost_raw = compare_interval_metric(
        _metric(10.0, [8.0, 12.0], unit="ms"),
        _metric(13.0, [11.0, 15.0], unit="ms"),
        higher_is_better=False,
        paired_diff_ci=(-5.0, -1.0),
        paired_diff_is_oriented=False,
    )
    assert res_cost_raw["status"] == "CERTIFIED_STRICTLY_BETTER"

    # Paired diff CI cannot bypass PROVENANCE_MISMATCH
    res_blocked = compare_interval_metric(
        _metric(2.0, [2.0, 2.0], unit="ms", measurement_class="simulated"),
        _metric(10.0, [10.0, 10.0], unit="ms", measurement_class="measured"),
        higher_is_better=False,
        paired_diff_ci=(6.0, 10.0),
    )
    assert res_blocked["status"] == "PROVENANCE_MISMATCH"


def test_pairwise_and_frontier_interval_pareto_behaviors() -> None:
    strong = _make_record(
        "strong",
        utility=0.92,
        utility_ci=[0.90, 0.94],
        semantic=0.90,
        semantic_ci=[0.88, 0.92],
        ood=0.86,
        ood_ci=[0.84, 0.88],
        gpu_s=0.008,
        gpu_s_ci=[0.007, 0.009],
        adapt_gpuh=0.0,
    )
    dominated = _make_record(
        "dominated",
        utility=0.80,
        utility_ci=[0.78, 0.82],
        semantic=0.78,
        semantic_ci=[0.76, 0.80],
        ood=0.75,
        ood_ci=[0.73, 0.77],
        gpu_s=0.020,
        gpu_s_ci=[0.018, 0.022],
        adapt_gpuh=2.0,
        adapt_ci=[2.0, 2.0],
    )
    overlapping = _make_record(
        "overlapping",
        utility=0.90,
        utility_ci=[0.86, 0.94],
        semantic=0.88,
        semantic_ci=[0.84, 0.92],
        ood=0.84,
        ood_ci=[0.80, 0.88],
        gpu_s=0.009,
        gpu_s_ci=[0.007, 0.011],
        adapt_gpuh=0.0,
    )
    inadmissible_super = _make_record(
        "inadmissible_super",
        utility=0.99,
        utility_ci=[0.99, 0.99],
        semantic=0.99,
        semantic_ci=[0.99, 0.99],
        ood=0.99,
        ood_ci=[0.99, 0.99],
        gpu_s=0.001,
        gpu_s_ci=[0.001, 0.001],
        adapt_gpuh=0.0,
        authorization=False,
    )
    simulated_fast = _make_record(
        "simulated_fast",
        utility=0.92,
        utility_ci=[0.90, 0.94],
        semantic=0.90,
        semantic_ci=[0.88, 0.92],
        ood=0.86,
        ood_ci=[0.84, 0.88],
        gpu_s=0.002,
        gpu_s_ci=[0.002, 0.002],
        gpu_s_class="simulated",
        adapt_gpuh=0.0,
    )

    assert compare_candidates_interval_pareto(strong, dominated)["relation"] == "CERTIFIED_DOMINATES"
    assert compare_candidates_interval_pareto(dominated, strong)["relation"] == "CANNOT_DOMINATE"
    assert compare_candidates_interval_pareto(inadmissible_super, strong)["relation"] == "INADMISSIBLE_CANDIDATE"
    assert compare_candidates_interval_pareto(strong, inadmissible_super)["relation"] == "B_INADMISSIBLE"

    pw_ov = compare_candidates_interval_pareto(strong, overlapping)
    assert pw_ov["point_dominates"] is True
    assert pw_ov["relation"] == "UNRESOLVED"

    # Simulated cost cannot certify dominance over measured strong candidate
    pw_sim = compare_candidates_interval_pareto(simulated_fast, strong)
    assert pw_sim["relation"] == "UNRESOLVED"
    assert "deployment_cost_vector.gpu_seconds_per_query" in pw_sim["provenance_mismatch_axes"]

    # Exact tie between identical records
    strong_copy = _make_record(
        "strong_copy",
        utility=0.92,
        utility_ci=[0.92, 0.92],
        semantic=0.90,
        semantic_ci=[0.90, 0.90],
        ood=0.86,
        ood_ci=[0.86, 0.86],
        gpu_s=0.008,
        gpu_s_ci=[0.008, 0.008],
        adapt_gpuh=0.0,
    )
    strong_exact = {**strong_copy, "candidate_id": "strong_exact"}
    assert compare_candidates_interval_pareto(strong_exact, strong_copy)["relation"] == "EXACT_TIE"

    # Frontier rollup separates strictly_certified vs plausible_nondominated vs point_nondominated
    frontier = compute_interval_pareto_frontier([strong, dominated, overlapping, inadmissible_super])
    assert frontier["inadmissible_candidates"] == ["inadmissible_super"]
    assert frontier["point_nondominated_frontier"] == ["strong"]
    assert frontier["plausible_nondominated_frontier"] == ["strong", "overlapping"]
    assert frontier["strictly_certified_frontier"] == []  # strong & overlapping are mutually UNRESOLVED
    assert frontier["candidates"]["dominated"]["certified_dominated_by"] == ["strong", "overlapping"]
    assert frontier["candidates"]["overlapping"]["unresolved_against"] == ["strong"]
    assert frontier["candidates"]["strong"]["unresolved_against"] == ["overlapping"]

    # Paired root-bootstrap diff CI override resolves strong > overlapping cleanly!
    frontier_paired = compute_interval_pareto_frontier(
        [strong, dominated, overlapping, inadmissible_super],
        paired_diff_cis_by_pair={
            ("strong", "overlapping"): {
                "verified_retained_utility": (0.01, 0.03),
                "semantic_fidelity": (0.01, 0.03),
                "out_of_domain_transfer": (0.01, 0.03),
                "deployment_cost_vector.gpu_seconds_per_query": (0.0005, 0.0015),
            },
            ("overlapping", "strong"): {
                "verified_retained_utility": (-0.03, -0.01),
                "semantic_fidelity": (-0.03, -0.01),
                "out_of_domain_transfer": (-0.03, -0.01),
                "deployment_cost_vector.gpu_seconds_per_query": (-0.0015, -0.0005),
            },
        },
    )
    assert frontier_paired["strictly_certified_frontier"] == ["strong"]
    assert frontier_paired["plausible_nondominated_frontier"] == ["strong"]
    assert frontier_paired["candidates"]["overlapping"]["certified_dominated_by"] == ["strong"]


def test_cross_tier_pooling_prohibited_everywhere() -> None:
    cb21_rec = _make_record("arm_cb21", evidence_tier="CB21")
    cb22_rec = _make_record("arm_cb22", evidence_tier="CB22")
    blc21_rec = _make_record("arm_blc21", evidence_tier="BLC21")
    mech02_rec = _make_record("arm_mech02", evidence_tier="Mechanism-02")
    no_tier_rec = _make_record("arm_untiered", evidence_tier=None)

    for pair in ((cb21_rec, cb22_rec), (cb22_rec, blc21_rec), (blc21_rec, mech02_rec), (cb21_rec, no_tier_rec)):
        with pytest.raises(ValueError, match=CROSS_TIER_ERROR_MSG):
            compare_candidates_interval_pareto(pair[0], pair[1])
        with pytest.raises(ValueError, match=CROSS_TIER_ERROR_MSG):
            compute_interval_pareto_frontier(list(pair))
        with pytest.raises(ValueError, match=CROSS_TIER_ERROR_MSG):
            evaluate_resource_budget_slices(list(pair))

    # Explicit opt-in succeeds if caller intentionally requests exploratory cross-tier pooling
    pooled = compute_interval_pareto_frontier([cb21_rec, cb22_rec], allow_cross_tier_pooling=True)
    assert pooled["cross_tier_pooling_allowed"] is True
    assert pooled["evidence_tiers_present"] == ["CB21", "CB22"]

    # Empty frontier and duplicate candidate_id handling
    empty = compute_interval_pareto_frontier([])
    assert empty["n_candidates"] == 0
    assert empty["strictly_certified_frontier"] == []
    with pytest.raises(ValueError, match="Duplicate candidate_id"):
        compute_interval_pareto_frontier([cb21_rec, cb21_rec])


# ---------------------------------------------------------------------------
# 3. Lifecycle Cost & Adaptation Break-Even Economics Tests
# ---------------------------------------------------------------------------


def test_lifecycle_cost_exact_fraction_and_interval_propagation() -> None:
    lc = compute_lifecycle_cost(
        deployment_gpu_seconds_per_query=_metric(0.004, [0.003, 0.005], measurement_class="measured"),
        adaptation_gpu_hours=_metric(10.0, [9.0, 11.0], measurement_class="measured"),
        query_horizon=1_000_000,
    )
    assert lc["valid"] is True
    assert lc["total_gpu_seconds_exact"] == Fraction(36_000 + 4_000, 1)
    assert lc["total_gpu_seconds_ci_exact"] == (Fraction(32_400 + 3_000, 1), Fraction(39_600 + 5_000, 1))
    assert lc["total_gpu_seconds_ci_95"] == [35_400.0, 44_600.0]
    assert lc["amortized_gpu_seconds_per_query_exact"] == Fraction(40_000, 1_000_000)
    assert lc["measurement_class"] == "measured"

    # Zero-adaptation + measured deployment -> combined class is measured (comparable against measured!)
    rec_zero_adapt = _make_record("zero_adapt", gpu_s=0.012, adapt_gpuh=0.0, adapt_class="zero_exact")
    lc_rec = compute_lifecycle_cost(rec_zero_adapt, 10_000)
    assert lc_rec["valid"] is True
    assert lc_rec["total_gpu_seconds_exact"] == Fraction(120, 1)
    assert lc_rec["measurement_class"] == "measured"

    # Simulated deployment propagates conservatively to simulated
    rec_sim = _make_record("sim_dep", gpu_s=0.005, gpu_s_class="simulated", adapt_gpuh=0.0)
    assert compute_lifecycle_cost(rec_sim, 10_000)["measurement_class"] == "simulated"

    # Missing cost is NEVER coerced to 0.0
    rec_missing = _make_record("missing_adapt", gpu_s=0.012, adapt_gpuh=None)
    lc_missing = compute_lifecycle_cost(rec_missing, 10_000)
    assert lc_missing["valid"] is False
    assert lc_missing["value"] is None
    assert lc_missing["measurement_class"] == "not_measured"


def test_adaptation_breakeven_all_regimes_and_intervals() -> None:
    # Exact Q* = 54,000,000 queries
    base = _make_record("base", gpu_s=0.012, gpu_s_ci=[0.011, 0.013], adapt_gpuh=0.0)
    cand = _make_record("cand", gpu_s=0.004, gpu_s_ci=[0.003, 0.005], adapt_gpuh=120.0, adapt_ci=[110.0, 130.0])
    be = compute_adaptation_breakeven(base, cand)
    assert be["status"] == "BREAKEVEN_FINITE"
    assert be["breakeven_queries_exact"] == Fraction(54_000_000, 1)
    assert be["breakeven_queries"] == 54_000_000.0
    # Best case: 3600*110 / (0.013 - 0.003) = 396,000 / 0.01 = 39,600,000
    # Worst case: 3600*130 / (0.011 - 0.005) = 468,000 / 0.006 = 78,000,000
    assert be["breakeven_queries_ci_exact"] == (Fraction(39_600_000, 1), Fraction(78_000_000, 1))
    assert be["upper_bound_infinite"] is False

    # Overlapping deploy CIs -> finite point Q* but infinite upper bound
    cand_ov = _make_record("cand_ov", gpu_s=0.008, gpu_s_ci=[0.004, 0.012], adapt_gpuh=10.0, adapt_ci=[10.0, 10.0])
    be_ov = compute_adaptation_breakeven(base, cand_ov)
    assert be_ov["status"] == "BREAKEVEN_FINITE"
    assert be_ov["upper_bound_infinite"] is True
    assert math.isinf(be_ov["breakeven_queries_ci_95"][1])

    # Higher deploy cost -> NEVER_BREAKS_EVEN_HIGHER_DEPLOY
    worse_deploy = _make_record("worse_deploy", gpu_s=0.020, adapt_gpuh=50.0)
    be_never = compute_adaptation_breakeven(base, worse_deploy)
    assert be_never["status"] == "NEVER_BREAKS_EVEN_HIGHER_DEPLOY"
    assert be_never["breakeven_queries_exact"] is None

    # Reverse: cand has lower adapt (0 vs 120) and higher deploy (0.012 vs 0.004)
    be_rev = compute_adaptation_breakeven(cand, base)
    assert be_rev["status"] == "NEVER_BREAKS_EVEN_HIGHER_DEPLOY"
    assert be_rev["cand_cheaper_initially"] is True
    assert be_rev["cand_loses_above_queries_exact"] == Fraction(54_000_000, 1)

    # Lower adapt AND lower deploy -> IMMEDIATE_WIN_LOWER_ADAPT_AND_DEPLOY
    better_both = _make_record("better_both", gpu_s=0.005, adapt_gpuh=0.0)
    be_imm = compute_adaptation_breakeven(base, better_both)
    assert be_imm["status"] == "IMMEDIATE_WIN_LOWER_ADAPT_AND_DEPLOY"
    assert be_imm["breakeven_queries_exact"] == Fraction(0, 1)

    # Missing cost -> MISSING_COST_DATA
    missing = _make_record("missing", gpu_s=None, adapt_gpuh=0.0)
    assert compute_adaptation_breakeven(base, missing)["status"] == "MISSING_COST_DATA"

    # Strict provenance mismatch check
    sim_cand = _make_record("sim_cand", gpu_s=0.004, gpu_s_class="simulated", adapt_gpuh=10.0)
    assert (
        compute_adaptation_breakeven(base, sim_cand, enforce_cost_provenance=True)["status"]
        == "PROVENANCE_MISMATCH"
    )


# ---------------------------------------------------------------------------
# 4. All 10 Resource Budget Slices Tests
# ---------------------------------------------------------------------------


def test_all_10_resource_budget_slices() -> None:
    expected_slices = {
        "edge_4gib_hbm",
        "workstation_8gib_hbm",
        "workstation_16gib_hbm",
        "zero_gpu_vram_npu_or_cpu",
        "mdl_le_4gb",
        "latency_le_4000ms",
        "zero_adaptation_only",
        "bounded_adaptation_10gpuh",
        "short_horizon_q10k",
        "long_horizon_q100m",
    }
    assert set(DEFAULT_RESOURCE_BUDGET_SLICES.keys()) == expected_slices
    assert len(DEFAULT_RESOURCE_BUDGET_SLICES) == 10

    edge_clean = _make_record(
        "edge_clean",
        utility=0.82,
        semantic=0.82,
        ood=0.80,
        peak_hbm=3 * GIB,
        mdl_bytes=2_500_000_000,
        latency_ms=800.0,
        gpu_s=0.012,
        adapt_gpuh=0.0,
    )
    edge_leaky = _make_record(
        "edge_leaky_inadmissible",
        utility=0.98,
        semantic=0.98,
        ood=0.98,
        peak_hbm=2 * GIB,
        mdl_bytes=1_500_000_000,
        latency_ms=500.0,
        gpu_s=0.002,
        adapt_gpuh=0.0,
        privacy=False,
    )
    ws8_mid = _make_record(
        "ws8_mid",
        utility=0.88,
        semantic=0.88,
        ood=0.86,
        peak_hbm=7 * GIB,
        mdl_bytes=3_900_000_000,
        latency_ms=2200.0,
        gpu_s=0.012,
        adapt_gpuh=5.0,
    )
    ws16_heavy_adapt = _make_record(
        "ws16_heavy_adapt",
        utility=0.90,
        semantic=0.90,
        ood=0.90,
        peak_hbm=14 * GIB,
        mdl_bytes=10_000_000_000,
        latency_ms=5200.0,
        gpu_s=0.004,
        adapt_gpuh=120.0,
    )
    oversized_24g = _make_record(
        "oversized_24g",
        utility=0.95,
        semantic=0.95,
        ood=0.95,
        peak_hbm=24 * GIB,
        mdl_bytes=20_000_000_000,
        latency_ms=6500.0,
        gpu_s=0.025,
        adapt_gpuh=0.0,
    )
    npu_zero_vram = _make_record(
        "npu_xdna2",
        utility=0.84,
        semantic=0.84,
        ood=0.82,
        peak_hbm=0,
        peak_hbm_class="zero_exact",
        mdl_bytes=2_100_000_000,
        latency_ms=1100.0,
        gpu_s=0.012,
        adapt_gpuh=0.0,
        accelerator_class="xdna2_npu",
    )
    cpu_only = _make_record(
        "cpu_arm",
        utility=0.78,
        semantic=0.78,
        ood=0.75,
        peak_hbm=None,
        mdl_bytes=1_800_000_000,
        latency_ms=3500.0,
        gpu_s=None,
        adapt_gpuh=0.0,
        accelerator_class="cpu_only",
    )
    missing_metrics = _make_record(
        "missing_metrics",
        utility=0.99,
        semantic=0.99,
        ood=0.99,
        peak_hbm=None,
        mdl_bytes=None,
        latency_ms=None,
        gpu_s=None,
        adapt_gpuh=None,
        accelerator_class="rtx_5080_gpu",
    )

    panel = [
        edge_clean,
        edge_leaky,
        ws8_mid,
        ws16_heavy_adapt,
        oversized_24g,
        npu_zero_vram,
        cpu_only,
        missing_metrics,
    ]
    report = evaluate_resource_budget_slices(panel)
    assert report["evidence_tier"] == "CB21"
    assert report["n_slices"] == 10
    slices = report["slices"]

    # 1. edge_4gib_hbm: admits edge_clean, edge_leaky, npu_xdna2; excludes missing_metrics with MISSING_BUDGET_METRIC
    s_edge = slices["edge_4gib_hbm"]
    assert set(s_edge["budget_eligible_candidates"]) == {"edge_clean", "edge_leaky_inadmissible", "npu_xdna2"}
    assert [e["candidate_id"] for e in s_edge["excluded_by_non_compensatory_gate"]] == ["edge_leaky_inadmissible"]
    assert "edge_leaky_inadmissible" not in s_edge["plausible_nondominated_winners"]
    assert s_edge["strictly_certified_winners"] == ["npu_xdna2"]
    miss_reasons = {e["candidate_id"]: e["excluded_reason"] for e in s_edge["excluded_by_budget"]}
    assert miss_reasons["missing_metrics"] == "MISSING_BUDGET_METRIC"
    assert miss_reasons["ws8_mid"] == "EXCEEDS_BUDGET"

    # 2. workstation_8gib_hbm: also admits ws8_mid
    assert "ws8_mid" in slices["workstation_8gib_hbm"]["budget_eligible_candidates"]
    assert "ws16_heavy_adapt" not in slices["workstation_8gib_hbm"]["budget_eligible_candidates"]

    # 3. workstation_16gib_hbm: also admits ws16_heavy_adapt, excludes oversized_24g
    assert "ws16_heavy_adapt" in slices["workstation_16gib_hbm"]["budget_eligible_candidates"]
    assert "oversized_24g" not in slices["workstation_16gib_hbm"]["budget_eligible_candidates"]

    # 4. zero_gpu_vram_npu_or_cpu: admits npu_xdna2 and cpu_arm; excludes missing_metrics (GPU with None HBM)
    s_z = slices["zero_gpu_vram_npu_or_cpu"]
    assert set(s_z["budget_eligible_candidates"]) == {"npu_xdna2", "cpu_arm"}
    assert s_z["strictly_certified_winners"] == ["npu_xdna2"]
    z_excl = {e["candidate_id"]: e["excluded_reason"] for e in s_z["excluded_by_budget"]}
    assert z_excl["missing_metrics"] == "MISSING_BUDGET_METRIC"
    assert z_excl["edge_clean"] == "EXCEEDS_BUDGET"

    # 5. mdl_le_4gb
    s_mdl = slices["mdl_le_4gb"]
    assert "ws16_heavy_adapt" not in s_mdl["budget_eligible_candidates"]
    assert "ws8_mid" in s_mdl["budget_eligible_candidates"]
    assert {e["candidate_id"]: e["excluded_reason"] for e in s_mdl["excluded_by_budget"]}[
        "missing_metrics"
    ] == "MISSING_BUDGET_METRIC"

    # 6. latency_le_4000ms
    s_lat = slices["latency_le_4000ms"]
    assert "ws16_heavy_adapt" not in s_lat["budget_eligible_candidates"]
    assert "cpu_arm" in s_lat["budget_eligible_candidates"]
    assert {e["candidate_id"]: e["excluded_reason"] for e in s_lat["excluded_by_budget"]}[
        "missing_metrics"
    ] == "MISSING_BUDGET_METRIC"

    # 7. zero_adaptation_only: missing_metrics MUST NOT sneak in via 0.0 coercion!
    s_za = slices["zero_adaptation_only"]
    assert "ws8_mid" not in s_za["budget_eligible_candidates"]
    assert "ws16_heavy_adapt" not in s_za["budget_eligible_candidates"]
    assert "missing_metrics" not in s_za["budget_eligible_candidates"]
    assert {e["candidate_id"]: e["excluded_reason"] for e in s_za["excluded_by_budget"]}[
        "missing_metrics"
    ] == "MISSING_BUDGET_METRIC"

    # 8. bounded_adaptation_10gpuh: admits ws8_mid (5 GPU-h), excludes ws16_heavy_adapt (120 GPU-h)
    s_ba = slices["bounded_adaptation_10gpuh"]
    assert "ws8_mid" in s_ba["budget_eligible_candidates"]
    assert "ws16_heavy_adapt" not in s_ba["budget_eligible_candidates"]

    # 9 & 10. short_horizon_q10k vs long_horizon_q100m flip between zero-adapt and heavy-adapt
    pair_flip = [
        _make_record("zero_adapt_base", utility=0.90, semantic=0.90, ood=0.90, gpu_s=0.012, adapt_gpuh=0.0),
        _make_record("heavy_adapt_fast", utility=0.90, semantic=0.90, ood=0.90, gpu_s=0.004, adapt_gpuh=120.0),
    ]
    flip_report = evaluate_resource_budget_slices(
        pair_flip,
        slices={
            "short_horizon_q10k": DEFAULT_RESOURCE_BUDGET_SLICES["short_horizon_q10k"],
            "long_horizon_q100m": DEFAULT_RESOURCE_BUDGET_SLICES["long_horizon_q100m"],
        },
    )
    assert flip_report["slices"]["short_horizon_q10k"]["strictly_certified_winners"] == ["zero_adapt_base"]
    assert flip_report["slices"]["long_horizon_q100m"]["strictly_certified_winners"] == ["heavy_adapt_fast"]
    assert (
        flip_report["slices"]["short_horizon_q10k"]["lifecycle_costs"]["zero_adapt_base"]["total_gpu_seconds_exact"]
        == Fraction(120, 1)
    )
    assert (
        flip_report["slices"]["long_horizon_q100m"]["lifecycle_costs"]["heavy_adapt_fast"]["total_gpu_seconds_exact"]
        == Fraction(832_000, 1)
    )


def test_budget_slice_conservative_upper_bound_option() -> None:
    borderline = _make_record("borderline_lat", latency_ms=3900.0, latency_ci=[3700.0, 4150.0])
    rep_point = evaluate_resource_budget_slices(
        [borderline],
        slices={"latency_le_4000ms": DEFAULT_RESOURCE_BUDGET_SLICES["latency_le_4000ms"]},
        conservative_budget_upper_bound=False,
    )
    rep_cons = evaluate_resource_budget_slices(
        [borderline],
        slices={"latency_le_4000ms": DEFAULT_RESOURCE_BUDGET_SLICES["latency_le_4000ms"]},
        conservative_budget_upper_bound=True,
    )
    assert rep_point["slices"]["latency_le_4000ms"]["budget_eligible_candidates"] == ["borderline_lat"]
    assert rep_cons["slices"]["latency_le_4000ms"]["budget_eligible_candidates"] == []
    assert rep_cons["slices"]["latency_le_4000ms"]["excluded_by_budget"][0]["excluded_reason"] == "EXCEEDS_BUDGET"


# ---------------------------------------------------------------------------
# 5. Exact Rational Witnesses Tests
# ---------------------------------------------------------------------------


def test_exact_non_compensatory_impossibility_witness() -> None:
    witness = exact_non_compensatory_impossibility_witness()
    assert witness["verified"] is True
    assert witness["min_coordinate_delta_exact"] == Fraction(1, 4)
    assert witness["universal_positive_weight_theorem"]["all_deltas_strictly_positive"] is True
    assert all(m > 0 for m in witness["weight_probe_margins_exact"].values())
    assert set(witness["per_gate_verifications"].keys()) == set(HARD_GATES)
    for gate in HARD_GATES:
        g_res = witness["per_gate_verifications"][gate]
        assert g_res["verified"] is True
        assert g_res["violator_admissible"] is False
        assert g_res["failed_hard_gates"] == [gate]
        assert g_res["pairwise_relation_vs_baseline"] == "INADMISSIBLE_CANDIDATE"
        assert g_res["frontier_winners"] == ["admissible_baseline"]


def test_exact_compression_masked_regression_witness() -> None:
    witness = exact_compression_masked_regression_witness()
    assert witness["verified"] is True
    assert witness["baseline_mean_exact"] == Fraction(22, 25)
    assert witness["candidate_mean_exact"] == Fraction(9, 10)
    assert witness["candidate_mean_exact"] > witness["baseline_mean_exact"]
    assert witness["compression_ratio_exact"] == Fraction(4, 1)
    assert witness["worst_slice_delta_exact"] == Fraction(-1, 5)
    assert witness["delta_max_exact"] == Fraction(1, 20)
    assert witness["worst_slice_delta_exact"] < -witness["delta_max_exact"]
    assert witness["naive_aggregate_pareto_promotes_candidate"] is True
    assert witness["cb23_candidate_qualification"]["admissible"] is False
    assert witness["cb23_candidate_qualification"]["qualification_status"] == "HOLD_NON_COMPENSATORY_FAIL"
    assert witness["cb23_candidate_qualification"]["aggregate_masked_regression"] is True
    assert witness["cb23_pairwise_relation"] == "INADMISSIBLE_CANDIDATE"
    assert witness["cb23_frontier_winners"] == ["baseline_uncompressed"]


def test_exact_deployment_vs_adaptation_witness() -> None:
    witness = exact_deployment_vs_adaptation_witness()
    assert witness["verified"] is True
    assert witness["base_deploy_gpu_s_exact"] == Fraction(3, 250)
    assert witness["cand_deploy_gpu_s_exact"] == Fraction(1, 250)
    assert witness["deployment_speedup_ratio_exact"] == Fraction(3, 1)
    assert witness["cand_adapt_gpu_h_exact"] == Fraction(120, 1)
    assert witness["breakeven_queries_exact"] == Fraction(54_000_000, 1)
    assert witness["breakeven_queries"] == 54_000_000.0
    assert witness["dominates_in_4d_deployment_projection"] is True
    assert witness["relation_in_full_5d"] == "CANNOT_DOMINATE"
    assert witness["horizon_checks"][10_000]["cand_loses_lifecycle_cost"] is True
    assert witness["horizon_checks"][53_999_999]["cand_loses_lifecycle_cost"] is True
    assert witness["horizon_checks"][54_000_000]["exact_tie"] is True
    assert witness["horizon_checks"][54_000_001]["cand_wins_lifecycle_cost"] is True
    assert witness["horizon_checks"][100_000_000]["cand_wins_lifecycle_cost"] is True
    assert witness["short_horizon_q10k_winners"] == ["base_zero_adapt"]
    assert witness["long_horizon_q100m_winners"] == ["cand_120gpuh_3x_faster_deploy"]


# ---------------------------------------------------------------------------
# 6. Module Isolation & Path Hygiene Tests
# ---------------------------------------------------------------------------


def test_cb23_math_does_not_import_cb23_schema_and_has_no_local_paths() -> None:
    math_path = Path(__file__).resolve().parent.parent / "compactification_bench" / "cb23_math.py"
    test_path = Path(__file__).resolve()

    tree = ast.parse(math_path.read_text(encoding="utf-8"))
    imported_modules: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imported_modules.add(alias.name)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported_modules.add(node.module)
    assert not any("cb23_schema" in mod for mod in imported_modules)

    # Verify zero local drive letters, cloud-sync folder markers, or local file URIs
    forbidden_substrings = (
        chr(67) + ":" + chr(92),
        chr(68) + ":" + chr(92),
        "One" + "Drive",
        "file:" + "///",
    )
    for src_path in (math_path, test_path):
        text = src_path.read_text(encoding="utf-8")
        for bad in forbidden_substrings:
            assert bad not in text, f"Found forbidden substring {bad!r} in {src_path.name}"

    assert len(DEFAULT_5D_OBJECTIVES) == 5


def test_canonical_v1_schema_record_interoperability() -> None:
    """Verify cb23_math operates directly on strict cb23.compactification_economics.v1 dicts."""

    def _cost(val: float | int | None, unit: str, mclass: str, ci: list[float] | None = None) -> dict[str, Any]:
        return {
            "value": val,
            "ci_95": ci,
            "unit": unit,
            "measurement_class": mclass,
            "source_note": "unit_test_fixture",
        }

    def _gate(passed: bool, reasons: list[str] | None = None) -> dict[str, Any]:
        return {
            "passed": passed,
            "status": "PASS" if passed else "FAIL",
            "failure_reasons": [] if passed else (reasons or ["failed_gate"]),
            "details": {},
        }

    def _v1_record(
        cid: str,
        *,
        u_pt: float,
        u_ci: list[float],
        sem_pt: float,
        sem_ci: list[float],
        ood_pt: float | None,
        ood_ci: list[float] | None,
        ood_status: str,
        gpu_s: float,
        adapt_gpuh: float,
        adapt_cls: str,
        peak_hbm: int,
        acc: str = "rtx5080_cuda",
        privacy_ok: bool = True,
        worst_delta: float = 0.0,
    ) -> dict[str, Any]:
        dep_entries = {
            "persistent_mdl_bytes": _cost(3_200_000_000, "bytes", "measured", [3_200_000_000.0, 3_200_000_000.0]),
            "peak_hbm_bytes": _cost(
                peak_hbm,
                "bytes",
                "zero_exact" if peak_hbm == 0 else "measured",
                [float(peak_hbm), float(peak_hbm)],
            ),
            "working_context_bytes": _cost(4096, "bytes", "measured"),
            "latent_state_bytes": _cost(8192, "bytes", "measured"),
            "latency_ms_per_item": _cost(1200.0, "ms/item", "measured", [1150.0, 1250.0]),
            "vram_gb_sec_per_verified": _cost(5.0, "GB*s/verified_item", "measured"),
            "external_symbolic_code_zstd_bytes": _cost(0, "bytes", "zero_exact", [0.0, 0.0]),
            "external_symbolic_latency_ms": _cost(0.0, "ms/item", "zero_exact", [0.0, 0.0]),
            "human_review_time_s": _cost(None, "s/item", "not_measured", None),
            "per_query_compute_gpu_sec": _cost(gpu_s, "gpu_s/query", "measured", [gpu_s, gpu_s]),
        }
        adapt_entries = {
            "adaptation_gpu_hours": _cost(
                adapt_gpuh,
                "gpu_hours",
                adapt_cls,
                [adapt_gpuh, adapt_gpuh],
            ),
            "adaptation_tokens_processed": _cost(0 if adapt_cls == "zero_exact" else 1_000_000, "tokens", adapt_cls),
            "adaptation_wall_seconds": _cost(0.0 if adapt_cls == "zero_exact" else 3600.0, "seconds", adapt_cls),
            "adaptation_peak_vram_bytes": _cost(0 if adapt_cls == "zero_exact" else 8 * GIB, "bytes", adapt_cls),
            "adaptation_total_flops": _cost(None, "flops", "not_measured", None),
            "adaptation_usd_equiv": _cost(None, "usd_equiv", "not_measured", None),
        }
        failed = [] if privacy_ok else ["privacy"]
        return {
            "schema_version": "cb23.compactification_economics.v1",
            "record_id": f"rec_{cid}",
            "candidate_id": cid,
            "model_family": "test_family",
            "evidence_tier": "CB21_LIVE_RTX5080_REPLAY",
            "source_pin": {
                "repo": "MoralityLabAI/Compactification-Theory",
                "commit": "deadbeef",
                "artifact_path": "reports/fixture.json",
                "artifact_sha256": "0" * 64,
            },
            "epistemic_custody": {
                "is_retrospective_replay": True,
                "claims_new_confirmation": False,
                "historical_verdict_preserved": True,
                "pooling_prohibited": True,
                "sealed_reserves_untouched": True,
                "epistemic_scope": "retrospective_unit_test",
            },
            "verified_retained_utility": {
                "point": u_pt,
                "ci_95": u_ci,
                "n_independent_roots": 24,
                "anchor_point": 0.85,
                "delta_vs_anchor": round(u_pt - 0.85, 6),
                "worst_slice_name": "north",
                "worst_slice_score": max(0.0, 0.85 + worst_delta),
                "worst_slice_delta": worst_delta,
                "per_slice": {
                    "north": {
                        "point": max(0.0, 0.85 + worst_delta),
                        "ci_95": None,
                        "anchor": 0.85,
                        "delta": worst_delta,
                    }
                },
                "aggregate_masked_regression": False,
            },
            "semantic_fidelity": {
                "primary_score": sem_pt,
                "ci_95": sem_ci,
                "n_independent_roots": 24,
                "extraction_f1": None,
                "paired_discrimination_rate": sem_pt,
                "rewrite_invariance_rate": None,
                "evidence_grounding_rate": None,
                "false_consistency_rate": 0.05,
                "conditional_semantic_accuracy": None,
            },
            "out_of_domain_transfer": {
                "status": ood_status,
                "ood_score": ood_pt,
                "ood_ci_95": ood_ci,
                "id_score": u_pt,
                "ood_drop": None if ood_pt is None else round(ood_pt - u_pt, 6),
                "teacher_ood_drop": None,
                "regime_label": "ood_test",
                "n_independent_roots": 24 if ood_status == "measured" else 0,
            },
            "deployment_cost_vector": {
                "accelerator_class": acc,
                "entries": dep_entries,
                "cost_provenance_summary": {
                    "all_measured": True,
                    "has_measured": True,
                    "has_estimated": False,
                    "has_simulated": False,
                    "measured_fields": [
                        "latency_ms_per_item",
                        "latent_state_bytes",
                        "peak_hbm_bytes",
                        "per_query_compute_gpu_sec",
                        "persistent_mdl_bytes",
                        "vram_gb_sec_per_verified",
                        "working_context_bytes",
                    ],
                    "estimated_fields": [],
                    "simulated_fields": [],
                    "zero_exact_fields": [
                        "external_symbolic_code_zstd_bytes",
                        "external_symbolic_latency_ms",
                    ],
                    "not_measured_fields": ["human_review_time_s"],
                },
            },
            "adaptation_cost_vector": {
                "adaptation_regime": "zero_shot_frozen" if adapt_cls == "zero_exact" else "lora_repair_sft",
                "entries": adapt_entries,
                "cost_provenance_summary": {
                    "all_measured": adapt_cls == "measured",
                    "has_measured": adapt_cls == "measured",
                    "has_estimated": False,
                    "has_simulated": False,
                    "measured_fields": (
                        [
                            "adaptation_gpu_hours",
                            "adaptation_peak_vram_bytes",
                            "adaptation_tokens_processed",
                            "adaptation_wall_seconds",
                        ]
                        if adapt_cls == "measured"
                        else []
                    ),
                    "estimated_fields": [],
                    "simulated_fields": [],
                    "zero_exact_fields": (
                        [
                            "adaptation_gpu_hours",
                            "adaptation_peak_vram_bytes",
                            "adaptation_tokens_processed",
                            "adaptation_wall_seconds",
                        ]
                        if adapt_cls == "zero_exact"
                        else []
                    ),
                    "not_measured_fields": ["adaptation_total_flops", "adaptation_usd_equiv"],
                },
            },
            "non_compensatory_gates": {
                "correctness": _gate(True),
                "authorization": _gate(True),
                "provenance": _gate(True),
                "privacy": _gate(privacy_ok, ["privacy_canary_leak"]),
                "cost_complete": True,
                "all_hard_gates_passed": privacy_ok,
                "failed_hard_gates": failed,
                "admissibility_label": "ADMISSIBLE" if privacy_ok else "INADMISSIBLE_GATE_FAIL",
            },
            "historical_verdict": "REPLAY_OK",
            "notes": "schema_v1_interop_test",
        }

    base_v1 = _v1_record(
        "v1_base",
        u_pt=0.86,
        u_ci=[0.84, 0.88],
        sem_pt=0.85,
        sem_ci=[0.83, 0.87],
        ood_pt=0.82,
        ood_ci=[0.80, 0.84],
        ood_status="measured",
        gpu_s=0.012,
        adapt_gpuh=0.0,
        adapt_cls="zero_exact",
        peak_hbm=4 * GIB,
    )
    fast_v1 = _v1_record(
        "v1_fast_adapted",
        u_pt=0.92,
        u_ci=[0.90, 0.94],
        sem_pt=0.91,
        sem_ci=[0.89, 0.93],
        ood_pt=0.88,
        ood_ci=[0.86, 0.90],
        ood_status="measured",
        gpu_s=0.004,
        adapt_gpuh=120.0,
        adapt_cls="measured",
        peak_hbm=4 * GIB,
    )
    unmeasured_ood_v1 = _v1_record(
        "v1_ood_not_eval",
        u_pt=0.95,
        u_ci=[0.93, 0.97],
        sem_pt=0.94,
        sem_ci=[0.92, 0.96],
        ood_pt=None,
        ood_ci=None,
        ood_status="not_evaluated",
        gpu_s=0.003,
        adapt_gpuh=0.0,
        adapt_cls="zero_exact",
        peak_hbm=4 * GIB,
    )
    leaky_v1 = _v1_record(
        "v1_leaky",
        u_pt=0.99,
        u_ci=[0.98, 1.0],
        sem_pt=0.99,
        sem_ci=[0.98, 1.0],
        ood_pt=0.99,
        ood_ci=[0.98, 1.0],
        ood_status="measured",
        gpu_s=0.001,
        adapt_gpuh=0.0,
        adapt_cls="zero_exact",
        peak_hbm=2 * GIB,
        privacy_ok=False,
    )

    assert qualify_non_compensatory(base_v1)["admissible"] is True
    assert qualify_non_compensatory(leaky_v1)["admissible"] is False
    assert qualify_non_compensatory(leaky_v1)["failed_hard_gates"] == ["privacy"]

    be = compute_adaptation_breakeven(base_v1, fast_v1)
    assert be["status"] == "BREAKEVEN_FINITE"
    assert be["breakeven_queries_exact"] == Fraction(54_000_000, 1)

    # Unmeasured OOD (status='not_evaluated') MUST yield MISSING_METRIC -> UNRESOLVED (never coerced to 0.0!)
    pw_ood = compare_candidates_interval_pareto(unmeasured_ood_v1, base_v1)
    assert pw_ood["relation"] == "UNRESOLVED"
    assert "out_of_domain_transfer" in pw_ood["missing_metric_axes"]

    # Resource budget slices work seamlessly on canonical v1 nested `entries` + `per_query_compute_gpu_sec`
    sliced = evaluate_resource_budget_slices([base_v1, fast_v1, leaky_v1])
    assert sliced["slices"]["edge_4gib_hbm"]["excluded_by_non_compensatory_gate"][0]["candidate_id"] == "v1_leaky"
    assert set(sliced["slices"]["edge_4gib_hbm"]["strictly_certified_winners"]) == {"v1_base", "v1_fast_adapted"}
    assert sliced["slices"]["zero_adaptation_only"]["strictly_certified_winners"] == ["v1_base"]
    assert sliced["slices"]["long_horizon_q100m"]["strictly_certified_winners"] == ["v1_fast_adapted"]

