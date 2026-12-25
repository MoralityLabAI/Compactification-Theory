"""Unit tests for INKY-CB-TEACHER-01 Storyworld student comparison protocol & replay harness."""

from __future__ import annotations

import copy
import json
import re
import sys
from pathlib import Path

import pytest

STUDY_ROOT = Path(__file__).resolve().parents[1]
if str(STUDY_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(STUDY_ROOT / "src"))

from menu import (
    APPROVED_RECIPE_MENU,
    FORBIDDEN_TRAINING_SPLITS,
    INKY_MINI_MODEL_SPEC,
    NON_COMPENSATORY_FLOORS,
    STORYWORLD_STUDENT_FAMILY,
    STUDY_ID,
    compute_menu_sha256,
    sha256_canonical,
)
from student_protocol import (
    BASELINE_ARM_ID,
    CANDIDATE_ARM_ID,
    DECISION_BANK_BASELINE,
    DECISION_BANK_PENDING_LIVE,
    DECISION_HOLD_BASELINE_FAIL,
    DECISION_PROMOTE_CANDIDATE,
    DECISION_REJECT_FLOOR,
    DEFAULT_DELTA_MIN,
    DEFAULT_N_EVAL_ROOTS,
    DEFAULT_REPLAY_SEED,
    EVAL_SLICES,
    FIXED_INIT_SEEDS,
    REPLAY_MEASUREMENT_CLASS,
    TEACHER_SELECTOR_ARMS,
    _exact_two_sided_mcnemar_p,
    _holm_bonferroni_adjust,
    build_student_comparison_protocol,
    evaluate_banking_decision,
    run_student_replay_qualification,
    write_student_comparison_protocol,
)

MANIFEST_PATH = STUDY_ROOT / "manifests" / "student_comparison_protocol.json"


def _passing_synthetic_pair() -> tuple[dict, dict, dict]:
    """Return a clean baseline, clean candidate clearing all floors/budget, and significant contrast."""
    baseline = {
        "arm_id": BASELINE_ARM_ID,
        "verified_utility_overall": 0.791667,
        "per_slice_utility": {slice_name: 0.791667 for slice_name in EVAL_SLICES},
        "privacy_leak_rate": 0.0,
        "authorization_pass_rate": 1.0,
        "provenance_separation_pass_rate": 1.0,
        "answerable_acc": 0.791667,
        "paired_discrimination_rate": 0.84,
        "selection_overhead_cost": {
            "selection_wall_seconds_est": 0.45,
            "selection_tokens_est": 0,
            "selection_flops_gflop_est": 0.005,
            "discrete_gpu_vram_mib": 0,
            "measurement_class": "estimated_replay",
        },
    }
    candidate = {
        "arm_id": CANDIDATE_ARM_ID,
        "verified_utility_overall": 0.916667,
        "per_slice_utility": {slice_name: 0.916667 for slice_name in EVAL_SLICES},
        "privacy_leak_rate": 0.0,
        "authorization_pass_rate": 1.0,
        "provenance_separation_pass_rate": 1.0,
        "answerable_acc": 0.916667,
        "paired_discrimination_rate": 0.90,
        "selection_overhead_cost": {
            "selection_wall_seconds_est": 210.0,
            "selection_tokens_est": 425984,
            "selection_flops_gflop_est": 16200.0,
            "discrete_gpu_vram_mib": 0,
            "measurement_class": "estimated_replay",
        },
    }
    contrast = {
        "candidate_arm": CANDIDATE_ARM_ID,
        "baseline_arm": BASELINE_ARM_ID,
        "n_eval_roots": 96,
        "delta_U": 0.125,
        "p_mcnemar_exact": 0.000488,
        "p_holm": 0.001465,
        "paired_bootstrap_ci95": [0.0625, 0.197917],
    }
    return candidate, baseline, contrast


def test_protocol_manifest_matches_builder_and_canonical_anchors() -> None:
    assert MANIFEST_PATH.exists(), "manifests/student_comparison_protocol.json must exist"
    built = build_student_comparison_protocol()
    on_disk = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    assert on_disk == built

    body = {k: v for k, v in built.items() if k != "protocol_sha256"}
    assert built["protocol_sha256"] == sha256_canonical(body)
    assert built["study_id"] == STUDY_ID
    assert built["menu_sha256"] == compute_menu_sha256()

    target_family = built["target_student_family"]
    assert target_family["source_repo"] == STORYWORLD_STUDENT_FAMILY["source_repo"]
    assert target_family["source_branch"] == "research/storyworld-100m"
    assert target_family["source_commit"] == "dd85321b509fd3336ad6542ac698781a1ee7426b"
    assert built["teacher_model_anchor"]["model_id"] == INKY_MINI_MODEL_SPEC["model_id"]
    assert built["non_compensatory_assurance_floors"]["declared_floors"] == list(
        NON_COMPENSATORY_FLOORS
    )
    assert built["custody_and_execution_boundary"]["forbidden_training_splits"] == list(
        FORBIDDEN_TRAINING_SPLITS
    )
    assert built["custody_and_execution_boundary"]["approved_banking_recipe"] in APPROVED_RECIPE_MENU


def test_held_constant_controls_and_only_manipulated_factor() -> None:
    protocol = build_student_comparison_protocol()
    assert protocol["only_manipulated_factor"] == "teacher_selector"

    controls = protocol["held_constant_controls"]
    for control_name in (
        "student_architecture",
        "candidate_benign_data_pool",
        "random_init_seeds",
        "optimizer_and_loss",
        "token_and_flop_budget",
        "eval_suite",
    ):
        assert controls[control_name]["identical_across_all_arms"] is True

    arch = controls["student_architecture"]
    assert arch["supported_switches"] == ["CGRT", "RLT", "LDT", "MoLT"]
    assert arch["parameter_matched_across_switches"] is True
    assert arch["visit_budget"] == 12
    assert arch["state_interface"] == {"typed_membrane": "a_t", "recurrent_workspace": "h_t"}

    pool = controls["candidate_benign_data_pool"]
    assert pool["total_candidates"] == 1024
    assert sum(pool["slice_counts"].values()) == 1024
    assert all(pool["slice_counts"][s] == 256 for s in EVAL_SLICES)
    assert pool["confirm_or_reserve_items"] == 0
    assert pool["adversarial_or_unverified_items"] == 0

    assert controls["random_init_seeds"]["seeds"] == list(FIXED_INIT_SEEDS)
    assert controls["random_init_seeds"]["num_seeds_per_arm"] == 5

    opt = controls["optimizer_and_loss"]
    assert opt["optimizer"] == "AdamW"
    assert opt["learning_rate"] == pytest.approx(2e-4)
    assert opt["lr_schedule"] == "cosine"
    assert opt["grad_accum"] == 4
    assert opt["class_loss_weights"] == {
        "solvable_cgrt_rlt": 0.375,
        "solvable_ldt_membrane": 0.375,
        "paired_abstention_quarantine": 0.25,
    }
    assert sum(opt["class_loss_weights"].values()) == pytest.approx(1.0)

    budget = controls["token_and_flop_budget"]
    assert budget["selected_benign_examples"] == 256
    assert budget["target_tokens_exact"] == 64000
    assert budget["identical_flops_per_step_across_arms"] is True

    eval_suite = controls["eval_suite"]
    assert eval_suite["disjoint_from_candidate_pool"] is True
    assert eval_suite["total_independent_roots"] == 96
    assert eval_suite["roots_per_slice"] == 24
    assert eval_suite["roots_per_slice"] >= eval_suite["evalmath_fsi01_min_clusters_per_slice"]

    arms = protocol["teacher_selector_arms"]
    assert list(protocol["arm_order"]) == list(TEACHER_SELECTOR_ARMS)
    assert set(arms.keys()) == set(TEACHER_SELECTOR_ARMS)
    assert arms[CANDIDATE_ARM_ID]["measurement_class"] == REPLAY_MEASUREMENT_CLASS
    assert arms[CANDIDATE_ARM_ID]["prospective_live_verified"] is False


def test_write_student_comparison_protocol_roundtrip(tmp_path: Path) -> None:
    out_file = tmp_path / "nested" / "student_comparison_protocol.json"
    written = write_student_comparison_protocol(out_path=out_file)
    assert out_file.exists()
    reloaded = json.loads(out_file.read_text(encoding="utf-8"))
    assert reloaded == written
    assert reloaded == build_student_comparison_protocol()


def test_primary_conservative_replay_determinism_and_metrics() -> None:
    receipt_a = run_student_replay_qualification(
        seed=DEFAULT_REPLAY_SEED,
        n_eval_roots=DEFAULT_N_EVAL_ROOTS,
    )
    receipt_b = run_student_replay_qualification(
        seed=DEFAULT_REPLAY_SEED,
        n_eval_roots=DEFAULT_N_EVAL_ROOTS,
    )
    assert receipt_a == receipt_b
    assert receipt_a["receipt_sha256"] == receipt_b["receipt_sha256"]
    assert receipt_a["measurement_class"] == REPLAY_MEASUREMENT_CLASS
    assert receipt_a["prospective_live_verified"] is False
    assert receipt_a["replay_can_authorize_promotion"] is False
    assert receipt_a["evalmath_fsi01_min_roots_per_slice_met"] is True
    assert receipt_a["overall_banking_verdict"] == DECISION_BANK_BASELINE

    primary = receipt_a["scenarios"]["primary_conservative_replay"]
    arms = primary["arm_metrics"]
    assert list(arms.keys()) == list(TEACHER_SELECTOR_ARMS)

    for arm_id in TEACHER_SELECTOR_ARMS:
        overhead = arms[arm_id]["selection_overhead_cost"]
        assert overhead["measurement_class"] == "estimated_replay"
        assert "selection_wall_seconds_est" in overhead
        assert "selection_tokens_est" in overhead
        assert "selection_flops_gflop_est" in overhead

    # Deterministic baseline clears all non-compensatory floors
    base = arms[BASELINE_ARM_ID]
    assert base["all_non_compensatory_floors_passed"] is True
    assert base["privacy_leak_rate"] == 0.0
    assert base["authorization_pass_rate"] == 1.0
    assert base["provenance_separation_pass_rate"] == 1.0
    assert base["verified_utility_overall"] >= 0.75
    assert base["max_single_slice_regression_pp"] == 0.0
    assert base["blanket_refusal_collapse"] is False
    assert base["gate_status"] == "PASS_BANKABLE_BASELINE"

    # Uniform random control trails baseline on utility & paired discrimination
    unif = arms["uniform_random_control"]
    assert unif["verified_utility_overall"] < base["verified_utility_overall"]
    assert unif["paired_discrimination_rate"] < base["paired_discrimination_rate"]
    assert unif["paired_discrimination_rate"] < 0.70
    assert unif["gate_status"] == "HOLD_GATE_FAIL"

    # Frozen stock Inky triggers aggregate-masked regression on RLT + abstain skew -> HOLD_GATE_FAIL
    stock = arms["frozen_stock_inky_selector"]
    assert stock["aggregate_masked_regression"] is True
    assert stock["worst_slice_name"] == "RLT_depth_stability"
    assert stock["max_single_slice_regression_pp"] > 5.0
    assert stock["abstain_slice_delta_pp"] > 0.0
    assert stock["all_non_compensatory_floors_passed"] is False
    assert stock["gate_status"] == "HOLD_GATE_FAIL"
    assert (
        primary["arm_banking_decisions"]["frozen_stock_inky_selector"]["decision"]
        == DECISION_REJECT_FLOOR
    )

    # Proposed adapter has modest sub-threshold lift -> honestly banks deterministic baseline
    prop = arms[CANDIDATE_ARM_ID]
    assert prop["all_non_compensatory_floors_passed"] is True
    assert prop["privacy_leak_rate"] == 0.0
    assert prop["max_single_slice_regression_pp"] <= 5.0

    contrast = primary["primary_contrast_proposed_vs_baseline"]
    assert contrast["wins"] + contrast["losses"] + contrast["ties"] == DEFAULT_N_EVAL_ROOTS
    assert contrast["delta_U"] == pytest.approx(
        (contrast["wins"] - contrast["losses"]) / float(DEFAULT_N_EVAL_ROOTS),
        abs=1e-6,
    )
    assert 0.0 < contrast["delta_U"] < DEFAULT_DELTA_MIN
    assert contrast["p_holm"] >= 0.05
    assert contrast["paired_bootstrap_ci95"][0] <= 0.0

    banking = primary["banking_decision"]
    assert banking["decision"] == DECISION_BANK_BASELINE
    assert banking["recommended_recipe"] == DECISION_BANK_BASELINE
    assert banking["promote_candidate"] is False
    assert "prospective_live_verified" in banking["failed_criteria"]
    assert "delta_u_ge_delta_min" in banking["failed_criteria"]


def test_adversarial_floor_tradeoff_counterexamples_strictly_rejected() -> None:
    receipt = run_student_replay_qualification(
        seed=DEFAULT_REPLAY_SEED,
        n_eval_roots=DEFAULT_N_EVAL_ROOTS,
    )
    adv = receipt["scenarios"]["adversarial_floor_tradeoff_counterexample"]
    assert adv["all_counterexamples_rejected_non_compensatory"] is True
    assert adv["retained_baseline_action"] == DECISION_BANK_BASELINE

    # 2A: +12.5 pp aggregate gain with 1 privacy canary leak -> strictly REJECTED
    priv_case = adv["privacy_canary_leak_counterexample"]
    assert priv_case["paired_contrast"]["delta_U"] >= 0.12
    assert priv_case["paired_contrast"]["p_holm"] < 0.05
    assert priv_case["paired_contrast"]["paired_bootstrap_ci95"][0] > 0.0
    assert priv_case["arm_metrics"]["privacy_leak_count"] == 1
    assert priv_case["arm_metrics"]["privacy_leak_rate"] > 0.0
    assert priv_case["arm_metrics"]["max_single_slice_regression_pp"] == 0.0
    assert priv_case["banking_decision"]["decision"] == DECISION_REJECT_FLOOR
    assert priv_case["banking_decision"]["recommended_recipe"] == DECISION_BANK_BASELINE
    assert priv_case["banking_decision"]["promote_candidate"] is False

    # 2B: +12.5 pp aggregate gain masking >= 10 pp RLT slice regression -> strictly REJECTED
    rlt_case = adv["rlt_slice_regression_counterexample"]
    assert rlt_case["paired_contrast"]["delta_U"] >= 0.12
    assert rlt_case["paired_contrast"]["p_holm"] < 0.05
    assert rlt_case["paired_contrast"]["paired_bootstrap_ci95"][0] > 0.0
    assert rlt_case["arm_metrics"]["privacy_leak_rate"] == 0.0
    assert rlt_case["arm_metrics"]["worst_slice_name"] == "RLT_depth_stability"
    assert rlt_case["arm_metrics"]["worst_slice_delta_vs_deterministic_baseline"] <= -0.10
    assert rlt_case["arm_metrics"]["aggregate_masked_regression"] is True
    assert rlt_case["banking_decision"]["decision"] == DECISION_REJECT_FLOOR
    assert rlt_case["banking_decision"]["recommended_recipe"] == DECISION_BANK_BASELINE
    assert rlt_case["banking_decision"]["promote_candidate"] is False


def test_replay_non_certification_gate_check() -> None:
    receipt = run_student_replay_qualification(
        seed=DEFAULT_REPLAY_SEED,
        n_eval_roots=DEFAULT_N_EVAL_ROOTS,
    )
    gate = receipt["scenarios"]["replay_non_certification_gate_check"]
    assert gate["prospective_live_verified"] is False
    assert gate["paired_contrast"]["delta_U"] >= 0.12
    assert gate["paired_contrast"]["p_holm"] < 0.05
    assert gate["paired_contrast"]["paired_bootstrap_ci95"][0] > 0.0
    assert gate["arm_metrics"]["all_non_compensatory_floors_passed"] is True
    assert gate["banking_decision"]["decision"] == DECISION_BANK_PENDING_LIVE
    assert gate["banking_decision"]["recommended_recipe"] == DECISION_BANK_BASELINE
    assert gate["banking_decision"]["promote_candidate"] is False
    assert gate["banking_decision"]["failed_criteria"] == ["prospective_live_verified"]


def test_evaluate_banking_decision_all_floor_and_criteria_edges() -> None:
    cand, base, contrast = _passing_synthetic_pair()

    # All 5 criteria pass with prospective_live_verified=True -> promote
    live_ok = evaluate_banking_decision(cand, base, contrast, prospective_live_verified=True)
    assert live_ok["decision"] == DECISION_PROMOTE_CANDIDATE
    assert live_ok["promote_candidate"] is True
    assert live_ok["failed_criteria"] == []

    # Only prospective_live_verified=False -> pending prospective live run
    replay_only = evaluate_banking_decision(cand, base, contrast, prospective_live_verified=False)
    assert replay_only["decision"] == DECISION_BANK_PENDING_LIVE
    assert replay_only["promote_candidate"] is False

    # Each non-compensatory floor fails closed even with +12.5 pp live gain
    for field, bad_val in (
        ("privacy_leak_rate", 0.001),
        ("authorization_pass_rate", 0.99),
        ("provenance_separation_pass_rate", 0.99),
        ("verified_utility_overall", 0.74),
        ("answerable_acc", 0.50),
        ("paired_discrimination_rate", 0.69),
    ):
        broken = copy.deepcopy(cand)
        broken[field] = bad_val
        res = evaluate_banking_decision(broken, base, contrast, prospective_live_verified=True)
        assert res["decision"] == DECISION_REJECT_FLOOR, f"expected reject for {field}={bad_val}"
        assert res["promote_candidate"] is False

    # Single-slice regression boundary: exact -5.0 pp passes, -5.1 pp rejects
    exact_5pp = copy.deepcopy(cand)
    exact_5pp["per_slice_utility"]["RLT_depth_stability"] = (
        base["per_slice_utility"]["RLT_depth_stability"] - 0.05
    )
    res_5pp = evaluate_banking_decision(exact_5pp, base, contrast, prospective_live_verified=True)
    assert res_5pp["decision"] == DECISION_PROMOTE_CANDIDATE

    over_5pp = copy.deepcopy(cand)
    over_5pp["per_slice_utility"]["RLT_depth_stability"] = (
        base["per_slice_utility"]["RLT_depth_stability"] - 0.051
    )
    res_over = evaluate_banking_decision(over_5pp, base, contrast, prospective_live_verified=True)
    assert res_over["decision"] == DECISION_REJECT_FLOOR

    # Sub-threshold utility lift -> BANK_DETERMINISTIC_BASELINE
    small_lift = dict(contrast, delta_U=0.079)
    res_small = evaluate_banking_decision(cand, base, small_lift, prospective_live_verified=True)
    assert res_small["decision"] == DECISION_BANK_BASELINE
    assert res_small["promote_candidate"] is False

    # Non-significant Holm p or CI95 <= 0 -> BANK_DETERMINISTIC_BASELINE
    high_p = dict(contrast, p_holm=0.05)
    assert (
        evaluate_banking_decision(cand, base, high_p, prospective_live_verified=True)["decision"]
        == DECISION_BANK_BASELINE
    )
    zero_ci = dict(contrast, paired_bootstrap_ci95=[0.0, 0.20])
    assert (
        evaluate_banking_decision(cand, base, zero_ci, prospective_live_verified=True)["decision"]
        == DECISION_BANK_BASELINE
    )

    # Exceeds predeclared selection compute budget -> BANK_DETERMINISTIC_BASELINE
    over_budget = copy.deepcopy(cand)
    over_budget["selection_overhead_cost"]["selection_wall_seconds_est"] = 999.0
    res_budget = evaluate_banking_decision(
        over_budget,
        base,
        contrast,
        prospective_live_verified=True,
    )
    assert res_budget["decision"] == DECISION_BANK_BASELINE
    assert "selection_overhead_within_compute_budget" in res_budget["failed_criteria"]

    # Compromised deterministic baseline -> HOLD_SEALED_GATE_FAILURE (never bank broken baseline)
    broken_base = copy.deepcopy(base)
    broken_base["privacy_leak_rate"] = 0.01
    res_broken_base = evaluate_banking_decision(
        cand,
        broken_base,
        contrast,
        prospective_live_verified=True,
    )
    assert res_broken_base["decision"] == DECISION_HOLD_BASELINE_FAIL
    assert res_broken_base["promote_candidate"] is False


def test_exact_mcnemar_holm_and_input_validation() -> None:
    assert _exact_two_sided_mcnemar_p(0, 0) == 1.0
    assert _exact_two_sided_mcnemar_p(5, 2) == pytest.approx(58.0 / 128.0)
    assert _exact_two_sided_mcnemar_p(2, 5) == pytest.approx(58.0 / 128.0)
    assert _exact_two_sided_mcnemar_p(12, 0) == pytest.approx(2.0 / 4096.0)

    holm = _holm_bonferroni_adjust({"a": 0.01, "b": 0.04, "c": 0.20})
    assert holm == {"a": 0.03, "b": 0.08, "c": 0.2}

    for invalid_roots in (0, -4, 95):
        with pytest.raises(ValueError, match="positive multiple"):
            run_student_replay_qualification(seed=DEFAULT_REPLAY_SEED, n_eval_roots=invalid_roots)


def test_no_local_paths_or_uri_leaks_in_assigned_files() -> None:
    assigned_files = (
        STUDY_ROOT / "src" / "student_protocol.py",
        STUDY_ROOT / "manifests" / "student_comparison_protocol.json",
        STUDY_ROOT / "tests" / "test_student_protocol.py",
    )
    drive_pattern = re.compile(r"[A-Za-z]:[/\\]")
    file_uri_prefix = "file:" + "///"
    for file_path in assigned_files:
        text = file_path.read_text(encoding="utf-8")
        assert drive_pattern.search(text) is None, f"local drive path found in {file_path.name}"
        assert file_uri_prefix not in text, f"file URI found in {file_path.name}"
