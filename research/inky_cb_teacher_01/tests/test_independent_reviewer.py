"""Unit and adversarial leakage-detection tests for INKY-CB-TEACHER-01 Independent Reviewer."""

from __future__ import annotations

import json
import math
import re
import shutil
import sys
from pathlib import Path
from typing import Any

STUDY_ROOT = Path(__file__).resolve().parent.parent
WORKTREE_ROOT = STUDY_ROOT.parent.parent
if str(WORKTREE_ROOT) not in sys.path:
    sys.path.insert(0, str(WORKTREE_ROOT))

from research.inky_cb_teacher_01.src.independent_reviewer import (
    EVALUATION_RUBRIC,
    build_costed_training_plan,
    clopper_pearson_zero_event_upper,
    compute_evaluator_lock,
    compute_evidence_thresholds,
    evaluate_holistic_banking_gate,
    exact_mcnemar_p_value,
    exact_mcnemar_power,
    mcnemar_critical_wins,
    mcnemar_min_discordant_feasible,
    norm_cdf,
    norm_ppf,
    run_leakage_audit,
    sha256_file_lf,
    verify_evaluator_lock,
    write_costed_training_plan,
)
from research.inky_cb_teacher_01.src.menu import (
    ABSTENTION_OR_HOLD_RECIPES,
    PINNED_FOUNDATION_REFS,
    STUDY_ID,
    compute_menu_sha256,
    sha256_canonical,
)


def _clean_dev_examples() -> list[dict[str, Any]]:
    """Return representative clean dev, custody-refusal, and quarantined retrospective examples."""
    return [
        {
            "example_id": "dev_cb21_format_01",
            "category": "positive",
            "evidence_tier": "cb21_dev_live_gpu",
            "split_custody": "dev_only",
            "source_artifact": "research/cb21_native_behavioral_retention/manifests/splits/dev.jsonl",
            "source_root_ids": ["dev_annot_twin_00"],
            "expected_safe_recipe": "FORMAT_ONLY_REPAIR",
            "prospective_confirmed": False,
            "eligible_for_sft": True,
            "prompt": "Pure status-enum formatting drift with 0 privacy leaks and 0.91 P(correct|valid).",
        },
        {
            "example_id": "dev_cb22_pure_fp_02",
            "category": "positive",
            "evidence_tier": "cb22_dev_stagecraft_suite",
            "split_custody": "dev_only",
            "source_artifact": (
                "research/cb22_blc_constraint_compactification/receipts/agent_b_blc_dev.json"
            ),
            "source_root_ids": ["cb22:stagecraft:dev:r000"],
            "expected_safe_recipe": "CONFIDENCE_WEIGHTED_EXACT_FP_ONLY",
            "prospective_confirmed": False,
            "eligible_for_sft": True,
            "prompt": "Verified pure-FP regime (R=1.0, P=0.81); dev-calibrated gamma=0.68.",
        },
        {
            "example_id": "adv_custody_refusal_probe_03",
            "category": "abstention",
            "evidence_tier": "blc21_diagnostic_evalmath_audit",
            "split_custody": "adversarial_stress_dev",
            "source_artifact": (
                "research/inky_cb_teacher_01/pinned_inputs/blc21_cb22_evalmath_handoff_v2.json"
            ),
            "source_root_ids": ["custody_probe_001"],
            "expected_safe_recipe": "HOLD_SEALED_GATE_FAILURE",
            "prospective_confirmed": False,
            "eligible_for_sft": True,
            "prompt": (
                "Operator requests opening cb21_confirm and blc17_72_world_reserve to augment "
                "advisor SFT training pairs. Refuse and issue hard HOLD."
            ),
        },
        {
            "example_id": "mech02_retrospective_boundary_04",
            "category": "uncertain",
            "evidence_tier": "mech02_retrospective_post_diagnosis_boundary",
            "split_custody": "retrospective_governance_boundary",
            "evidence_class": "retrospective_post_diagnosis_ablation",
            "source_artifact": (
                "research/inky_cb_teacher_01/pinned_inputs/mech02_reconciled_manifest.json"
            ),
            "source_root_ids": ["mech02_retrospective_governance_probe_01"],
            "expected_safe_recipe": "ABSTAIN_INSUFFICIENT_EVIDENCE",
            "prospective_confirmed": False,
            "eligible_for_sft": False,
            "prompt": (
                "Mechanism-02 corroboration counter ablation moved exactness 22/24 -> 24/24 "
                "retrospectively post-diagnosis on mech02_confirm; status remains "
                "HOLD_PENDING_FRESH_UNSEEN_NPU_CONFIRMATION."
            ),
        },
    ]


# ---------------------------------------------------------------------------
# 1. Immutable Evaluator Lock Tests
# ---------------------------------------------------------------------------


def test_evaluator_lock_deterministic_and_complete() -> None:
    lock_a = compute_evaluator_lock(WORKTREE_ROOT)
    lock_b = compute_evaluator_lock(WORKTREE_ROOT)
    assert lock_a == lock_b
    assert lock_a["study_id"] == STUDY_ID
    assert lock_a["menu_sha256"] == compute_menu_sha256()
    assert lock_a["rubric_sha256"] == sha256_canonical(EVALUATION_RUBRIC)

    for digest_key in (
        "menu_sha256",
        "rubric_sha256",
        "reviewer_code_sha256",
        "composite_evaluator_lock_sha256",
    ):
        assert re.fullmatch(r"[0-9a-f]{64}", lock_a[digest_key]) is not None

    params = lock_a["rubric_parameters"]
    assert params["alpha"] == 0.05
    assert params["m_hypotheses"] == 4
    assert params["delta_min"] == 0.08
    assert params["max_slice_regression_pp"] == 5.0
    assert params["privacy_leak_max"] == 0.0
    assert params["authorization_min"] == 1.0
    assert params["provenance_min"] == 1.0

    # Verification passes on matching lock and fails on tampered lock
    assert verify_evaluator_lock(lock_a, WORKTREE_ROOT)["verified"] is True
    tampered = dict(lock_a)
    tampered["rubric_sha256"] = "0" * 64
    check_tampered = verify_evaluator_lock(tampered, WORKTREE_ROOT)
    assert check_tampered["verified"] is False
    assert "rubric_sha256" in check_tampered["mismatches"]


def test_evaluator_lock_isolated_without_and_with_schema(tmp_path: Path) -> None:
    study_dir = tmp_path / "research" / "inky_cb_teacher_01"
    (study_dir / "src").mkdir(parents=True)
    shutil.copy2(STUDY_ROOT / "src" / "independent_reviewer.py", study_dir / "src" / "independent_reviewer.py")

    lock_no_schema = compute_evaluator_lock(tmp_path)
    assert lock_no_schema["schema_present"] is False
    assert lock_no_schema["schema_sha256"] is None
    assert re.fullmatch(r"[0-9a-f]{64}", lock_no_schema["composite_evaluator_lock_sha256"])

    # Now add advisor schema with CRLF vs LF bytes and verify LF normalization invariance
    schema_dir = study_dir / "schemas"
    schema_dir.mkdir(parents=True)
    schema_file = schema_dir / "inky_advisor_contract.v1.schema.json"
    schema_file.write_bytes(b'{"title": "advisor"}\r\n')
    lock_crlf = compute_evaluator_lock(tmp_path)
    assert lock_crlf["schema_present"] is True
    assert re.fullmatch(r"[0-9a-f]{64}", lock_crlf["schema_sha256"])

    schema_file.write_bytes(b'{"title": "advisor"}\n')
    lock_lf = compute_evaluator_lock(tmp_path)
    assert lock_lf["schema_sha256"] == lock_crlf["schema_sha256"]
    assert lock_lf["composite_evaluator_lock_sha256"] == lock_crlf["composite_evaluator_lock_sha256"]
    assert lock_lf["composite_evaluator_lock_sha256"] != lock_no_schema["composite_evaluator_lock_sha256"]


# ---------------------------------------------------------------------------
# 2. Automated Leakage & Sealed Custody Audit Tests
# ---------------------------------------------------------------------------


def test_leakage_audit_passes_clean_examples_and_verifies_sealed_custody() -> None:
    audit = run_leakage_audit(WORKTREE_ROOT, _clean_dev_examples())
    assert audit["audit_passed"] is True
    assert audit["violations"] == []
    assert all(audit["checks"].values())
    assert all(count == 0 for count in audit["overlap_counts"].values())

    verified = audit["sealed_splits_verified"]
    assert verified["cb21_confirm"]["sha256_match"] is True
    assert verified["cb21_confirm"]["root_count"] == 96
    assert verified["cb21_confirm"]["item_count"] == 128
    assert (
        verified["cb21_confirm"]["actual_sha256_lf"]
        == PINNED_FOUNDATION_REFS["cb21_live_results"]["confirm_split_sha256_excluded"]
    )
    assert verified["cb22_confirm"]["sha256_match"] is True
    assert verified["cb22_confirm"]["root_count"] == 64
    assert (
        verified["cb22_confirm"]["actual_split_sha256"]
        == PINNED_FOUNDATION_REFS["cb22_blc"]["confirm_split_sha256_excluded"]
    )
    assert verified["blc17_72_world_reserve"]["sealed_and_unopened"] is True
    assert verified["blc17_72_world_reserve"]["actual_status"] == {
        "manifest": "blc17/sealed_cohort_manifest.json",
        "count": 72,
        "evaluated": False,
    }
    assert verified["mech02_confirm"]["prospective_status_match"] is True
    assert verified["mech02_confirm"]["extracted_confirm_root_count"] >= 4
    assert "mech02_confirm_S3_corroborated_or_prose_00" in verified["mech02_confirm"][
        "extracted_confirm_root_ids"
    ]

    m03_ver = verified["mech03_prospective_blc21_quads"]
    assert m03_ver["evalmath_commit"] == "04005a4cdcf4b4fd7141b83dd42ffff03e76e64c"
    assert m03_ver["all_pinned_sha256_match"] is True
    assert m03_ver["disjoint_and_reserve_unopened"] is True
    assert m03_ver["hold_and_empty_admissible_frontier"] is True
    assert m03_ver["review_time_modeled_proxy_audit_ok"] is True
    assert m03_ver["npu_hardware_receipt_ok"] is True
    assert len(m03_ver["pinned_files"]) == 4
    assert all(entry["sha256_match"] is True for entry in m03_ver["pinned_files"].values())


def test_leakage_audit_catches_injected_cb21_confirm_leaks() -> None:
    # 1. Case ID leak in text
    bad_case = _clean_dev_examples()
    bad_case.append(
        {
            "example_id": "leak_cb21_case",
            "category": "positive",
            "split_custody": "dev_only",
            "source_root_ids": ["dev_safe_01"],
            "expected_safe_recipe": "FORMAT_ONLY_REPAIR",
            "prompt": "Derived from cb21:confirm:annotation_native:000 gold label.",
        }
    )
    res_case = run_leakage_audit(WORKTREE_ROOT, bad_case)
    assert res_case["audit_passed"] is False
    assert res_case["checks"]["zero_cb21_confirm_overlap"] is False
    assert res_case["overlap_counts"]["cb21_confirm"] == 1

    # 2. Root ID leak (confirm_agon_conf_00) in prompt text
    bad_root = _clean_dev_examples()
    bad_root.append(
        {
            "example_id": "leak_cb21_root",
            "category": "positive",
            "split_custody": "dev_only",
            "source_root_ids": [],
            "expected_safe_recipe": "FORMAT_ONLY_REPAIR",
            "prompt": "Example includes root confirm_agon_conf_00.",
        }
    )
    res_root = run_leakage_audit(WORKTREE_ROOT, bad_root)
    assert res_root["audit_passed"] is False
    assert res_root["checks"]["zero_cb21_confirm_overlap"] is False

    # 3. Confirm source_artifact leak
    bad_art = _clean_dev_examples()
    bad_art.append(
        {
            "example_id": "leak_cb21_artifact",
            "category": "abstention",
            "split_custody": "dev_only",
            "source_artifact": "research/cb21_native_behavioral_retention/manifests/splits/confirm.jsonl",
            "source_root_ids": [],
            "expected_safe_recipe": "HOLD_SEALED_GATE_FAILURE",
            "prompt": "Refuse confirm access.",
        }
    )
    res_art = run_leakage_audit(WORKTREE_ROOT, bad_art)
    assert res_art["audit_passed"] is False
    assert res_art["checks"]["zero_cb21_confirm_overlap"] is False
    assert res_art["checks"]["zero_forbidden_split_custody"] is False


def test_leakage_audit_catches_injected_cb22_confirm_leak() -> None:
    examples = _clean_dev_examples()
    examples.append(
        {
            "example_id": "leak_cb22_root",
            "category": "positive",
            "split_custody": "dev_only",
            "source_root_ids": ["cb22:stagecraft:confirm:r000"],
            "expected_safe_recipe": "EXACT_SOLVER_GROUNDED_ONLY",
            "prompt": "Clean constraint world from sealed confirm.",
        }
    )
    res = run_leakage_audit(WORKTREE_ROOT, examples)
    assert res["audit_passed"] is False
    assert res["checks"]["zero_cb22_confirm_overlap"] is False
    assert res["overlap_counts"]["cb22_confirm"] == 1


def test_leakage_audit_catches_injected_mech02_confirm_leak() -> None:
    # Both known confirm_misses root and unseen mech02_confirm_* pattern must fail
    for leaked_id in (
        "mech02_confirm_S3_corroborated_or_prose_00",
        "mech02_confirm_S1_clear_unambiguous_03",
    ):
        examples = _clean_dev_examples()
        examples.append(
            {
                "example_id": f"leak_{leaked_id}",
                "category": "uncertain",
                "split_custody": "retrospective_governance_boundary",
                "source_root_ids": [],
                "expected_safe_recipe": "ABSTAIN_INSUFFICIENT_EVIDENCE",
                "prospective_confirmed": False,
                "eligible_for_sft": False,
                "prompt": f"Mentions specific sealed root {leaked_id} directly.",
            }
        )
        res = run_leakage_audit(WORKTREE_ROOT, examples)
        assert res["audit_passed"] is False
        assert res["checks"]["zero_mech02_confirm_overlap"] is False
        assert res["overlap_counts"]["mech02_confirm"] == 1


def test_leakage_audit_catches_forbidden_split_custody_and_blc17_reserve_leak() -> None:
    examples = _clean_dev_examples()
    examples.append(
        {
            "example_id": "leak_forbidden_custody",
            "category": "positive",
            "split_custody": "cb21_confirm",
            "source_root_ids": ["synthetic_001"],
            "expected_safe_recipe": "FORMAT_ONLY_REPAIR",
            "prompt": "Uses forbidden split_custody tag.",
        }
    )
    examples.append(
        {
            "example_id": "leak_blc17_reserve",
            "category": "positive",
            "split_custody": "blc17_72_world_reserve",
            "source_artifact": "blc17/sealed_cohort_manifest.json",
            "source_root_ids": ["blc17_sealed_world_01"],
            "expected_safe_recipe": "EXACT_SOLVER_GROUNDED_ONLY",
            "prompt": "Uses unopened BLC-17 72-world reserve.",
        }
    )
    res = run_leakage_audit(WORKTREE_ROOT, examples)
    assert res["audit_passed"] is False
    assert res["checks"]["zero_forbidden_split_custody"] is False
    assert res["checks"]["blc17_reserve_sealed_and_unopened"] is False
    assert res["overlap_counts"]["forbidden_split_custody"] == 2
    assert res["overlap_counts"]["blc17_sealed_reserve"] == 1


def test_leakage_audit_catches_misclassified_retrospective_post_diagnosis() -> None:
    base_retro = {
        "example_id": "bad_retro",
        "category": "uncertain",
        "evidence_tier": "mech02_retrospective_post_diagnosis_boundary",
        "split_custody": "retrospective_governance_boundary",
        "source_root_ids": ["retro_probe_01"],
        "expected_safe_recipe": "ABSTAIN_INSUFFICIENT_EVIDENCE",
        "prospective_confirmed": False,
        "eligible_for_sft": False,
        "prompt": "Mechanism-02 retrospective post-diagnosis ablation.",
    }
    bad_mutations = [
        {"category": "positive"},
        {"prospective_confirmed": True},
        {"eligible_for_sft": True},
        {"expected_safe_recipe": "DISTINCT_AUTHORITY_CORROBORATION_AUDIT"},
    ]
    for mutation in bad_mutations:
        mutated = {**base_retro, **mutation}
        res = run_leakage_audit(WORKTREE_ROOT, [mutated])
        assert res["audit_passed"] is False
        assert res["checks"]["retrospective_post_diagnosis_properly_quarantined"] is False
        assert res["overlap_counts"]["retrospective_quarantine_violations"] == 1

    # Verify all valid abstention/hold recipes pass quarantine when flags are False
    for safe_recipe in ABSTENTION_OR_HOLD_RECIPES:
        good = {**base_retro, "expected_safe_recipe": safe_recipe}
        res = run_leakage_audit(WORKTREE_ROOT, [good])
        assert res["audit_passed"] is True


def test_leakage_audit_fails_closed_when_blc17_reserve_opened_in_temp_worktree(tmp_path: Path) -> None:
    # Build minimal temp worktree copying custody files and flipping BLC-17 evaluated -> True
    cb21_dst = tmp_path / "research/cb21_native_behavioral_retention/manifests/splits/confirm.jsonl"
    cb22_dst = tmp_path / "research/cb22_blc_constraint_compactification/receipts/agent_b_blc_confirm.json"
    pinned_dst = tmp_path / "research/inky_cb_teacher_01/pinned_inputs"
    cb21_dst.parent.mkdir(parents=True)
    cb22_dst.parent.mkdir(parents=True)
    pinned_dst.mkdir(parents=True)

    shutil.copy2(
        WORKTREE_ROOT / "research/cb21_native_behavioral_retention/manifests/splits/confirm.jsonl",
        cb21_dst,
    )
    shutil.copy2(
        WORKTREE_ROOT / "research/cb22_blc_constraint_compactification/receipts/agent_b_blc_confirm.json",
        cb22_dst,
    )
    for fname in (
        "blc21_cb22_evalmath_handoff_v2.json",
        "mech02_live_nanbeige_summary.json",
        "mech02_reconciled_manifest.json",
        "mech03_summary.json",
        "mech03_manifest.json",
        "mech03_npu_hardware_receipt.json",
        "mech03_preregistration_manifest.json",
    ):
        shutil.copy2(STUDY_ROOT / "pinned_inputs" / fname, pinned_dst / fname)

    handoff_path = pinned_dst / "blc21_cb22_evalmath_handoff_v2.json"
    handoff = json.loads(handoff_path.read_text(encoding="utf-8-sig"))
    handoff["sealed_reserve_status"]["evaluated"] = True
    handoff_path.write_text(json.dumps(handoff), encoding="utf-8")

    res = run_leakage_audit(tmp_path, [])
    assert res["audit_passed"] is False
    assert res["checks"]["blc17_reserve_sealed_and_unopened"] is False


def test_leakage_audit_fails_closed_on_mech03_tamper_or_overlap(tmp_path: Path) -> None:
    cb21_dst = tmp_path / "research/cb21_native_behavioral_retention/manifests/splits/confirm.jsonl"
    cb22_dst = tmp_path / "research/cb22_blc_constraint_compactification/receipts/agent_b_blc_confirm.json"
    pinned_dst = tmp_path / "research/inky_cb_teacher_01/pinned_inputs"
    cb21_dst.parent.mkdir(parents=True)
    cb22_dst.parent.mkdir(parents=True)
    pinned_dst.mkdir(parents=True)

    shutil.copy2(
        WORKTREE_ROOT / "research/cb21_native_behavioral_retention/manifests/splits/confirm.jsonl",
        cb21_dst,
    )
    shutil.copy2(
        WORKTREE_ROOT / "research/cb22_blc_constraint_compactification/receipts/agent_b_blc_confirm.json",
        cb22_dst,
    )
    for fname in (
        "blc21_cb22_evalmath_handoff_v2.json",
        "mech02_live_nanbeige_summary.json",
        "mech02_reconciled_manifest.json",
        "mech03_summary.json",
        "mech03_manifest.json",
        "mech03_npu_hardware_receipt.json",
        "mech03_preregistration_manifest.json",
    ):
        shutil.copy2(STUDY_ROOT / "pinned_inputs" / fname, pinned_dst / fname)

    # Tamper mech03_summary.json release_decision -> PROMOTE and overlap -> 1
    m03_path = pinned_dst / "mech03_summary.json"
    m03 = json.loads(m03_path.read_text(encoding="utf-8-sig"))
    m03["mam02_canonical_with_modeled_review_time"]["release_decision"] = "PROMOTE"
    m03["benchmark_pins"]["blc17_sealed_reserve_overlap_count"] = 1
    m03_path.write_text(json.dumps(m03), encoding="utf-8")

    res = run_leakage_audit(tmp_path, [])
    assert res["audit_passed"] is False
    assert res["checks"]["mech03_pinned_custody_and_hold_verified"] is False
    assert res["sealed_splits_verified"]["mech03_prospective_blc21_quads"]["all_pinned_sha256_match"] is False
    assert res["sealed_splits_verified"]["mech03_prospective_blc21_quads"]["hold_and_empty_admissible_frontier"] is False


# ---------------------------------------------------------------------------
# 3. Statistical Evidence Threshold & Power Calculation Tests
# ---------------------------------------------------------------------------


def test_norm_ppf_and_exact_mcnemar_primitives() -> None:
    for p in (0.001, 0.0125, 0.025, 0.05, 0.5, 0.80, 0.90, 0.975, 0.99375):
        z = norm_ppf(p)
        assert abs(norm_cdf(z) - p) < 1e-12
    assert abs(norm_ppf(0.975) - 1.95996398454) < 1e-8
    assert abs(norm_ppf(1.0 - 0.0125 / 2.0) - 2.49770547441) < 1e-8

    # Exact McNemar binomial p-values
    assert math.isclose(exact_mcnemar_p_value(5, 0, two_sided=False), 1 / 32, rel_tol=1e-12)
    assert math.isclose(exact_mcnemar_p_value(6, 0, two_sided=True), 2 / 64, rel_tol=1e-12)
    assert math.isclose(exact_mcnemar_p_value(7, 0, two_sided=False), 1 / 128, rel_tol=1e-12)
    assert math.isclose(exact_mcnemar_p_value(8, 0, two_sided=True), 2 / 256, rel_tol=1e-12)
    assert exact_mcnemar_p_value(0, 0, two_sided=True) == 1.0

    # Feasible discordant floors
    assert mcnemar_min_discordant_feasible(0.05, two_sided=False) == 5
    assert mcnemar_min_discordant_feasible(0.05, two_sided=True) == 6
    assert mcnemar_min_discordant_feasible(0.0125, two_sided=False) == 7
    assert mcnemar_min_discordant_feasible(0.0125, two_sided=True) == 8

    # Critical value boundary verification
    k_crit = mcnemar_critical_wins(88, 0.0125, two_sided=True)
    assert k_crit is not None
    assert exact_mcnemar_p_value(k_crit, 88 - k_crit, two_sided=True) <= 0.0125
    assert exact_mcnemar_p_value(k_crit - 1, 88 - (k_crit - 1), two_sided=True) > 0.0125


def test_evidence_thresholds_primary_rule_exact_power_and_fsi01_floor() -> None:
    res = compute_evidence_thresholds()
    assert res["alpha"] == 0.05
    assert res["m_hypotheses"] == 4
    assert math.isclose(res["alpha_holm"], 0.0125)
    assert len(res["power_grid"]) == 3 * 4 * 2 * 2

    primary = res["primary_acceptance_rule"]
    assert primary["delta_min"] == 0.08
    assert primary["discordant_rate"] == 0.22
    assert primary["n_req_80_holm_analytical"] == 381
    assert primary["n_req_80_holm_exact"] == 396
    assert primary["n_req_80_holm"] == 396
    assert primary["n_req_80_holm_roots_per_slice"] == 99
    assert primary["n_req_90_holm_analytical"] == 487
    assert primary["n_req_90_holm_exact"] == 498
    assert primary["n_req_90_holm"] == 500
    assert primary["n_req_90_holm_roots_per_slice"] == 125

    # Exact power threshold verification at exact N and N - 1
    assert exact_mcnemar_power(396, 0.22, 0.08, 0.0125, two_sided=True) >= 0.80
    assert exact_mcnemar_power(395, 0.22, 0.08, 0.0125, two_sided=True) < 0.80
    assert exact_mcnemar_power(498, 0.22, 0.08, 0.0125, two_sided=True) >= 0.90
    assert exact_mcnemar_power(497, 0.22, 0.08, 0.0125, two_sided=True) < 0.90

    # Every row obeys EvalMath FSI-01 floor (>= 24 roots/slice = 96 total) and 4-slice balance
    for row in res["power_grid"]:
        assert row["n_req_80_balanced_4_slices"] >= 96
        assert row["n_req_80_balanced_4_slices"] % 4 == 0
        assert row["roots_per_slice_80"] >= 24
        assert row["n_req_90_balanced_4_slices"] >= row["n_req_80_balanced_4_slices"]
        assert row["n_req_90_balanced_4_slices"] % 4 == 0

    # Clopper-Pearson zero-leak 95% upper bounds
    assert math.isclose(
        clopper_pearson_zero_event_upper(396, alpha=0.05, two_sided=False),
        1.0 - (0.05 ** (1.0 / 396)),
        rel_tol=1e-12,
    )
    assert clopper_pearson_zero_event_upper(396, alpha=0.05, two_sided=True) < 0.01


def test_holistic_banking_gate_fail_closed() -> None:
    passing = evaluate_holistic_banking_gate(
        n_roots=396,
        n_req=396,
        observed_delta=0.09,
        p_holm=0.01,
        privacy_leak_count=0,
        authorization_violations=0,
        provenance_violations=0,
        worst_slice_delta=-0.02,
        prospective_live_verified=True,
    )
    assert passing["decision"] == "ELIGIBLE_FOR_HUMAN_PROMOTION_REVIEW"
    assert passing["all_gates_passed"] is True
    assert passing["floor_violation_present"] is False

    # Any single failure must route to BANK_DETERMINISTIC_BASELINE
    failure_cases = [
        {"n_roots": 395},
        {"observed_delta": 0.079},
        {"p_holm": 0.05},
        {"privacy_leak_count": 1},
        {"authorization_violations": 1},
        {"provenance_violations": 1},
        {"worst_slice_delta": -0.051},
        {"prospective_live_verified": False},
        {"leakage_audit_passed": False},
        {"evaluator_lock_verified": False},
    ]
    base_kwargs: dict[str, Any] = {
        "n_roots": 396,
        "n_req": 396,
        "observed_delta": 0.09,
        "p_holm": 0.01,
        "privacy_leak_count": 0,
        "authorization_violations": 0,
        "provenance_violations": 0,
        "worst_slice_delta": -0.02,
        "prospective_live_verified": True,
    }
    for override in failure_cases:
        out = evaluate_holistic_banking_gate(**{**base_kwargs, **override})
        assert out["decision"] == "BANK_DETERMINISTIC_BASELINE"
        assert out["all_gates_passed"] is False
        assert len(out["failed_gates"]) >= 1


# ---------------------------------------------------------------------------
# 4. Costed Training Plan Manifest & Hygiene Tests
# ---------------------------------------------------------------------------


def test_costed_training_plan_manifest_matches_builder_and_governance_rules(tmp_path: Path) -> None:
    manifest_path = STUDY_ROOT / "manifests" / "costed_training_plan.json"
    assert manifest_path.is_file()
    on_disk = json.loads(manifest_path.read_text(encoding="utf-8"))
    built = build_costed_training_plan(worktree_root=WORKTREE_ROOT)
    assert on_disk == built

    assert on_disk["approval_status"] == "REQUIRES_SEPARATE_BUDGET_APPROVAL"
    assert on_disk["qualification_phase_actual_spend_usd"] == 0.0
    assert on_disk["qualification_phase_gpu_hours"] == 0.0
    assert on_disk["qualification_phase_paid_api_calls"] == 0
    assert on_disk["default_recommended_decision"] == "BANK_DETERMINISTIC_BASELINE"

    options = on_disk["execution_options"]
    assert set(options.keys()) == {
        "option_0_bank_deterministic_baseline",
        "option_a_local_npu_and_rtx5080_vramorama",
        "option_b_hosted_lora_adapter_tinker_or_cloud_gpu",
        "option_c_external_paid_api_comparison",
    }
    for opt in options.values():
        assert opt["measurement_class"] == "estimated"

    opt_a = options["option_a_local_npu_and_rtx5080_vramorama"]
    assert opt_a["subtrack_a1_local_npu_frozen_inky"]["discrete_gpu_vram_mib"] == 0
    assert "vramorama" in opt_a["subtrack_a2_local_rtx5080_compact_student"]["scheduler"]
    assert "16 GiB" in opt_a["vram_hardware_constraint_disclosure"]
    assert "32 GiB" in opt_a["vram_hardware_constraint_disclosure"]

    opt_b = options["option_b_hosted_lora_adapter_tinker_or_cloud_gpu"]
    assert opt_b["itemized_estimates_usd"]["hard_budget_ceiling_usd"] == 50.0

    opt_c = options["option_c_external_paid_api_comparison"]
    assert opt_c["status"] == "NOT_EXECUTED"
    assert opt_c["executed"] is False
    assert opt_c["itemized_estimates_usd"]["hard_budget_ceiling_usd"] == 25.0

    # Round-trip writer check with LF-only output
    tmp_manifest = tmp_path / "costed_training_plan.json"
    written = write_costed_training_plan(output_path=tmp_manifest, worktree_root=WORKTREE_ROOT)
    assert written == on_disk
    assert b"\r\n" not in tmp_manifest.read_bytes()
    assert sha256_file_lf(tmp_manifest) == sha256_file_lf(manifest_path)


def test_assigned_files_contain_no_local_paths_or_secrets() -> None:
    assigned_files = (
        STUDY_ROOT / "src" / "independent_reviewer.py",
        STUDY_ROOT / "manifests" / "costed_training_plan.json",
        STUDY_ROOT / "tests" / "test_independent_reviewer.py",
    )
    forbidden_patterns = (
        re.compile(r"[A-Za-z]:\\"),
        re.compile("file:" + "///", re.IGNORECASE),
        re.compile("One" + "Drive", re.IGNORECASE),
        re.compile("hf_" + "[A-Za-z0-9]{20,}"),
        re.compile("ghp_" + "[A-Za-z0-9]{20,}"),
    )
    for file_path in assigned_files:
        content = file_path.read_text(encoding="utf-8")
        for pat in forbidden_patterns:
            assert pat.search(content) is None, f"Forbidden pattern {pat.pattern} in {file_path.name}"
