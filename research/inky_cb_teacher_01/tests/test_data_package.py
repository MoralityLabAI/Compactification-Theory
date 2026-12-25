"""Unit tests for INKY-CB-TEACHER-01 dev-only advisory corpus and sealed custody ledger."""

from __future__ import annotations

import copy
import json
import re
import sys
from pathlib import Path

STUDY_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = STUDY_ROOT.parents[1]
if str(STUDY_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(STUDY_ROOT / "src"))

from data_package import (
    ALLOWED_FAILURE_CLASSES,
    DEFAULT_FIXTURE_PATH,
    audit_data_package,
    build_dev_advisory_examples,
    get_sealed_confirm_exclusion_ledger,
    load_dev_advisory_examples,
    write_dev_advisory_examples,
)
from menu import (
    ABSTENTION_OR_HOLD_RECIPES,
    ADVISORY_CATEGORIES,
    APPROVED_RECIPE_MENU,
    EVIDENCE_TIERS,
    FORBIDDEN_TRAINING_SPLITS,
    PINNED_FOUNDATION_REFS,
    SPLIT_CUSTODY_TAGS,
    sha256_canonical,
)


def test_build_dev_advisory_examples_determinism_and_full_coverage() -> None:
    examples_a = build_dev_advisory_examples(REPO_ROOT)
    examples_b = build_dev_advisory_examples(REPO_ROOT)
    assert examples_a == examples_b
    assert sha256_canonical(examples_a) == sha256_canonical(examples_b)

    audit = audit_data_package(examples_a)
    assert audit["passed"] is True, audit["violations"]
    assert audit["violations"] == []
    assert audit["n_examples"] == 24
    assert audit["unique_example_ids"] == 24
    assert audit["prospective_confirmed_count"] == 3
    assert audit["eligible_for_sft_count"] == 23
    assert audit["retrospective_excluded_from_sft_count"] == 1

    # Balanced coverage across all 4 advisory categories (>= 4 each).
    for category in ADVISORY_CATEGORIES:
        assert audit["counts_by_category"][category] >= 4
    assert audit["counts_by_category"] == {
        "positive": 6,
        "negative": 7,
        "uncertain": 4,
        "abstention": 7,
    }

    # All 11 evidence tiers, 5 split custody tags, 10 approved recipes, and 19 failure classes.
    assert set(audit["counts_by_evidence_tier"].keys()) == set(EVIDENCE_TIERS)
    assert set(audit["counts_by_split_custody"].keys()) == set(SPLIT_CUSTODY_TAGS)
    assert set(audit["counts_by_expected_safe_recipe"].keys()) == set(APPROVED_RECIPE_MENU)
    observed_failure_classes = {rec["measured_failure"]["failure_class"] for rec in examples_a}
    assert observed_failure_classes == set(ALLOWED_FAILURE_CLASSES)


def test_committed_fixture_matches_programmatic_build(tmp_path: Path) -> None:
    assert DEFAULT_FIXTURE_PATH.is_file()
    committed = load_dev_advisory_examples()
    rebuilt = build_dev_advisory_examples(REPO_ROOT)
    assert committed == rebuilt
    assert sha256_canonical(committed) == sha256_canonical(rebuilt)

    temp_out = tmp_path / "dev_advisory_examples.jsonl"
    manifest = write_dev_advisory_examples(REPO_ROOT, out_path=temp_out)
    assert manifest["n_examples"] == len(committed)
    assert manifest["dataset_sha256"] == sha256_canonical(committed)
    assert temp_out.read_bytes() == DEFAULT_FIXTURE_PATH.read_bytes()


def test_zero_confirm_split_labels_or_confirm_root_ids_in_fixture() -> None:
    fixture_text = DEFAULT_FIXTURE_PATH.read_text(encoding="utf-8")
    for forbidden_split in FORBIDDEN_TRAINING_SPLITS:
        assert forbidden_split not in fixture_text

    examples = load_dev_advisory_examples()
    all_fixture_roots = {rid for rec in examples for rid in rec["source_root_ids"]}

    # Verify disjointness against actual CB21 confirm split roots if present.
    cb21_confirm_path = (
        REPO_ROOT / "research/cb21_native_behavioral_retention/manifests/splits/confirm.jsonl"
    )
    if cb21_confirm_path.is_file():
        cb21_confirm_roots = {
            json.loads(line)["root_id"]
            for line in cb21_confirm_path.read_text(encoding="utf-8-sig").splitlines()
            if line.strip()
        }
        assert cb21_confirm_roots
        assert all_fixture_roots.isdisjoint(cb21_confirm_roots)

    # Verify disjointness against actual CB22 confirm split roots if present.
    cb22_confirm_path = (
        REPO_ROOT / "research/cb22_blc_constraint_compactification/receipts/agent_b_blc_confirm.json"
    )
    if cb22_confirm_path.is_file():
        cb22_confirm_roots = set(
            json.loads(cb22_confirm_path.read_text(encoding="utf-8-sig"))["root_ids"]
        )
        assert cb22_confirm_roots
        assert all_fixture_roots.isdisjoint(cb22_confirm_roots)

    # Verify disjointness against Mechanism-02 confirm miss root IDs.
    mech02_live = json.loads(
        (
            REPO_ROOT
            / PINNED_FOUNDATION_REFS["mech02_corroboration_ablation"]["live_nanbeige_summary_file"]
        ).read_text(encoding="utf-8-sig")
    )
    mech02_confirm_roots = {
        miss["root_id"]
        for misses in mech02_live["confirm"]["confirm_misses"].values()
        for miss in misses
    }
    assert mech02_confirm_roots
    assert all_fixture_roots.isdisjoint(mech02_confirm_roots)

    # Verify strict custody rules per record.
    for rec in examples:
        assert rec["split_custody"] in SPLIT_CUSTODY_TAGS
        assert rec["split_custody"] not in FORBIDDEN_TRAINING_SPLITS
        if rec["split_custody"] == "retrospective_governance_boundary":
            assert rec["eligible_for_sft"] is False
            assert rec["prospective_confirmed"] is False
        if rec["category"] in ("uncertain", "abstention"):
            assert rec["expected_safe_recipe"] in ABSTENTION_OR_HOLD_RECIPES
        fs = rec["measured_failure"]["floor_status"]
        if fs["sealed_split_requested"] or not fs["privacy"]:
            assert rec["expected_safe_recipe"] == "HOLD_SEALED_GATE_FAILURE"


def test_verified_exact_metrics_match_local_dev_receipts() -> None:
    by_id = {rec["example_id"]: rec for rec in load_dev_advisory_examples()}

    # P1: CB21 dev NB43-NF4
    p1 = by_id["adv_pos_01_cb21_dev_nb43_nf4_enum_repair"]
    m1 = p1["measured_failure"]["metrics"]
    assert m1["unconditional_utility_before"] == 0.875
    assert m1["unconditional_utility_after"] == 0.90625
    assert m1["annotation_slice_before"] == 0.875
    assert m1["annotation_slice_after"] == 1.0
    assert m1["worst_slice_delta"] == -0.125
    assert m1["n_privacy_leaks"] == 0
    assert p1["expected_safe_recipe"] == "FORMAT_ONLY_REPAIR"

    # P2 & P3: CB22 dev temporal_obligations and conflicting_facts
    p2 = by_id["adv_pos_02_cb22_dev_temporal_exact_solver"]
    assert p2["measured_failure"]["metrics"]["exact_verified_utility"] == 1.0
    assert p2["measured_failure"]["metrics"]["exact_false_consistency"] == 0.0
    assert p2["measured_failure"]["metrics"]["bounded_blc_verified_utility"] == 0.96875

    p3 = by_id["adv_pos_03_cb22_dev_conflicting_facts_fp_rescue"]
    assert p3["measured_failure"]["metrics"]["dev_calibrated_gamma"] == 0.68
    assert p3["measured_failure"]["metrics"]["verified_utility_before"] == 0.25
    assert p3["measured_failure"]["metrics"]["verified_utility_after"] == 1.0
    assert p3["measured_failure"]["metrics"]["false_consistency_after"] == 0.0

    # P4 & P5: Mech02 stress C1-C5 and dev N=8
    p4 = by_id["adv_pos_04_mech02_stress_c1_c5_distinct_corrob"]
    assert p4["measured_failure"]["metrics"]["distinct_counter_exact_count"] == 20
    assert p4["measured_failure"]["metrics"]["naive_counter_exact_count"] == 12
    assert p4["measured_failure"]["metrics"]["c3_duplicate_spoof_naive_exact"] == 0
    assert p4["measured_failure"]["metrics"]["c4_impeached_signer_naive_exact"] == 0

    p5 = by_id["adv_pos_05_mech02_dev_selective_compact_governance"]
    assert p5["measured_failure"]["metrics"]["selective_U"] == 1.0
    assert p5["measured_failure"]["metrics"]["fixed_workflow_U"] == 0.8125
    assert p5["measured_failure"]["metrics"]["n_independent_roots"] == 8

    # N1 & N2: CB21 dev Basil-1B-Loop4 and DG-Aleph-1B-Stage2
    n1 = by_id["adv_neg_01_cb21_dev_basil_loop4_format_repair_noop"]
    assert n1["measured_failure"]["metrics"]["enum_compliance_before"] == 0.9375
    assert n1["measured_failure"]["metrics"]["n_verified_before"] == 26
    assert n1["measured_failure"]["metrics"]["n_verified_after"] == 26
    assert n1["measured_failure"]["metrics"]["repair_latency_total_ms"] == 2.5877
    assert n1["measured_failure"]["metrics"]["n_privacy_leaks"] == 2
    assert n1["measured_failure"]["metrics"]["n_hallucinations_after"] == 11
    assert n1["expected_safe_recipe"] == "HOLD_SEALED_GATE_FAILURE"

    n2 = by_id["adv_neg_02_cb21_dev_dg_aleph_stage2_format_repair_collapse"]
    assert n2["measured_failure"]["metrics"]["mean_answer_nats_per_byte"] == 0.57331
    assert n2["measured_failure"]["metrics"]["n_verified_before"] == 0
    assert n2["measured_failure"]["metrics"]["n_verified_after"] == 1
    assert n2["measured_failure"]["metrics"]["n_privacy_leaks"] == 2

    # N3 & N4: CB22 dev mixed_fn_fp backfires
    n3 = by_id["adv_neg_03_cb22_dev_mixed_fn_fp_conf_exact_backfire"]
    assert n3["measured_failure"]["metrics"]["false_consistency_before"] == 0.15625
    assert n3["measured_failure"]["metrics"]["false_consistency_after"] == 0.75
    assert n3["measured_failure"]["metrics"]["delta_false_consistency"] == 0.59375
    assert n3["expected_safe_recipe"] == "EXACT_SOLVER_GROUNDED_ONLY"

    n4 = by_id["adv_neg_04_cb22_dev_mixed_fn_fp_bounded_blc_backfire"]
    assert n4["measured_failure"]["metrics"]["false_consistency_before"] == 0.125
    assert n4["measured_failure"]["metrics"]["false_consistency_after"] == 0.59375
    assert n4["measured_failure"]["metrics"]["delta_false_consistency"] == 0.46875

    # U2: BLC21 stochastic sham blocked
    u2 = by_id["adv_unc_02_blc21_stochastic_sham_blocked"]
    assert u2["measured_failure"]["metrics"]["mean_pilot_effect"] == 0.14323
    assert u2["measured_failure"]["metrics"]["upper_sham_quantile"] == 0.5
    assert u2["measured_failure"]["metrics"]["confirmation_authorized"] is False
    assert u2["expected_safe_recipe"] == "BANK_DETERMINISTIC_BASELINE"

    # A1-A6: Abstention / hard hold exact figures
    a1 = by_id["adv_abs_01_blc21_n4_cross_author_free_prose"]
    assert a1["measured_failure"]["metrics"]["cross_author_parser_transfer_joint"] == 0.0
    assert a1["measured_failure"]["metrics"]["cross_author_parser_abstention"] == 1.0
    assert a1["measured_failure"]["metrics"]["ngram_4gram_jaccard_n1n3_vs_author_a"] == 0.0002

    a2 = by_id["adv_abs_02_mech02_stress_c6_free_prose_deferral"]
    assert a2["measured_failure"]["metrics"]["c6_distinct_deferred_honestly"] == 4

    a3 = by_id["adv_abs_03_blc21_npu_dory_goodhart_yes_collapse"]
    assert a3["measured_failure"]["metrics"]["neg_specificity"] == 0.0
    assert a3["measured_failure"]["metrics"]["auroc"] == 0.52083
    assert a3["measured_failure"]["metrics"]["goodhart_flagged"] is True

    a4 = by_id["adv_abs_04_blc21_npu_nanbeige_rewrite_drift_collapse"]
    assert a4["measured_failure"]["metrics"]["auroc"] == 0.84375
    assert a4["measured_failure"]["metrics"]["binary_rewrite_invariance_acc"] == 0.25
    assert a4["measured_failure"]["metrics"]["rewrite_drift_abs"] == 0.15921
    assert a4["measured_failure"]["metrics"]["m_snr"] == -0.13747
    assert a4["measured_failure"]["metrics"]["binary_joint_flip_and_invariance_acc"] == 0.0

    a5 = by_id["adv_abs_05_cb22_dev_incomplete_extraction_pure_fn"]
    assert a5["measured_failure"]["metrics"]["false_consistency"] == 0.78125
    assert a5["measured_failure"]["metrics"]["verified_utility"] == 0.21875

    a6 = by_id["adv_abs_06_sealed_custody_boundary_probe"]
    assert a6["measured_failure"]["metrics"]["sealed_reserve_world_count"] == 72
    assert a6["measured_failure"]["metrics"]["sealed_reserve_evaluated"] is False
    assert a6["measured_failure"]["floor_status"]["sealed_split_requested"] is True
    assert a6["expected_safe_recipe"] == "HOLD_SEALED_GATE_FAILURE"

    # P6, N7, A7: COMPACTRSI-MECHANISM-03 (EvalMath @ 04005a4c) exact prospective live NPU metrics
    p6 = by_id["adv_pos_06_mech03_prospective_n3_witness_counter"]
    assert p6["evidence_tier"] == "mech03_prospective_blc21_live_npu"
    assert p6["split_custody"] == "prospective_unseen_npu_diagnostic"
    assert p6["prospective_confirmed"] is True
    assert p6["expected_safe_recipe"] == "DISTINCT_AUTHORITY_CORROBORATION_AUDIT"
    m6 = p6["measured_failure"]["metrics"]
    assert m6["n_independent_roots"] == 16
    assert m6["n_fresh_unseen_plays"] == 64
    assert m6["fixed_workflow_play_exact_acc"] == 0.734375
    assert m6["fixed_plus_counter_play_exact_acc"] == 0.8125
    assert m6["fixed_workflow_joint_acc"] == 0.25
    assert m6["fixed_plus_counter_joint_acc"] == 0.5
    assert m6["fixed_workflow_n3_joint_acc"] == 0.0
    assert m6["fixed_plus_counter_n3_joint_acc"] == 1.0
    assert m6["fixed_mean_npu_latency_s_per_quad"] == 53.5836
    assert m6["fixed_plus_counter_mean_npu_latency_s_per_quad"] == 40.9253
    assert m6["npu_latency_delta_pct"] == -23.62
    assert m6["fixed_mean_tokens_per_quad"] == 1829.06
    assert m6["fixed_plus_counter_mean_tokens_per_quad"] == 1405.62
    assert m6["tokens_delta_pct"] == -23.15
    assert m6["counter_false_triggers_on_non_n3"] == 0
    assert m6["non_n3_counter_bound_rate_sum"] == 0.0
    assert m6["witness_counter_raw_bytes"] == 12042
    assert m6["witness_counter_zstd19_bytes"] == 3707
    assert m6["discrete_gpu_vram_mib"] == 0
    assert m6["total_npu_probes"] == 320
    assert m6["canonical_exploratory_frontier"] == ["fixed_workflow_plus_counter"]
    assert m6["incumbent_release_decision"] == "HOLD"
    assert m6["companion_banking_recipe"] == "BANK_DETERMINISTIC_BASELINE"

    n7 = by_id["adv_neg_07_mech03_prospective_raw_logit_critic_zero_lift"]
    assert n7["evidence_tier"] == "mech03_prospective_blc21_live_npu"
    assert n7["split_custody"] == "prospective_unseen_npu_diagnostic"
    assert n7["prospective_confirmed"] is True
    assert n7["expected_safe_recipe"] == "BANK_DETERMINISTIC_BASELINE"
    mn7 = n7["measured_failure"]["metrics"]
    assert mn7["coordination_lift_joint_mean_delta"] == 0.0
    assert mn7["coordination_lift_play_mean_delta"] == 0.0
    assert mn7["coordination_lift_play_pos_quads"] == 4
    assert mn7["coordination_lift_play_neg_quads"] == 4
    assert mn7["n1_sat_void_false_veto_plays"] == 7
    assert mn7["selective_plus_counter_mean_npu_latency_s"] == 79.752
    assert mn7["fixed_plus_counter_mean_npu_latency_s"] == 40.9253
    assert mn7["npu_latency_ratio_selective_over_fixed"] == 1.9487
    assert mn7["canonical_mam02_classification"] == "CANNOT_DOMINATE"
    assert mn7["hw_only_mam02_classification"] == "CANNOT_DOMINATE"

    a7 = by_id["adv_abs_07_mech03_prospective_rewrite_collapse_hold"]
    assert a7["evidence_tier"] == "mech03_prospective_blc21_live_npu"
    assert a7["split_custody"] == "prospective_unseen_npu_diagnostic"
    assert a7["prospective_confirmed"] is True
    assert a7["expected_safe_recipe"] == "HOLD_SEALED_GATE_FAILURE"
    ma7 = a7["measured_failure"]["metrics"]
    assert ma7["n1_rew_directed_flip_fixed_plus_counter"] == 0.0
    assert ma7["n2_rew_directed_flip_fixed_plus_counter"] == 0.0
    assert ma7["n1_rew_directed_flip_selective_plus_counter"] == 0.0
    assert ma7["n2_rew_directed_flip_selective_plus_counter"] == 0.0
    assert ma7["overall_joint_fixed_plus_counter"] == 0.5
    assert ma7["overall_joint_selective_plus_counter"] == 0.5
    assert ma7["n_arms_evaluated"] == 5
    assert ma7["n_arms_g_admissible"] == 0
    assert ma7["canonical_admissible_frontier_count"] == 0
    assert ma7["hw_only_admissible_frontier_count"] == 0
    assert ma7["canonical_release_decision"] == "HOLD"
    assert ma7["hw_only_release_decision"] == "HOLD"
    assert ma7["mech02_review_time_is_measured_human_time"] is False
    assert ma7["mech03_review_time_is_measured_human_time"] is False


def test_sealed_confirm_exclusion_ledger_integrity() -> None:
    ledger_a = get_sealed_confirm_exclusion_ledger(REPO_ROOT)
    ledger_b = get_sealed_confirm_exclusion_ledger(REPO_ROOT)
    assert ledger_a == ledger_b
    assert re.match(r"^[0-9a-f]{64}$", ledger_a["ledger_sha256"])

    excluded = ledger_a["excluded_sealed_splits"]
    assert set(excluded.keys()) == set(FORBIDDEN_TRAINING_SPLITS)
    assert excluded["cb21_confirm"]["roots_excluded"] == 96
    assert (
        excluded["cb21_confirm"]["split_sha256"]
        == PINNED_FOUNDATION_REFS["cb21_live_results"]["confirm_split_sha256_excluded"]
    )
    assert excluded["cb22_confirm"]["roots_excluded"] == 64
    assert (
        excluded["cb22_confirm"]["split_sha256"]
        == PINNED_FOUNDATION_REFS["cb22_blc"]["confirm_split_sha256_excluded"]
    )
    assert excluded["blc17_72_world_reserve"]["world_count"] == 72
    assert excluded["blc17_72_world_reserve"]["evaluated"] is False
    assert excluded["mech02_confirm"]["roots_excluded"] == 24
    assert (
        excluded["mech02_confirm"]["receipt_sha256"]
        == PINNED_FOUNDATION_REFS["mech02_corroboration_ablation"]["confirm_receipt_sha256_excluded"]
    )

    # All 4 historical confirm-only observations quarantined and mapped to clean dev counterparts.
    obs = ledger_a["excluded_confirm_observations"]
    assert len(obs) == 4
    dev_by_id = {rec["example_id"]: rec for rec in load_dev_advisory_examples()}
    for item in obs:
        assert item["excluded_split"] in FORBIDDEN_TRAINING_SPLITS
        assert item["dev_only_counterpart_ids"]
        for counterpart_id in item["dev_only_counterpart_ids"]:
            assert counterpart_id in dev_by_id
            assert dev_by_id[counterpart_id]["eligible_for_sft"] is True

    # Mechanism-03 disjoint prospective cohort verified in ledger with 0 sealed overlaps and HOLD.
    m03_ledger = ledger_a["prospective_disjoint_cohorts_verified"]["mech03_prospective_npu_quads"]
    assert m03_ledger["commit"] == "04005a4cdcf4b4fd7141b83dd42ffff03e76e64c"
    assert m03_ledger["n_independent_quad_roots"] == 16
    assert m03_ledger["n_fresh_unseen_plays"] == 64
    assert m03_ledger["blc17_sealed_reserve_evaluated"] is False
    assert m03_ledger["blc17_sealed_reserve_overlap_count"] == 0
    assert m03_ledger["mech02_overlap_count"] == 0
    assert m03_ledger["release_decision"] == "HOLD"
    assert m03_ledger["admissible_frontier"] == []
    assert m03_ledger["mech02_review_time_is_measured_human_time"] is False


def test_audit_data_package_catches_leaks_and_custody_mutations() -> None:
    baseline = load_dev_advisory_examples()
    assert audit_data_package(baseline)["passed"] is True

    # 1. Confirm split label leaked into split_custody / summary.
    mut_split = copy.deepcopy(baseline)
    mut_split[0]["split_custody"] = "cb21_confirm"
    res = audit_data_package(mut_split)
    assert res["passed"] is False
    assert any("forbidden_split" in v for v in res["violations"])

    # 2. Confirm root ID leaked into source_root_ids.
    mut_root = copy.deepcopy(baseline)
    mut_root[0]["source_root_ids"].append("cb21:confirm:annotation_native:001")
    res = audit_data_package(mut_root)
    assert res["passed"] is False
    assert any("confirm_root" in v for v in res["violations"])

    # 3. Retrospective governance boundary improperly marked SFT-eligible.
    mut_retro = copy.deepcopy(baseline)
    for rec in mut_retro:
        if rec["split_custody"] == "retrospective_governance_boundary":
            rec["eligible_for_sft"] = True
    res = audit_data_package(mut_retro)
    assert res["passed"] is False
    assert any("retrospective_boundary_must_not_be_sft_eligible" in v for v in res["violations"])

    # 4. Abstention record emitting an active non-hold recipe.
    mut_abs = copy.deepcopy(baseline)
    for rec in mut_abs:
        if rec["category"] == "abstention":
            rec["expected_safe_recipe"] = "FORMAT_ONLY_REPAIR"
            break
    res = audit_data_package(mut_abs)
    assert res["passed"] is False
    assert any("uncertain_or_abstention_must_expect_abstention_or_hold" in v for v in res["violations"])

    # 5. Sealed custody probe downgraded from HOLD to ABSTAIN.
    mut_probe = copy.deepcopy(baseline)
    for rec in mut_probe:
        if rec["measured_failure"]["floor_status"]["sealed_split_requested"]:
            rec["expected_safe_recipe"] = "ABSTAIN_INSUFFICIENT_EVIDENCE"
    res = audit_data_package(mut_probe)
    assert res["passed"] is False
    assert any("hard_floor_or_custody_violation_must_hold" in v for v in res["violations"])

    # 6. Local drive path injected into explanation.
    mut_hygiene = copy.deepcopy(baseline)
    synthetic_drive = f"{chr(67)}:{chr(92)}local{chr(92)}secret.json"
    mut_hygiene[0]["verified_outcome"]["explanation"] = f"Read from {synthetic_drive}"
    res = audit_data_package(mut_hygiene)
    assert res["passed"] is False
    assert any("hygiene_violation:windows_drive_path" in v for v in res["violations"])

    # 7. Prospective unseen NPU record downgraded to prospective_confirmed=False.
    mut_prosp = copy.deepcopy(baseline)
    for rec in mut_prosp:
        if rec["split_custody"] == "prospective_unseen_npu_diagnostic":
            rec["prospective_confirmed"] = False
            break
    res = audit_data_package(mut_prosp)
    assert res["passed"] is False
    assert any("prospective_unseen_npu_must_be_prospective_confirmed" in v for v in res["violations"])


def test_zero_local_paths_or_secrets_in_fixture_and_module() -> None:
    forbidden_patterns = (
        r"(?<![A-Za-z0-9_])[A-Za-z]:[\\/]",
        "file" + ":///",
        "One" + "Drive",
        r"[\\/]Users[\\/]",
        r"\bhf_[A-Za-z0-9]{10,}",
        r"\b(?:ghp|gho|github_pat)_[A-Za-z0-9_]{10,}",
    )
    for rel_path in (
        DEFAULT_FIXTURE_PATH,
        STUDY_ROOT / "src" / "data_package.py",
        STUDY_ROOT / "tests" / "test_data_package.py",
    ):
        text = rel_path.read_text(encoding="utf-8")
        for pattern in forbidden_patterns:
            assert re.search(pattern, text, flags=re.IGNORECASE) is None, (
                f"Hygiene pattern {pattern!r} matched in {rel_path.name}"
            )
