"""CB23 End-to-End Pipeline, Receipts, Manifest, Frontier Figures, and Scrub Verification Tests."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

from compactification_bench.cb23_replay import (
    FROZEN_REPLAY_TIERS,
    PINNED_INPUT_SHA256,
    TIER_CB21_LIVE,
    TIER_CB22_FORMAT_REPAIR,
    TIER_MECH02_TIER3_ABLATION,
    TIER_MECH02_TIER3_LIVE,
    TIER_MECH03_LIVE_BLC21,
    build_cb23_counterexamples,
    replay_all_frozen_tiers,
    resolve_repo_root,
)
from compactification_bench.cb23_schema import validate_cb23_record

FORBIDDEN_SCRUB_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"(?<![A-Za-z])[A-Za-z]:\\"),
    re.compile("file:" + "///", re.IGNORECASE),
    re.compile("One" + "Drive", re.IGNORECASE),
    re.compile(r"\\Us" + r"ers\\|/Us" + r"ers/"),
    re.compile(r"\bhf_[A-Za-z0-9]{10,}\b"),
    re.compile(r"\bghp_[A-Za-z0-9]{10,}\b"),
    re.compile(r"\bsk-[A-Za-z0-9]{16,}\b"),
)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_cb23_manifest_receipts_and_figures_integrity() -> None:
    root = resolve_repo_root()
    study_dir = root / "research" / "cb23_multidimensional_compactification_economics"
    manifest_path = study_dir / "manifests" / "cb23_manifest.json"
    assert manifest_path.is_file(), "cb23_manifest.json missing"

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["schema_version"] == "cb23.manifest.v1"
    assert manifest["epistemic_policy"]["pooling_prohibited"] is True
    assert manifest["epistemic_policy"]["pooled_aggregate_computed"] is False
    assert manifest["epistemic_policy"]["retroactive_rescoring_as_new_confirmation_prohibited"] is True
    assert manifest["epistemic_policy"]["sealed_reserves_untouched"] is True
    assert manifest["epistemic_policy"]["gpu_workloads_launched"] == 0
    assert manifest["epistemic_policy"]["paid_api_calls"] == 0
    assert manifest["epistemic_policy"]["new_training_steps"] == 0

    counts = manifest["summary_counts"]
    assert counts["frozen_replay_tiers"] == 10
    assert counts["frozen_replay_records"] == 57
    assert counts["counterexample_records"] == 9
    assert counts["total_validated_records"] == 66
    assert counts["schema_errors"] == 0
    assert counts["resource_budget_slices"] == 10
    assert counts["exact_rational_witnesses_verified"] == 3

    # Verify schema digest
    schema_path = root / manifest["schema_artifact"]["path"]
    assert _sha256(schema_path) == manifest["schema_artifact"]["sha256"]

    # Verify pinned external input digests
    for relpath, expected_sha in PINNED_INPUT_SHA256.items():
        assert manifest["pinned_external_inputs"][relpath] == expected_sha
        assert _sha256(root / relpath) == expected_sha

    # Verify all 3 receipts exist and match manifest SHA-256
    for _name, meta in manifest["receipts"].items():
        rpath = root / meta["path"]
        assert rpath.is_file()
        assert _sha256(rpath) == meta["sha256"]

    # Verify all 4 PNG + SVG frontier visualizations exist, are non-empty, and match manifest SHA-256
    assert len(manifest["figures"]) == 4
    figures_dir = study_dir / "figures"
    for _stem, pair in manifest["figures"].items():
        for fmt in ("png", "svg"):
            fpath = figures_dir / pair[fmt]["file"]
            assert fpath.is_file()
            assert fpath.stat().st_size == pair[fmt]["bytes"]
            assert fpath.stat().st_size > 5_000
            assert _sha256(fpath) == pair[fmt]["sha256"]


def test_cb23_receipt_scientific_invariants() -> None:
    root = resolve_repo_root()
    receipts_dir = root / "research" / "cb23_multidimensional_compactification_economics" / "receipts"

    unpooled = json.loads((receipts_dir / "cb23_unpooled_replay_qualification.json").read_text(encoding="utf-8"))
    cex = json.loads((receipts_dir / "cb23_counterexamples_and_witnesses.json").read_text(encoding="utf-8"))
    slices = json.loads((receipts_dir / "cb23_resource_budget_slices.json").read_text(encoding="utf-8"))

    assert unpooled["pooling_prohibited"] is True
    assert unpooled["pooled_aggregate_computed"] is False
    assert unpooled["cross_tier_pooling_guard_verified"] is True
    assert unpooled["sealed_reserves_untouched"] is True
    assert unpooled["total_schema_errors"] == 0
    assert set(unpooled["tiers"].keys()) == set(FROZEN_REPLAY_TIERS)
    assert len(unpooled["tiers"]) == len(FROZEN_REPLAY_TIERS)

    # Never retroactively claim new confirmations on any replay tier
    for tname, tdata in unpooled["tiers"].items():
        assert tdata["all_retrospective_replay"] is True, tname
        assert tdata["any_claims_new_confirmation"] is False, tname
        assert tdata["all_historical_verdicts_preserved"] is True, tname

    # CB21 live replay: only NB43-BF16 clears non-compensatory gates; NB43-NF4 caught for masked slice fail
    assert unpooled["tiers"][TIER_CB21_LIVE]["admissible_candidate_ids"] == ["NB43-BF16"]
    assert unpooled["tiers"][TIER_CB21_LIVE]["qualifications"]["NB43-NF4"]["aggregate_masked_regression"] is True

    # CB22 format repair: NB43-NF4+format_repair wins <= 8 GiB HBM and <= 4 GB MDL slices
    cb22_slices = slices["by_tier"][TIER_CB22_FORMAT_REPAIR]["slices"]
    assert cb22_slices["workstation_8gib_hbm"]["strictly_certified_winners"] == ["NB43-NF4+format_repair"]
    assert cb22_slices["mdl_le_4gb"]["strictly_certified_winners"] == ["NB43-NF4+format_repair"]
    assert cb22_slices["edge_4gib_hbm"]["admissible_candidates"] == []

    # Mechanism-02 live NPU baseline remains HOLD (0/4 admissible); retro ablation claims zero new confirmation
    assert unpooled["tiers"][TIER_MECH02_TIER3_LIVE]["admissible_candidate_ids"] == []
    assert unpooled["tiers"][TIER_MECH02_TIER3_ABLATION]["any_claims_new_confirmation"] is False

    # Mechanism-03 live BLC-21 XDNA2 NPU factorial (10th tier): 5 arms, HOLD (0/5 admissible), simulated review
    mech03_tier = unpooled["tiers"][TIER_MECH03_LIVE_BLC21]
    assert mech03_tier["n_records"] == 5
    assert mech03_tier["admissible_candidate_ids"] == []
    assert mech03_tier["strictly_certified_frontier"] == []
    assert mech03_tier["plausible_nondominated_frontier"] == []
    assert mech03_tier["any_claims_new_confirmation"] is False
    for arm_id, audit_res in mech03_tier["cost_provenance_audits"].items():
        assert audit_res["simulated_review_time_savings_flagged"] is True, arm_id
        assert audit_res["human_review_time_measurement_class"] == "simulated", arm_id
    mech03_zero_vram = slices["by_tier"][TIER_MECH03_LIVE_BLC21]["slices"]["zero_gpu_vram_npu_or_cpu"]
    assert len(mech03_zero_vram["budget_eligible_candidates"]) == 5
    assert mech03_zero_vram["admissible_candidates"] == []

    # Counterexamples & exact witnesses
    assert cex["ce1_compression_masked_regression"]["candidate_qualification"]["admissible"] is False
    assert cex["ce1_compression_masked_regression"]["candidate_qualification"]["aggregate_masked_regression"] is True
    assert cex["ce2_deployment_vs_adaptation"]["deployment_cost_only_comparison"]["relation"] == "CERTIFIED_DOMINATES"
    assert cex["ce2_deployment_vs_adaptation"]["full_5d_comparison"]["relation"] == "CANNOT_DOMINATE"
    assert cex["ce2_deployment_vs_adaptation"]["breakeven"]["breakeven_queries_exact"] == "54000000"
    assert cex["ce2_deployment_vs_adaptation"]["budget_slices"]["zero_adaptation_only"]["admissible_candidates"] == [
        "ce2_frozen_wrapper_baseline"
    ]
    assert cex["ce2_deployment_vs_adaptation"]["budget_slices"]["short_horizon_q10k"]["strictly_certified_winners"] == [
        "ce2_frozen_wrapper_baseline"
    ]
    assert cex["ce2_deployment_vs_adaptation"]["budget_slices"]["long_horizon_q100m"]["strictly_certified_winners"] == [
        "ce2_expensive_adapt_compact"
    ]
    assert cex["ce3_simulated_vs_measured_cost"]["provenance_comparison"]["relation"] == "UNRESOLVED"
    assert (
        cex["ce3_simulated_vs_measured_cost"]["provenance_comparison"]["axis_comparisons"][
            "deployment_cost_vector.human_review_time_s"
        ]["status"]
        == "PROVENANCE_MISMATCH"
    )
    assert (
        "deployment_cost_vector.human_review_time_s"
        in cex["ce3_simulated_vs_measured_cost"]["provenance_comparison"]["provenance_mismatch_axes"]
    )
    for cid, qres in cex["ce4_hard_gate_exclusion"].items():
        assert qres["admissible"] is False, cid

    for wname, wdata in cex["exact_rational_witnesses"].items():
        assert wdata["verified"] is True, wname


def test_cb23_report_and_all_artifacts_scrubbed() -> None:
    root = resolve_repo_root()
    study_dir = root / "research" / "cb23_multidimensional_compactification_economics"
    report_path = study_dir / "REPORT.md"
    assert report_path.is_file(), "REPORT.md missing"
    report_text = report_path.read_text(encoding="utf-8")

    # Commit pins & figures present in REPORT.md
    for pin in ("98967ae6", "1ec0f559", "805f235d", "fd2792d2", "04005a4c"):
        assert pin in report_text, f"Missing commit pin {pin} in REPORT.md"
    for fig_name in (
        "fig1_compression_masked_regression.png",
        "fig2_deployment_vs_adaptation_breakeven.png",
        "fig3_resource_budget_sliced_frontiers.png",
        "fig4_unpooled_evidence_tiers_matrix.png",
    ):
        assert fig_name in report_text, f"Missing figure reference {fig_name} in REPORT.md"

    # Scrub check across all CB23 text artifacts (code, report, json, svg)
    text_suffixes = {".py", ".md", ".json", ".svg"}
    targets: list[Path] = [
        root / "environments" / "compactification_bench" / "compactification_bench" / "cb23_schema.py",
        root / "environments" / "compactification_bench" / "compactification_bench" / "cb23_math.py",
        root / "environments" / "compactification_bench" / "compactification_bench" / "cb23_replay.py",
        root
        / "environments"
        / "compactification_bench"
        / "compactification_bench"
        / "schemas"
        / "cb23_compactification_economics.v1.schema.json",
    ]
    for p in study_dir.rglob("*"):
        if p.is_file() and p.suffix.lower() in text_suffixes:
            targets.append(p)

    for path in targets:
        content = path.read_text(encoding="utf-8-sig")
        for pat in FORBIDDEN_SCRUB_PATTERNS:
            assert pat.search(content) is None, f"Forbidden pattern {pat.pattern!r} matched in {path.name}"

    # Verify live records still validate with zero schema errors
    rep = replay_all_frozen_tiers(root)
    cex = build_cb23_counterexamples()
    for tname in FROZEN_REPLAY_TIERS:
        for rec in rep["tiers"][tname]["records"]:
            assert validate_cb23_record(rec) == []
    for rec in cex["all_records"]:
        assert validate_cb23_record(rec) == []
