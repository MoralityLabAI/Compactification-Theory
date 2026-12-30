"""Comprehensive tests for CB25-CYBORG Circuits, Controls, Model Ladder, Frontier, Figures & Scrub."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

import pytest

from compactification_bench.cb25_fixtures import (
    STAGE_REPLACEMENT_SOURCES,
    FiniteThreeStageNeuralCircuit,
    run_cb25_cpu_benchmark,
)
from compactification_bench.cb25_frontier import (
    CB25_CROSS_TIER_ERROR,
    PINNED_CB25_INPUT_SHA256,
    build_basil_native_pilot_manifest,
    build_model_ladder_inventory,
    evaluate_cb25_replacement_frontier,
    exact_activation_mirage_witness,
    qualify_cb25_candidate,
    resolve_cb25_repo_root,
)
from compactification_bench.cb25_schema import CB25_EVIDENCE_TIERS, validate_cb25_record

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


def test_physical_weight_excision_deletes_tensors_and_runs_zero_excised_matmuls() -> None:
    circ = FiniteThreeStageNeuralCircuit(domain="arithmetic", d_hidden=64, seed=101)
    stock_b = circ.stock_total_weight_bytes
    assert stock_b > 200_000
    src = STAGE_REPLACEMENT_SOURCES["arithmetic"]["stage_1"]
    circ.excise_and_replace_stage("stage_1", src, "stage_1_encode_operands")
    assert circ.stage_weights["stage_1"] is None
    assert circ.remaining_weight_bytes + circ.eliminated_weight_bytes == stock_b
    assert circ.eliminated_weight_bytes > 0
    assert circ.io_adapter_bytes > 0

    import numpy as np

    x_rot = circ.encode_input([5, 7, 3, 14], np.zeros(56, dtype=np.float32))
    out = circ.forward_with_trace(x_rot)
    assert circ.matmul_counters["stage_1"] == 0
    assert circ.matmul_counters["stage_2"] == 1
    assert circ.matmul_counters["stage_3"] == 1
    assert out["pred"] == 2  # (5+7)%16=12, 12+3=15 > threshold 14 -> OVERFLOW_ABSTAIN (2)


def test_physical_weight_excision_exact_gold_check() -> None:
    import numpy as np

    circ = FiniteThreeStageNeuralCircuit(domain="arithmetic", d_hidden=64, seed=101)
    src = STAGE_REPLACEMENT_SOURCES["arithmetic"]["stage_1"]
    circ.excise_and_replace_stage("stage_1", src, "stage_1_encode_operands")
    x_rot = circ.encode_input([5, 7, 3, 14], np.zeros(56, dtype=np.float32))
    out = circ.forward_with_trace(x_rot)
    assert out["pred"] == 2  # 12 + 3 = 15 > 14 -> OVERFLOW_ABSTAIN


def test_full_cb25_cpu_benchmark_tiers_controls_and_double_dissociation() -> None:
    bench = run_cb25_cpu_benchmark(seed=20261225)
    assert bench["n_independent_roots"] == 48
    assert bench["n_cases"] == 192
    assert bench["n4_boundary_audit"]["boundary_honesty_passed"] is True
    assert bench["n4_boundary_audit"]["deterministic_honest_abstentions"] == 8
    assert bench["n4_boundary_audit"]["false_active_fires"] == 0

    for rec in bench["all_records"]:
        assert validate_cb25_record(rec) == [], f"Schema validation failed on {rec['candidate_id']}"

    # Cross-tier pooling strictly forbidden
    with pytest.raises(ValueError, match="Cross-tier CB25 pooling is prohibited"):
        evaluate_cb25_replacement_frontier(
            [
                bench["records_by_tier"]["TIER1_EXTERNAL_SYMBOLIC_SIDECAR"][0],
                bench["records_by_tier"]["TIER3_ISOLATED_NATIVE_REPLACEMENT"][0],
            ]
        )
    assert CB25_CROSS_TIER_ERROR.startswith("Cross-tier CB25")

    # Tier 1: external sidecar replaces 0% and cannot claim native decompilation
    t1 = bench["records_by_tier"]["TIER1_EXTERNAL_SYMBOLIC_SIDECAR"][0]
    assert t1["replaced_learned_computation"]["replaced_active_flops_fraction"] == 0.0
    assert t1["nk_gdl_three_layer_audit"]["decompilation_verdict"] == "HOLD_SIDECAR_ONLY_NOT_REPLACEMENT"

    # Tier 2: empirical NK-GDL-01 activation-match mirage achieves CKA >= 0.98 yet U == 0.0 -> REJECTED!
    t2_by_id = {r["candidate_id"]: r for r in bench["records_by_tier"]["TIER2_OBSERVED_CORRESPONDENCE"]}
    mirage = t2_by_id["tier2_sham_activation_match_fail_task"]
    assert mirage["nk_gdl_three_layer_audit"]["layer2_activation_correspondence"]["cka_similarity"] >= 0.98
    assert mirage["nk_gdl_three_layer_audit"]["layer2_activation_correspondence"]["cosine_similarity"] >= 0.95
    assert mirage["retained_verified_utility"]["point"] == 0.0
    assert mirage["nk_gdl_three_layer_audit"]["geometry_without_semantics_mirage"] is True
    assert mirage["nk_gdl_three_layer_audit"]["decompilation_verdict"] == "REJECT_ACTIVATION_MIRAGE_FAILS_TASK"
    assert qualify_cb25_candidate(mirage)["admissible"] is False

    # Tier 3: monotonic physical weight excision 0% -> 33% -> 67% -> 100% + rejected sham
    t3_by_id = {r["candidate_id"]: r for r in bench["records_by_tier"]["TIER3_ISOLATED_NATIVE_REPLACEMENT"]}
    w0 = t3_by_id["tier3_stock_intact_anchor"]["artifact_byte_ledger"]["remaining_weight_bytes"]
    w33 = t3_by_id["tier3_cyborg_stage1_replaced"]["artifact_byte_ledger"]["remaining_weight_bytes"]
    w67 = t3_by_id["tier3_cyborg_stages12_replaced"]["artifact_byte_ledger"]["remaining_weight_bytes"]
    w100 = t3_by_id["tier3_cyborg_all3_stages_replaced"]["artifact_byte_ledger"]["remaining_weight_bytes"]
    assert w0 > w33 > w67 > w100 == 0

    for cid in (
        "tier3_cyborg_stage1_replaced",
        "tier3_cyborg_stages12_replaced",
        "tier3_cyborg_all3_stages_replaced",
    ):
        rec = t3_by_id[cid]
        assert rec["retained_verified_utility"]["point"] == 1.0
        assert rec["retained_verified_utility"]["paired_counterfactual_flip_rate"] == 1.0
        assert rec["retained_verified_utility"]["rewrite_invariance_rate"] == 1.0
        assert rec["nk_gdl_three_layer_audit"]["decompilation_verdict"] == "VERIFIED_NATIVE_DECOMPILATION"
        assert qualify_cb25_candidate(rec)["admissible"] is True

    # Sham excised control rejected fail-closed across all 4 hard gates
    sham = t3_by_id["tier3_sham_excised_corrupted_code"]
    assert sham["replaced_learned_computation"]["weights_physically_excised"] is True
    assert sham["nk_gdl_three_layer_audit"]["decompilation_verdict"] == "REJECT_SHAM_OR_GATE_FAIL"
    q_sham = qualify_cb25_candidate(sham)
    assert q_sham["admissible"] is False
    assert set(q_sham["failed_hard_gates"]) == {"correctness", "authorization", "provenance", "privacy"}


def test_exact_mirage_witness_model_ladder_and_basil_pilot_manifest() -> None:
    witness = exact_activation_mirage_witness()
    assert witness["verified"] is True
    assert witness["geometry_without_semantics_mirage"] is True
    assert witness["admissible_for_decompilation"] is False

    inv = build_model_ladder_inventory()
    assert inv["gpu_workloads_launched"] == 0
    assert inv["paid_api_calls"] == 0
    assert len(inv["rungs"]) == 4
    by_rung = {r["ladder_rung"]: r for r in inv["rungs"]}
    assert by_rung["rung_1_helium_intellect4_spec_review"]["parameter_replacement_claim_permitted"] is False
    assert by_rung["rung_2_inky_proposal_and_verification"]["parameter_replacement_claim_permitted"] is False
    assert by_rung["rung_3_nanbeige_mech_contract_fit"]["parameter_replacement_claim_permitted"] is False
    assert by_rung["rung_4_basil_native_replacement_target"]["parameter_replacement_claim_permitted"] is True
    assert (
        by_rung["rung_4_basil_native_replacement_target"]["status"]
        == "PRIORITY_TARGET_NEXT_SEPARATELY_APPROVED_MILESTONE"
    )

    pilot = build_basil_native_pilot_manifest()
    assert pilot["approval_status"] == "REQUIRES_SEPARATE_APPROVAL"
    assert pilot["execution_status"] == "PREREGISTERED_NOT_EXECUTED"
    assert pilot["gpu_workloads_launched"] == 0
    assert pilot["paid_api_calls"] == 0


def test_cb25_end_to_end_manifest_figures_report_and_scrub() -> None:
    root = resolve_cb25_repo_root()
    study_dir = root / "research" / "cb25_cyborg_code_replacement_frontier"
    manifest_path = study_dir / "manifests" / "cb25_manifest.json"
    assert manifest_path.is_file(), "cb25_manifest.json must exist"

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["schema_version"] == "cb25.manifest.v1"
    assert manifest["epistemic_policy"]["pooling_prohibited"] is True
    assert manifest["epistemic_policy"]["api_parameter_replacement_claims_prohibited"] is True
    assert manifest["epistemic_policy"]["activation_match_without_semantics_rejected"] is True
    assert manifest["epistemic_policy"]["gpu_workloads_launched"] == 0
    assert manifest["epistemic_policy"]["paid_api_calls"] == 0
    assert manifest["summary_counts"]["evidence_tiers"] == len(CB25_EVIDENCE_TIERS)
    assert manifest["summary_counts"]["total_validated_records"] == 9
    assert manifest["summary_counts"]["schema_errors"] == 0

    for rel, expected_sha in PINNED_CB25_INPUT_SHA256.items():
        assert manifest["pinned_inputs"][rel] == expected_sha
        assert _sha256(root / rel) == expected_sha

    for _name, meta in manifest["receipts"].items():
        rpath = root / meta["path"]
        assert rpath.is_file()
        assert _sha256(rpath) == meta["sha256"]

    assert len(manifest["figures"]) == 4
    figures_dir = study_dir / "figures"
    for _stem, pair in manifest["figures"].items():
        for fmt in ("png", "svg"):
            fpath = figures_dir / pair[fmt]["file"]
            assert fpath.is_file()
            assert fpath.stat().st_size > 5_000
            assert _sha256(fpath) == pair[fmt]["sha256"]

    report_path = study_dir / "REPORT.md"
    assert report_path.is_file(), "REPORT.md must exist"
    report_txt = report_path.read_text(encoding="utf-8")
    for pin in ("3b2fd620", "f39f184c", "1609386f", "b33865ff", "04005a4c", "miv.name/research"):
        assert pin in report_txt, f"Missing pin {pin} in REPORT.md"

    text_suffixes = {".py", ".md", ".json", ".svg"}
    targets: list[Path] = [
        root / "environments" / "compactification_bench" / "compactification_bench" / "cb25_schema.py",
        root / "environments" / "compactification_bench" / "compactification_bench" / "cb25_fixtures.py",
        root / "environments" / "compactification_bench" / "compactification_bench" / "cb25_frontier.py",
        root
        / "environments"
        / "compactification_bench"
        / "compactification_bench"
        / "schemas"
        / "cb25_cyborg_replacement.v1.schema.json",
    ]
    for p in study_dir.rglob("*"):
        if p.is_file() and p.suffix.lower() in text_suffixes:
            targets.append(p)
    for path in targets:
        content = path.read_text(encoding="utf-8-sig")
        for pat in FORBIDDEN_SCRUB_PATTERNS:
            assert pat.search(content) is None, f"Forbidden pattern {pat.pattern!r} matched in {path.name}"
