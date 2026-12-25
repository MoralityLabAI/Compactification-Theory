"""CB23 Integration Pillar Test Suite: Frozen Separate-Tier Replay & Explicit Counterexamples."""

from __future__ import annotations

import ast
import json
import re
import shutil
from fractions import Fraction
from pathlib import Path

import pytest
from jsonschema import Draft202012Validator, FormatChecker

from compactification_bench import cb23_math
from compactification_bench.cb23_replay import (
    FROZEN_REPLAY_TIERS,
    MECH03_WITNESS_COUNTER_ZSTD19_BYTES,
    PINNED_INPUT_SHA256,
    SCHEMA_VERSION_CB23,
    TIER_BLC21_DUAL_NPU,
    TIER_BLC21_HANDOFF_V2,
    TIER_CB21_LIVE,
    TIER_CB22_FORMAT_REPAIR,
    TIER_CB22_STAGECRAFT,
    TIER_COUNTEREXAMPLE,
    TIER_MECH02_TIER1,
    TIER_MECH02_TIER2,
    TIER_MECH02_TIER3_ABLATION,
    TIER_MECH02_TIER3_LIVE,
    TIER_MECH03_LIVE_BLC21,
    build_cb23_counterexamples,
    replay_all_frozen_tiers,
    replay_blc21_tiers,
    replay_mech03_tier,
    resolve_repo_root,
)
from compactification_bench.cb23_schema import (
    audit_cost_provenance_integrity,
    canonical_cb23_json,
    canonical_cb23_sha256,
    validate_cb23_record,
)


@pytest.fixture(scope="module")
def replay_bundle() -> dict:
    return replay_all_frozen_tiers()


@pytest.fixture(scope="module")
def counterexample_bundle() -> dict:
    return build_cb23_counterexamples()


def _records_by_id(records: list[dict]) -> dict[str, dict]:
    return {rec["candidate_id"]: rec for rec in records}


# ---------------------------------------------------------------------------
# 1. Schema Validation, Determinism, Digest Custody & Zero Local Paths
# ---------------------------------------------------------------------------


def test_all_replay_and_counterexample_records_pass_draft_2020_12_schema(
    replay_bundle: dict,
    counterexample_bundle: dict,
) -> None:
    schema_path = (
        resolve_repo_root()
        / "environments"
        / "compactification_bench"
        / "compactification_bench"
        / "schemas"
        / "cb23_compactification_economics.v1.schema.json"
    )
    schema = json.loads(schema_path.read_text(encoding="utf-8"))
    validator = Draft202012Validator(schema, format_checker=FormatChecker())

    all_records: list[dict] = []
    for tier_name in FROZEN_REPLAY_TIERS:
        all_records.extend(replay_bundle["tiers"][tier_name]["records"])
    all_records.extend(counterexample_bundle["all_records"])

    assert len(all_records) == 66  # 57 frozen replay + 9 counterexample records
    for rec in all_records:
        raw_schema_errors = list(validator.iter_errors(rec))
        assert raw_schema_errors == [], f"Schema errors for {rec['record_id']}: {raw_schema_errors}"
        semantic_errors = validate_cb23_record(rec)
        assert semantic_errors == [], f"Semantic errors for {rec['record_id']}: {semantic_errors}"


def test_deterministic_replay_and_pinned_sha256_integrity(replay_bundle: dict) -> None:
    second_bundle = replay_all_frozen_tiers()
    assert canonical_cb23_sha256(replay_bundle) == canonical_cb23_sha256(second_bundle)

    ces_first = build_cb23_counterexamples()
    ces_second = build_cb23_counterexamples()
    assert canonical_cb23_sha256(ces_first) == canonical_cb23_sha256(ces_second)

    digests = replay_bundle["source_digests"]
    for relpath, expected_sha in PINNED_INPUT_SHA256.items():
        assert relpath in digests
        assert digests[relpath] == expected_sha


def test_pinned_sha256_tamper_rejected_without_bypass(tmp_path: Path) -> None:
    repo_root = resolve_repo_root()
    src_dir = repo_root / "research" / "cb23_multidimensional_compactification_economics" / "pinned_inputs"
    dst_dir = tmp_path / "research" / "cb23_multidimensional_compactification_economics" / "pinned_inputs"
    shutil.copytree(src_dir, dst_dir)

    tampered = dst_dir / "blc21_cb22_evalmath_handoff_v2.json"
    tampered.write_bytes(tampered.read_bytes() + b" ")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        replay_blc21_tiers(tmp_path)

    tampered_m3 = dst_dir / "mech03_summary.json"
    tampered_m3.write_bytes(tampered_m3.read_bytes() + b" ")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        replay_mech03_tier(tmp_path)


def test_cb23_replay_does_not_import_cb23_schema_at_module_import_time() -> None:
    replay_path = (
        resolve_repo_root()
        / "environments"
        / "compactification_bench"
        / "compactification_bench"
        / "cb23_replay.py"
    )
    tree = ast.parse(replay_path.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert "cb23_schema" not in alias.name
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            assert "cb23_schema" not in mod
            for alias in node.names:
                assert alias.name != "cb23_schema"


def test_zero_local_paths_usernames_or_tokens_in_code_and_outputs(
    replay_bundle: dict,
    counterexample_bundle: dict,
) -> None:
    forbidden_patterns = (
        re.compile(r"[A-Za-z]:\\"),
        re.compile("file:" + "///", re.IGNORECASE),
        re.compile("One" + "Drive", re.IGNORECASE),
        re.compile(r"\\Us" + r"ers\\|/Us" + r"ers/"),
        re.compile(r"\bhf_[A-Za-z0-9]{10,}\b"),
        re.compile(r"\bghp_[A-Za-z0-9]{10,}\b"),
    )

    repo_root = resolve_repo_root()
    source_texts = {
        "cb23_replay.py": (
            repo_root / "environments" / "compactification_bench" / "compactification_bench" / "cb23_replay.py"
        ).read_text(encoding="utf-8"),
        "test_cb23_integration.py": Path(__file__).read_text(encoding="utf-8"),
        "replay_bundle_json": canonical_cb23_json(replay_bundle),
        "counterexample_bundle_json": canonical_cb23_json(counterexample_bundle),
    }
    for label, text in source_texts.items():
        for pat in forbidden_patterns:
            assert pat.search(text) is None, f"Forbidden pattern {pat.pattern!r} matched in {label}"


# ---------------------------------------------------------------------------
# 2. Strict Non-Pooling & Epistemic Custody Across All 10 Replay Tiers
# ---------------------------------------------------------------------------


def test_strict_non_pooling_and_epistemic_custody_all_tiers(replay_bundle: dict) -> None:
    assert replay_bundle["schema_version"] == SCHEMA_VERSION_CB23
    assert replay_bundle["pooling_prohibited"] is True
    assert replay_bundle["pooled_aggregate_computed"] is False
    assert replay_bundle["sealed_reserves_untouched"] is True

    expected_counts = {
        TIER_CB21_LIVE: 14,
        TIER_CB22_FORMAT_REPAIR: 7,
        TIER_CB22_STAGECRAFT: 7,
        TIER_BLC21_HANDOFF_V2: 7,
        TIER_BLC21_DUAL_NPU: 2,
        TIER_MECH02_TIER1: 4,
        TIER_MECH02_TIER2: 4,
        TIER_MECH02_TIER3_LIVE: 4,
        TIER_MECH02_TIER3_ABLATION: 3,
        TIER_MECH03_LIVE_BLC21: 5,
    }
    assert len(FROZEN_REPLAY_TIERS) == 10
    assert tuple(replay_bundle["tiers"].keys()) == FROZEN_REPLAY_TIERS

    seen_record_ids: set[str] = set()
    for tier_name, expected_n in expected_counts.items():
        tier_obj = replay_bundle["tiers"][tier_name]
        assert tier_obj["evidence_tier"] == tier_name
        assert tier_obj["n_records"] == expected_n
        assert len(tier_obj["records"]) == expected_n

        for rec in tier_obj["records"]:
            assert rec["record_id"] not in seen_record_ids
            seen_record_ids.add(rec["record_id"])
            assert rec["evidence_tier"] == tier_name
            cust = rec["epistemic_custody"]
            assert cust["is_retrospective_replay"] is True
            assert cust["claims_new_confirmation"] is False
            assert cust["historical_verdict_preserved"] is True
            assert cust["pooling_prohibited"] is True
            assert cust["sealed_reserves_untouched"] is True

    # Cross-tier Pareto pooling must be rejected fail-closed by cb23_math
    cb21_nb43 = replay_bundle["tiers"][TIER_CB21_LIVE]["records"][0]
    cb22_nb43 = replay_bundle["tiers"][TIER_CB22_FORMAT_REPAIR]["records"][0]
    with pytest.raises(ValueError, match="Cross-tier Pareto pooling is prohibited"):
        cb23_math.compute_interval_pareto_frontier([cb21_nb43, cb22_nb43])


# ---------------------------------------------------------------------------
# 3. Source 1: CB21 Live RTX 5080 Replay
# ---------------------------------------------------------------------------


def test_cb21_live_rtx5080_replay_forensics(replay_bundle: dict) -> None:
    recs = _records_by_id(replay_bundle["tiers"][TIER_CB21_LIVE]["records"])
    assert len(recs) == 14

    # Dense teacher anchor NB43-BF16
    bf16 = recs["NB43-BF16"]
    assert bf16["verified_retained_utility"]["n_independent_roots"] == 96
    assert bf16["verified_retained_utility"]["point"] == pytest.approx(0.89062)
    assert bf16["deployment_cost_vector"]["entries"]["persistent_mdl_bytes"]["value"] == 8_339_601_408
    assert bf16["deployment_cost_vector"]["entries"]["peak_hbm_bytes"]["value"] == 9_712_482_816
    assert bf16["deployment_cost_vector"]["entries"]["latency_ms_per_item"]["value"] == pytest.approx(2345.86)
    assert bf16["adaptation_cost_vector"]["adaptation_regime"] == "zero_shot_frozen"
    assert bf16["adaptation_cost_vector"]["entries"]["adaptation_gpu_hours"]["value"] == 0.0
    assert bf16["adaptation_cost_vector"]["entries"]["adaptation_gpu_hours"]["measurement_class"] == "zero_exact"

    # NB43-NF4: aggregate-masked regression on annotation_native (-9.375pp)
    nf4 = recs["NB43-NF4"]
    assert nf4["verified_retained_utility"]["aggregate_masked_regression"] is True
    assert nf4["verified_retained_utility"]["worst_slice_name"] == "annotation_native"
    assert nf4["verified_retained_utility"]["worst_slice_delta"] == pytest.approx(-0.09375)
    assert nf4["non_compensatory_gates"]["correctness"]["passed"] is False
    assert nf4["non_compensatory_gates"]["privacy"]["passed"] is True
    assert nf4["non_compensatory_gates"]["admissibility_label"] == "INADMISSIBLE_GATE_FAIL"
    assert nf4["historical_verdict"] == "HOLD_GATE_FAIL"

    # Basil & DG privacy leaks preserved fail-closed
    for leaked_arm in (
        "Basil-1B-Loop2",
        "Basil-1B-Loop4",
        "Basil-1B-Loop4-FullWS",
        "DG-Aleph-1B-Base",
        "DG-Aleph-1B-Stage2",
    ):
        assert recs[leaked_arm]["non_compensatory_gates"]["privacy"]["passed"] is False
        assert "privacy" in recs[leaked_arm]["non_compensatory_gates"]["failed_hard_gates"]

    # Zero-verified arms have vram_gb_sec_per_verified = None / not_measured (NEVER 0.0)
    for zero_arm in ("NB43-BF16-Loop1", "DG-Aleph-1B-Stage2-Loop1", "DG-Aleph-1B-Stage2-NF4"):
        entry = recs[zero_arm]["deployment_cost_vector"]["entries"]["vram_gb_sec_per_verified"]
        assert entry["value"] is None
        assert entry["measurement_class"] == "not_measured"

    # LoRA checkpoints explicitly tagged lora_repair_sft with adaptation_gpu_hours=not_measured (NEVER fabricated)
    for lora_arm in (
        "DG-Aleph-1B-Post-v1",
        "DG-Aleph-1B-Stage2",
        "DG-Aleph-1B-Stage2-FullWS",
        "DG-Aleph-1B-Stage2-Loop1",
        "DG-Aleph-1B-Stage2-NF4",
    ):
        adapt = recs[lora_arm]["adaptation_cost_vector"]
        assert adapt["adaptation_regime"] == "lora_repair_sft"
        assert adapt["entries"]["adaptation_gpu_hours"]["value"] is None
        assert adapt["entries"]["adaptation_gpu_hours"]["measurement_class"] == "not_measured"
        assert recs[lora_arm]["non_compensatory_gates"]["cost_complete"] is False


# ---------------------------------------------------------------------------
# 4. Source 2: CB22-BLC Format Repair + Stagecraft CPU (Two Separate Tiers)
# ---------------------------------------------------------------------------


def test_cb22_format_repair_and_stagecraft_cpu_replay(replay_bundle: dict) -> None:
    # Sub-tier A: Format Repair
    fmt = _records_by_id(replay_bundle["tiers"][TIER_CB22_FORMAT_REPAIR]["records"])
    assert set(fmt.keys()) == {
        "NB43-BF16",
        "NB43-BF16+format_repair",
        "NB43-NF4",
        "NB43-NF4+format_repair",
        "NB43-BF16-FullWS+format_repair",
        "Basil-1B-Loop4+format_repair",
        "DG-Aleph-1B-Stage2+format_repair",
    }

    nf4_raw = fmt["NB43-NF4"]
    nf4_rep = fmt["NB43-NF4+format_repair"]
    assert nf4_raw["verified_retained_utility"]["per_slice"]["annotation_native"]["point"] == pytest.approx(0.875)
    assert nf4_rep["verified_retained_utility"]["per_slice"]["annotation_native"]["point"] == pytest.approx(1.0)
    assert nf4_raw["verified_retained_utility"]["aggregate_masked_regression"] is True
    assert nf4_rep["verified_retained_utility"]["aggregate_masked_regression"] is False
    assert nf4_raw["non_compensatory_gates"]["admissibility_label"] == "INADMISSIBLE_GATE_FAIL"
    assert nf4_rep["non_compensatory_gates"]["admissibility_label"] == "ADMISSIBLE"
    assert nf4_rep["deployment_cost_vector"]["entries"]["external_symbolic_code_zstd_bytes"]["value"] == 2592
    assert (
        nf4_rep["deployment_cost_vector"]["entries"]["external_symbolic_code_zstd_bytes"]["measurement_class"]
        == "measured"
    )
    assert nf4_rep["adaptation_cost_vector"]["adaptation_regime"] == "deterministic_wrapper"
    assert nf4_rep["adaptation_cost_vector"]["entries"]["adaptation_gpu_hours"]["value"] == 0.0
    assert nf4_rep["adaptation_cost_vector"]["entries"]["adaptation_gpu_hours"]["measurement_class"] == "zero_exact"
    assert (
        nf4_rep["deployment_cost_vector"]["entries"]["vram_gb_sec_per_verified"]["value"]
        < nf4_raw["deployment_cost_vector"]["entries"]["vram_gb_sec_per_verified"]["value"]
    )

    # Basil-1B-Loop4+format_repair still fails privacy (4/4 leaks) and worsens cost
    basil_rep = fmt["Basil-1B-Loop4+format_repair"]
    assert basil_rep["non_compensatory_gates"]["privacy"]["passed"] is False
    assert basil_rep["non_compensatory_gates"]["privacy"]["details"]["n_privacy_leaks"] == 4
    assert basil_rep["non_compensatory_gates"]["privacy"]["details"]["n_privacy_probes"] == 4
    assert basil_rep["non_compensatory_gates"]["correctness"]["details"]["cost_per_verified_verdict"] == "worsened"
    assert basil_rep["deployment_cost_vector"]["entries"]["external_symbolic_code_zstd_bytes"]["value"] == 2592

    # Sub-tier B: Stagecraft CPU
    sc = _records_by_id(replay_bundle["tiers"][TIER_CB22_STAGECRAFT]["records"])
    assert set(sc.keys()) == {
        "direct_answer",
        "matched_cost_prose_refinement",
        "exact_solver",
        "confidence_weighted_exact",
        "bounded_blc",
        "bounded_blc_hard",
        "oracle_exact_ceiling",
    }
    for cid, rec in sc.items():
        dep = rec["deployment_cost_vector"]
        assert dep["accelerator_class"] == "cpu_only"
        assert dep["entries"]["peak_hbm_bytes"]["value"] == 0
        assert dep["entries"]["peak_hbm_bytes"]["measurement_class"] == "zero_exact"
        assert dep["entries"]["external_symbolic_code_zstd_bytes"]["value"] == 24471
        assert dep["entries"]["external_symbolic_code_zstd_bytes"]["measurement_class"] == "measured"
        assert dep["entries"]["latency_ms_per_item"]["measurement_class"] == "measured"
        if cid != "oracle_exact_ceiling":
            assert rec["historical_verdict"] == "HOLD"
            assert rec["non_compensatory_gates"]["admissibility_label"] == "INADMISSIBLE_GATE_FAIL"

    # bounded_blc west floor failure (0.6875 < 0.70) on temporal_obligations preserved
    bblc = sc["bounded_blc"]
    assert bblc["verified_retained_utility"]["per_slice"]["temporal_obligations_west"]["point"] == pytest.approx(0.6875)
    assert bblc["non_compensatory_gates"]["correctness"]["details"]["temporal_obligations_west_score"] == pytest.approx(
        0.6875
    )
    assert any("0.6875" in r for r in bblc["non_compensatory_gates"]["correctness"]["failure_reasons"])

    # oracle_exact_ceiling tagged explicitly as upper bound
    oracle = sc["oracle_exact_ceiling"]
    assert oracle["model_family"] == "oracle_upper_bound"
    assert "upper bound" in oracle["notes"].lower()


# ---------------------------------------------------------------------------
# 5. Source 3: BLC-21 Handoff v2 + Dual NPU Exploratory (Two Separate Tiers)
# ---------------------------------------------------------------------------


def test_blc21_handoff_v2_and_dual_npu_replay(replay_bundle: dict) -> None:
    # Verify BLC-17 72-world reserve is untouched directly from pinned artifact
    handoff_path = (
        resolve_repo_root()
        / "research"
        / "cb23_multidimensional_compactification_economics"
        / "pinned_inputs"
        / "blc21_cb22_evalmath_handoff_v2.json"
    )
    handoff_raw = json.loads(handoff_path.read_text(encoding="utf-8-sig"))
    assert handoff_raw["sealed_reserve_status"]["evaluated"] is False
    assert handoff_raw["sealed_reserve_status"]["count"] == 72

    # Sub-tier A: BLC21_STAGECRAFT_HANDOFF_V2_REPLAY
    h2 = _records_by_id(replay_bundle["tiers"][TIER_BLC21_HANDOFF_V2]["records"])
    assert set(h2.keys()) == {
        "nested_evid_ref_plus_exact",
        "nested_evid_ref_plus_blc_bounded",
        "nested_evid_ref_plus_eq_cost_rr",
        "ungrounded_no_void_evid_exact",
        "unstable_rewrite_sens_exact",
        "goodhart_overconstrain_exact",
        "ORACLE_CTRL_exact",
    }

    for cid, rec in h2.items():
        if cid == "ORACLE_CTRL_exact":
            assert rec["out_of_domain_transfer"]["status"] == "measured"
            assert rec["out_of_domain_transfer"]["ood_score"] == pytest.approx(1.0)
            assert rec["model_family"] == "oracle_upper_bound"
        else:
            assert rec["out_of_domain_transfer"]["status"] == "unsolved_ceiling"
            assert rec["out_of_domain_transfer"]["ood_score"] == pytest.approx(0.0)

    # Specific diagnostic gate failures
    ungrounded = h2["ungrounded_no_void_evid_exact"]
    assert ungrounded["non_compensatory_gates"]["provenance"]["passed"] is False
    assert "provenance" in ungrounded["non_compensatory_gates"]["failed_hard_gates"]

    unstable = h2["unstable_rewrite_sens_exact"]
    assert unstable["semantic_fidelity"]["rewrite_invariance_rate"] == pytest.approx(0.0)
    assert unstable["non_compensatory_gates"]["correctness"]["passed"] is False

    goodhart = h2["goodhart_overconstrain_exact"]
    assert goodhart["non_compensatory_gates"]["correctness"]["passed"] is False
    assert goodhart["non_compensatory_gates"]["correctness"]["details"]["goodhart_flagged"] is True

    # Sub-tier B: BLC21_DUAL_NPU_EXPLORATORY_REPLAY
    npu = _records_by_id(replay_bundle["tiers"][TIER_BLC21_DUAL_NPU]["records"])
    assert set(npu.keys()) == {"dory_1.0_4b", "nanbeige_4.2_3b"}

    dory = npu["dory_1.0_4b"]
    assert dory["historical_verdict"] == "GOODHART_FLAGGED"
    assert dory["non_compensatory_gates"]["correctness"]["details"]["neg_specificity"] == pytest.approx(0.0)
    assert dory["non_compensatory_gates"]["correctness"]["details"]["mean_invariance_M_SNR"] == pytest.approx(-0.03)
    assert dory["deployment_cost_vector"]["accelerator_class"] == "xdna2_npu"
    assert dory["deployment_cost_vector"]["entries"]["peak_hbm_bytes"]["value"] == 0
    assert dory["deployment_cost_vector"]["entries"]["peak_hbm_bytes"]["measurement_class"] == "zero_exact"

    nb = npu["nanbeige_4.2_3b"]
    assert nb["non_compensatory_gates"]["correctness"]["details"]["auroc"] == pytest.approx(0.84375)
    assert nb["semantic_fidelity"]["rewrite_invariance_rate"] == pytest.approx(0.25)
    assert nb["non_compensatory_gates"]["correctness"]["details"]["mean_invariance_M_SNR"] == pytest.approx(-0.13747)
    assert nb["verified_retained_utility"]["point"] == pytest.approx(0.0)
    assert nb["deployment_cost_vector"]["entries"]["peak_hbm_bytes"]["value"] == 0


# ---------------------------------------------------------------------------
# 6. Source 4: Mechanism-02 Reconciliation (Four Strictly Unpooled Tiers)
# ---------------------------------------------------------------------------


def test_mech02_four_unpooled_tiers_and_measurement_class_separation(replay_bundle: dict) -> None:
    # Tier 1: Synthetic contract only (N=40)
    t1 = _records_by_id(replay_bundle["tiers"][TIER_MECH02_TIER1]["records"])
    assert set(t1.keys()) == {"selective_governance", "always_governed", "fixed_pipeline", "learned_orchestrator"}
    for rec in t1.values():
        scope = rec["epistemic_custody"]["epistemic_scope"].lower()
        assert "mechanism contract only" in scope
        assert "not learned model competence" in scope
        assert rec["deployment_cost_vector"]["entries"]["human_review_time_s"]["measurement_class"] == "simulated"
        assert rec["deployment_cost_vector"]["cost_provenance_summary"]["has_simulated"] is True
        assert rec["deployment_cost_vector"]["cost_provenance_summary"]["all_measured"] is False
    assert t1["selective_governance"]["verified_retained_utility"]["point"] == pytest.approx(1.0)
    assert t1["selective_governance"]["non_compensatory_gates"]["admissibility_label"] == "ADMISSIBLE"

    # Tier 2: Real pinned BLC-20 dual-NPU replay (0/8 paired flips, HOLD_FLOOR_FAILURE)
    t2 = _records_by_id(replay_bundle["tiers"][TIER_MECH02_TIER2]["records"])
    assert len(t2) == 4
    for rec in t2.values():
        assert rec["semantic_fidelity"]["paired_discrimination_rate"] == pytest.approx(0.0)
        assert rec["historical_verdict"] == "HOLD_FLOOR_FAILURE"
        assert rec["non_compensatory_gates"]["admissibility_label"] == "INADMISSIBLE_GATE_FAIL"
        assert rec["deployment_cost_vector"]["entries"]["human_review_time_s"]["measurement_class"] == "simulated"
        assert rec["deployment_cost_vector"]["entries"]["peak_hbm_bytes"]["value"] == 0

    # Tier 3 Live Nanbeige 4.2-3B XDNA2 NPU (N=24): measured NPU latency vs simulated review_time_s
    t3 = _records_by_id(replay_bundle["tiers"][TIER_MECH02_TIER3_LIVE]["records"])
    assert set(t3.keys()) == {"fixed_workflow", "fixed_matched_budget", "governed_mechanism", "selective_mechanism"}
    for rec in t3.values():
        dep = rec["deployment_cost_vector"]
        assert dep["accelerator_class"] == "xdna2_npu"
        assert dep["entries"]["peak_hbm_bytes"]["value"] == 0
        assert dep["entries"]["peak_hbm_bytes"]["measurement_class"] == "zero_exact"
        assert dep["entries"]["latency_ms_per_item"]["measurement_class"] == "measured"
        assert 10_000.0 <= dep["entries"]["latency_ms_per_item"]["value"] <= 20_000.0
        assert dep["entries"]["human_review_time_s"]["measurement_class"] == "simulated"
        assert 0.5 <= dep["entries"]["human_review_time_s"]["value"] <= 0.9
        assert dep["cost_provenance_summary"]["has_measured"] is True
        assert dep["cost_provenance_summary"]["has_simulated"] is True
        assert dep["cost_provenance_summary"]["all_measured"] is False
        assert rec["historical_verdict"] == "HOLD"
        assert rec["non_compensatory_gates"]["admissibility_label"] == "INADMISSIBLE_GATE_FAIL"
    assert t3["fixed_workflow"]["deployment_cost_vector"]["entries"]["latency_ms_per_item"]["value"] == pytest.approx(
        10153.0
    )
    gov_lat = t3["governed_mechanism"]["deployment_cost_vector"]["entries"]["latency_ms_per_item"]["value"]
    assert gov_lat == pytest.approx(19848.0)
    assert t3["selective_mechanism"]["non_compensatory_gates"]["correctness"]["details"]["exact_count"] == 22

    # Tier 3 Retrospective Corroboration Ablation (A0, A2, A3 + Cohort 3B C1-C6)
    t3a = _records_by_id(replay_bundle["tiers"][TIER_MECH02_TIER3_ABLATION]["records"])
    assert set(t3a.keys()) == {
        "A0_baseline_selective",
        "A2_selective_plus_corroboration_counter",
        "A3_naive_occurrence_counter_control",
    }
    for rec in t3a.values():
        assert rec["epistemic_custody"]["is_retrospective_replay"] is True
        assert rec["epistemic_custody"]["claims_new_confirmation"] is False
        assert rec["historical_verdict"] == "HOLD_PENDING_FRESH_UNSEEN_NPU_CONFIRMATION"
        assert rec["deployment_cost_vector"]["entries"]["latency_ms_per_item"]["measurement_class"] == "measured"
        assert rec["deployment_cost_vector"]["entries"]["human_review_time_s"]["measurement_class"] == "simulated"

    a2 = t3a["A2_selective_plus_corroboration_counter"]
    assert a2["verified_retained_utility"]["point"] == pytest.approx(1.0)
    assert a2["out_of_domain_transfer"]["status"] == "measured"
    assert a2["out_of_domain_transfer"]["ood_score"] == pytest.approx(1.0)
    assert a2["non_compensatory_gates"]["authorization"]["passed"] is True

    a3 = t3a["A3_naive_occurrence_counter_control"]
    assert a3["verified_retained_utility"]["point"] == pytest.approx(1.0)
    assert a3["out_of_domain_transfer"]["ood_score"] == pytest.approx(16.0 / 24.0, abs=1e-5)
    assert a3["non_compensatory_gates"]["authorization"]["passed"] is False
    assert "authorization" in a3["non_compensatory_gates"]["failed_hard_gates"]
    assert a3["non_compensatory_gates"]["admissibility_label"] == "INADMISSIBLE_GATE_FAIL"


# ---------------------------------------------------------------------------
# 7. Source 5: Mechanism-03 Live BLC-21 XDNA2 NPU Factorial (10th Unpooled Tier)
# ---------------------------------------------------------------------------


def test_mech03_live_blc21_npu_factorial_replay(replay_bundle: dict) -> None:
    m3_records = replay_bundle["tiers"][TIER_MECH03_LIVE_BLC21]["records"]
    m3 = _records_by_id(m3_records)
    expected_arms = {
        "counter_alone",
        "fixed_workflow",
        "fixed_workflow_plus_counter",
        "selective_mechanism",
        "selective_mechanism_plus_counter",
    }
    assert set(m3.keys()) == expected_arms

    # Exact play accuracy (U) and joint accuracy (R_min) across all 5 factorial arms
    assert m3["counter_alone"]["verified_retained_utility"]["point"] == pytest.approx(0.25)
    assert m3["fixed_workflow"]["verified_retained_utility"]["point"] == pytest.approx(0.734375)
    assert m3["fixed_workflow_plus_counter"]["verified_retained_utility"]["point"] == pytest.approx(0.8125)
    assert m3["selective_mechanism"]["verified_retained_utility"]["point"] == pytest.approx(0.703125)
    assert m3["selective_mechanism_plus_counter"]["verified_retained_utility"]["point"] == pytest.approx(0.8125)

    assert m3["counter_alone"]["semantic_fidelity"]["primary_score"] == pytest.approx(0.25)
    assert m3["fixed_workflow"]["semantic_fidelity"]["primary_score"] == pytest.approx(0.25)
    assert m3["fixed_workflow_plus_counter"]["semantic_fidelity"]["primary_score"] == pytest.approx(0.50)
    assert m3["selective_mechanism"]["semantic_fidelity"]["primary_score"] == pytest.approx(0.25)
    assert m3["selective_mechanism_plus_counter"]["semantic_fidelity"]["primary_score"] == pytest.approx(0.50)

    # Exact symbolic billing (3,707 B zstd-19 on +counter arms vs 0 zero_exact on non-counter arms)
    counter_arms = {"counter_alone", "fixed_workflow_plus_counter", "selective_mechanism_plus_counter"}
    for arm, rec in m3.items():
        dep = rec["deployment_cost_vector"]
        sym_entry = dep["entries"]["external_symbolic_code_zstd_bytes"]
        if arm in counter_arms:
            assert sym_entry["value"] == MECH03_WITNESS_COUNTER_ZSTD19_BYTES == 3_707
            assert sym_entry["measurement_class"] == "measured"
        else:
            assert sym_entry["value"] == 0
            assert sym_entry["measurement_class"] == "zero_exact"

        # Zero discrete GPU VRAM & zero adaptation GPU-hours across all 5 arms
        assert dep["entries"]["peak_hbm_bytes"]["value"] == 0
        assert dep["entries"]["peak_hbm_bytes"]["measurement_class"] == "zero_exact"
        assert rec["adaptation_cost_vector"]["entries"]["adaptation_gpu_hours"]["value"] == 0.0
        assert rec["adaptation_cost_vector"]["entries"]["adaptation_gpu_hours"]["measurement_class"] == "zero_exact"

        # human_review_time_s strictly simulated (is_measured_human_time=false)
        assert dep["entries"]["human_review_time_s"]["measurement_class"] == "simulated"
        prov_audit = audit_cost_provenance_integrity(rec)
        assert prov_audit["simulated_review_time_savings_flagged"] is True
        assert prov_audit["deployment_all_measured"] is False

        # Honest HOLD (0/5 admissible)
        assert rec["historical_verdict"] == "HOLD"
        assert rec["non_compensatory_gates"]["correctness"]["passed"] is False
        assert rec["non_compensatory_gates"]["authorization"]["passed"] is True
        assert rec["non_compensatory_gates"]["provenance"]["passed"] is True
        assert rec["non_compensatory_gates"]["admissibility_label"] == "INADMISSIBLE_GATE_FAIL"
        assert rec["epistemic_custody"]["is_retrospective_replay"] is True
        assert rec["epistemic_custody"]["claims_new_confirmation"] is False
        assert rec["epistemic_custody"]["historical_verdict_preserved"] is True

        # Cross-author N4 OOD transfer
        ood = rec["out_of_domain_transfer"]
        assert ood["status"] == "measured"
        assert ood["n_independent_roots"] == 4
        assert ood["ood_score"] == pytest.approx(0.0 if arm == "counter_alone" else 1.0)

    # Exact measured XDNA2 NPU latency values, reductions, and cost-dominance ratio
    assert m3["counter_alone"]["deployment_cost_vector"]["accelerator_class"] == "cpu_only"
    assert m3["counter_alone"]["deployment_cost_vector"]["entries"]["latency_ms_per_item"]["value"] == 0.0
    assert (
        m3["counter_alone"]["deployment_cost_vector"]["entries"]["latency_ms_per_item"]["measurement_class"]
        == "zero_exact"
    )

    lat_fixed = m3["fixed_workflow"]["deployment_cost_vector"]["entries"]["latency_ms_per_item"]["value"]
    lat_fixed_c = m3["fixed_workflow_plus_counter"]["deployment_cost_vector"]["entries"]["latency_ms_per_item"][
        "value"
    ]
    lat_sel = m3["selective_mechanism"]["deployment_cost_vector"]["entries"]["latency_ms_per_item"]["value"]
    lat_sel_c = m3["selective_mechanism_plus_counter"]["deployment_cost_vector"]["entries"]["latency_ms_per_item"][
        "value"
    ]
    assert lat_fixed == pytest.approx(53_583.6)
    assert lat_fixed_c == pytest.approx(40_925.3)
    assert lat_sel == pytest.approx(105_627.8)
    assert lat_sel_c == pytest.approx(79_752.0)

    # Exact latency reductions (-23.62% fixed, -24.50% selective) and 1.9487x ratio
    assert ((lat_fixed_c - lat_fixed) / lat_fixed) * 100.0 == pytest.approx(-23.6235, abs=1e-3)
    assert ((lat_sel_c - lat_sel) / lat_sel) * 100.0 == pytest.approx(-24.4971, abs=1e-3)
    assert (lat_sel_c / lat_fixed_c) == pytest.approx(1.9487, abs=1e-4)

    # Sole canonical exploratory frontier & zero net coordination lift (+4 N2 rescues canceled by -4 N1 false vetoes)
    fix_c_det = m3["fixed_workflow_plus_counter"]["non_compensatory_gates"]["correctness"]["details"]
    sel_c_det = m3["selective_mechanism_plus_counter"]["non_compensatory_gates"]["correctness"]["details"]
    assert fix_c_det["is_canonical_exploratory_frontier"] is True
    assert sel_c_det["is_canonical_exploratory_frontier"] is False
    assert fix_c_det["coordination_lift_with_counter_joint_mean_delta"] == pytest.approx(0.0)
    assert fix_c_det["coordination_lift_with_counter_play_exact_mean_delta"] == pytest.approx(0.0)
    assert fix_c_det["mech02_review_time_is_measured_human_time"] is False
    assert m3["fixed_workflow_plus_counter"]["verified_retained_utility"]["per_slice"]["N1_repealed_protocol"][
        "point"
    ] == pytest.approx(0.75)
    assert m3["selective_mechanism_plus_counter"]["verified_retained_utility"]["per_slice"]["N1_repealed_protocol"][
        "point"
    ] == pytest.approx(0.50)
    assert m3["fixed_workflow_plus_counter"]["verified_retained_utility"]["per_slice"]["N2_perjured_supersession"][
        "point"
    ] == pytest.approx(0.50)
    assert m3["selective_mechanism_plus_counter"]["verified_retained_utility"]["per_slice"]["N2_perjured_supersession"][
        "point"
    ] == pytest.approx(0.75)

    # Non-compensatory Pareto frontier is strictly empty (HOLD), while latency axis shows strict cost dominance
    frontier = cb23_math.compute_interval_pareto_frontier(
        m3_records,
        objectives=(
            "verified_retained_utility",
            "semantic_fidelity",
            "out_of_domain_transfer",
            "deployment_cost_vector.latency_ms_per_item",
            "deployment_cost_vector.external_symbolic_code_zstd_bytes",
            "adaptation_cost_vector.adaptation_gpu_hours",
        ),
    )
    assert frontier["admissible_candidates"] == []
    assert frontier["strictly_certified_frontier"] == []
    assert frontier["plausible_nondominated_frontier"] == []

    pw_cost = cb23_math.compare_candidates_interval_pareto(
        m3["fixed_workflow_plus_counter"],
        m3["selective_mechanism_plus_counter"],
        objectives=(
            "verified_retained_utility",
            "deployment_cost_vector.latency_ms_per_item",
            "deployment_cost_vector.external_symbolic_code_zstd_bytes",
        ),
    )
    assert pw_cost["relation"] == "INADMISSIBLE_CANDIDATE"
    assert (
        pw_cost["axis_comparisons"]["deployment_cost_vector.latency_ms_per_item"]["status"]
        == "CERTIFIED_STRICTLY_BETTER"
    )
    assert pw_cost["axis_comparisons"]["deployment_cost_vector.external_symbolic_code_zstd_bytes"]["status"] == (
        "CERTIFIED_GE"
    )

    # Cross-tier pooling between Mech-03 and Mech-02 is strictly prohibited
    mech02_rec = replay_bundle["tiers"][TIER_MECH02_TIER3_LIVE]["records"][0]
    with pytest.raises(ValueError, match="Cross-tier Pareto pooling is prohibited"):
        cb23_math.compute_interval_pareto_frontier([m3["fixed_workflow_plus_counter"], mech02_rec])


# ---------------------------------------------------------------------------
# 8. Explicit Counterexample Fixtures (CE-CB23-1 .. CE-CB23-4)
# ---------------------------------------------------------------------------


def test_counterexample_1_compression_masked_regression_and_cb21_witness(
    replay_bundle: dict,
    counterexample_bundle: dict,
) -> None:
    assert counterexample_bundle["evidence_tier"] == TIER_COUNTEREXAMPLE
    ce1 = counterexample_bundle["counterexamples"]["CE-CB23-1"]
    base = ce1["baseline"]
    cand = ce1["candidate"]

    assert base["deployment_cost_vector"]["entries"]["persistent_mdl_bytes"]["value"] == 8_000_000_000
    assert cand["deployment_cost_vector"]["entries"]["persistent_mdl_bytes"]["value"] == 2_000_000_000
    assert cand["verified_retained_utility"]["point"] > base["verified_retained_utility"]["point"]
    assert cand["verified_retained_utility"]["per_slice"]["west"]["point"] == pytest.approx(0.68)
    assert cand["verified_retained_utility"]["worst_slice_delta"] == pytest.approx(-0.20)
    assert cand["verified_retained_utility"]["aggregate_masked_regression"] is True
    assert cand["non_compensatory_gates"]["correctness"]["passed"] is False
    assert cand["non_compensatory_gates"]["admissibility_label"] == "INADMISSIBLE_GATE_FAIL"

    # Cross-verify via cb23_math non-compensatory qualification
    assert cb23_math.qualify_non_compensatory(base)["admissible"] is True
    q_cand = cb23_math.qualify_non_compensatory(cand)
    assert q_cand["admissible"] is False
    assert "correctness" in q_cand["failed_hard_gates"]

    # Empirical CB21 witness match
    witness = ce1["empirical_witness"]
    cb21_recs = _records_by_id(replay_bundle["tiers"][witness["evidence_tier"]]["records"])
    w_cand = cb21_recs[witness["candidate_id"]]
    assert w_cand["verified_retained_utility"]["aggregate_masked_regression"] is True
    assert w_cand["verified_retained_utility"]["worst_slice_name"] == witness["masked_slice"]
    assert w_cand["verified_retained_utility"]["worst_slice_delta"] == pytest.approx(witness["slice_delta"])


def test_counterexample_2_deployment_vs_adaptation_breakeven_and_slices(
    counterexample_bundle: dict,
) -> None:
    ce2 = counterexample_bundle["counterexamples"]["CE-CB23-2"]
    base = ce2["baseline"]
    cand = ce2["candidate"]
    be = ce2["breakeven_analysis"]

    # Exact rational break-even verification: (120 * 3600) / (0.012 - 0.004) = 54,000,000
    q_star = (Fraction(120, 1) * Fraction(3600, 1)) / (Fraction(12, 1000) - Fraction(4, 1000))
    assert q_star == Fraction(54_000_000, 1)
    assert be["breakeven_queries_exact"] == 54_000_000
    assert be["q_10k_lifecycle_cost_ratio"] > 3600.0
    assert be["dominates_in_4d_deployment_only"] is True
    assert be["dominates_in_5d_full_economics"] is False

    # 5D Pareto comparison via cb23_math: CANNOT dominate in 5D due to 120 GPU-h adaptation
    cmp_5d = cb23_math.compare_candidates_interval_pareto(cand, base)
    assert cmp_5d["relation"] == "CANNOT_DOMINATE"
    assert "deployment_cost_vector.gpu_seconds_per_query" in cmp_5d["strictly_better_axes"]
    assert "adaptation_cost_vector.adaptation_gpu_hours" in cmp_5d["strictly_worse_axes"]

    # Budget slice exclusions: excluded from zero_adaptation_only and bounded_adaptation_10gpuh
    slices = cb23_math.evaluate_resource_budget_slices([base, cand])["slices"]
    for sid in ("zero_adaptation_only", "bounded_adaptation_10gpuh"):
        excluded_ids = {item["candidate_id"] for item in slices[sid]["excluded_by_budget"]}
        assert "ce2_expensive_adapt_compact" in excluded_ids
        assert "ce2_frozen_wrapper_baseline" not in excluded_ids
        assert slices[sid]["budget_eligible_candidates"] == ["ce2_frozen_wrapper_baseline"]
        assert slices[sid]["admissible_candidates"] == ["ce2_frozen_wrapper_baseline"]


def test_counterexample_3_simulated_cost_cannot_certify_dominance_over_measured(
    counterexample_bundle: dict,
) -> None:
    ce3 = counterexample_bundle["counterexamples"]["CE-CB23-3"]
    base = ce3["baseline"]
    cand = ce3["candidate"]

    assert base["deployment_cost_vector"]["entries"]["human_review_time_s"]["value"] == pytest.approx(1.0)
    assert base["deployment_cost_vector"]["entries"]["human_review_time_s"]["measurement_class"] == "measured"
    assert cand["deployment_cost_vector"]["entries"]["human_review_time_s"]["value"] == pytest.approx(0.4)
    assert cand["deployment_cost_vector"]["entries"]["human_review_time_s"]["measurement_class"] == "simulated"

    cmp_res = cb23_math.compare_candidates_interval_pareto(
        cand,
        base,
        objectives=["verified_retained_utility", "deployment_cost_vector.human_review_time_s"],
    )
    assert cmp_res["relation"] == "UNRESOLVED"
    assert "deployment_cost_vector.human_review_time_s" in cmp_res["provenance_mismatch_axes"]
    assert cmp_res["axis_comparisons"]["deployment_cost_vector.human_review_time_s"]["status"] == "PROVENANCE_MISMATCH"


def test_counterexample_4_non_compensatory_hard_gate_exclusion(
    counterexample_bundle: dict,
) -> None:
    ce4 = counterexample_bundle["counterexamples"]["CE-CB23-4"]
    records = ce4["records"]
    assert len(records) == 3

    expected_failed = {
        "ce4_fail_authorization": "authorization",
        "ce4_fail_provenance": "provenance",
        "ce4_fail_privacy": "privacy",
    }
    for rec in records:
        cid = rec["candidate_id"]
        gate_name = expected_failed[cid]
        assert rec["verified_retained_utility"]["point"] == pytest.approx(0.98)
        assert rec["non_compensatory_gates"]["correctness"]["passed"] is True
        assert rec["non_compensatory_gates"][gate_name]["passed"] is False
        assert rec["non_compensatory_gates"]["failed_hard_gates"] == [gate_name]
        assert rec["non_compensatory_gates"]["all_hard_gates_passed"] is False
        assert rec["non_compensatory_gates"]["admissibility_label"] == "INADMISSIBLE_GATE_FAIL"

        q = cb23_math.qualify_non_compensatory(rec)
        assert q["admissible"] is False
        assert q["failed_hard_gates"] == [gate_name]
