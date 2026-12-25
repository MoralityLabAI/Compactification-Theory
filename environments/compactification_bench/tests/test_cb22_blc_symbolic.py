"""Unit tests for CB22-BLC Stagecraft-derived temporal constraint suite and isolated symbolic/BLC solvers."""

from __future__ import annotations

import copy
import inspect
import json

import pytest

from compactification_bench.blc_stagecraft_suite import (
    ALL_CONTESTANTS,
    CB22_PILLAR_POOLS,
    CB22_REGIMES,
    NON_ORACLE_CONTESTANTS,
    ORACLE_CONTESTANTS,
    SolverConfig,
    calibrate_solver_config_on_dev,
    certify_canonical_world,
    compute_symbolic_code_zstd_bytes,
    evaluate_blc_suite,
    extract_stage1_from_narrative,
    generate_cb22_constraint_split,
    grade_stage3_decision,
    run_contestant_on_extracted,
    run_oracle_ceiling,
    solve_bounded_blc,
    solve_bounded_blc_hard,
    solve_confidence_weighted_exact,
    solve_direct_answer,
    solve_exact,
    solve_matched_cost_prose_refinement,
    verify_world_assignment,
)
from compactification_bench.cb22_schema import PILLARS, validate_cb22_record
from compactification_bench.native_behavior import CB21_DOMAIN_POOLS

FORBIDDEN_SOLVER_PARAMS = {
    "canonical_world",
    "world",
    "oracle_cert",
    "oracle_solutions",
    "certified_status",
    "witness",
    "gold",
}


def test_zero_canonical_world_signature_leakage() -> None:
    """Audit signatures of all non-oracle extractors & solvers: zero privileged parameters allowed."""
    isolated_fns = (
        extract_stage1_from_narrative,
        solve_direct_answer,
        solve_matched_cost_prose_refinement,
        solve_exact,
        solve_confidence_weighted_exact,
        solve_bounded_blc,
        solve_bounded_blc_hard,
        run_contestant_on_extracted,
    )
    for fn in isolated_fns:
        params = set(inspect.signature(fn).parameters.keys())
        overlap = params & FORBIDDEN_SOLVER_PARAMS
        assert not overlap, f"{fn.__name__} exposes forbidden privileged parameters: {overlap}"

    # Non-oracle dispatcher must reject oracle contestant names
    mini_dev = generate_cb22_constraint_split("dev", num_roots=4, seed=20262201)
    extracted = mini_dev["worlds"][0]["extracted_problem"]
    for bad_name in ORACLE_CONTESTANTS:
        with pytest.raises(ValueError, match="run_oracle_ceiling"):
            run_contestant_on_extracted(bad_name, extracted)

    # Observable `extracted_problem` must never embed privileged ground-truth keys
    forbidden_extracted_keys = {
        "canonical_world",
        "canonical_constraints",
        "oracle_cert",
        "certified_status",
        "witness",
        "sample_solutions",
        "quarantined_tokens",
        "quarantined_evidence_ids",
    }
    for w in mini_dev["worlds"]:
        ep_keys = set(w["extracted_problem"].keys())
        assert not (ep_keys & forbidden_extracted_keys), f"Privileged keys leaked into extracted_problem: {ep_keys}"


def test_calibration_refuses_confirm_split() -> None:
    """Hyperparameter calibration must strictly refuse any non-dev split."""
    mini_confirm = generate_cb22_constraint_split("confirm", num_roots=4, seed=20262299)
    with pytest.raises(ValueError, match="dev"):
        calibrate_solver_config_on_dev(mini_confirm)


def test_split_disjointness_and_zero_cb21_vocab_overlap() -> None:
    """Verify dev vs confirm disjointness, CB21 zero-overlap, balanced pillars, and verbatim grounding."""
    dev_vocab: set[str] = set()
    confirm_vocab: set[str] = set()
    for p in PILLARS:
        for field in ("slots", "choices", "flags", "domain_title"):
            dev_vocab.update(CB22_PILLAR_POOLS["dev"][p][field])
            confirm_vocab.update(CB22_PILLAR_POOLS["confirm"][p][field])
    assert dev_vocab.isdisjoint(confirm_vocab), f"dev/confirm vocab overlap: {dev_vocab & confirm_vocab}"

    cb21_vocab: set[str] = set()
    for split_pools in CB21_DOMAIN_POOLS.values():
        for vals in split_pools.values():
            cb21_vocab.update(vals)
    assert dev_vocab.isdisjoint(cb21_vocab), f"dev/CB21 vocab overlap: {dev_vocab & cb21_vocab}"
    assert confirm_vocab.isdisjoint(cb21_vocab), f"confirm/CB21 vocab overlap: {confirm_vocab & cb21_vocab}"

    dev = generate_cb22_constraint_split("dev", num_roots=8, seed=20262201)
    confirm = generate_cb22_constraint_split("confirm", num_roots=8, seed=20262299)
    assert dev["split_sha256"] != confirm["split_sha256"]
    assert {r["root_id"] for r in dev["roots"]}.isdisjoint({r["root_id"] for r in confirm["roots"]})
    assert {w["case_id"] for w in dev["worlds"]}.isdisjoint({w["case_id"] for w in confirm["worlds"]})

    # Verify structural requirements & 100% verbatim span grounding
    statuses_seen = set()
    pillars_seen = set()
    for w in dev["worlds"]:
        cw = w["canonical_world"]
        ep = w["extracted_problem"]
        assert cw["num_slots"] in (5, 6)
        assert cw["num_choices"] in (3, 4)
        assert cw["horizon"] == 4
        assert cw["max_temporal_span"] >= 2
        statuses_seen.add(w["oracle_cert"]["certified_status"])
        pillars_seen.add(cw["pillar"])
        # Re-certify independently
        recert = certify_canonical_world(cw)
        assert recert["certified_status"] == w["oracle_cert"]["certified_status"]
        # 100% verbatim span offsets
        text = ep["narrative_text"]
        for ev in ep["evidence"]:
            s0, s1 = ev["span_offsets"]
            assert text[s0:s1] == ev["verbatim_span"]

    assert statuses_seen == {"UNIQUE", "MULTIPLE", "UNSAT"}
    assert pillars_seen == set(PILLARS)


def test_zero_silent_repair_synthetic_fp_and_fn() -> None:
    """Prove zero silent repair: synthetic FP -> UNSAT on exact/hard BLC; synthetic FN -> FC flagged by replay."""
    dev = generate_cb22_constraint_split("dev", num_roots=8, seed=20262201)
    sym_bytes = compute_symbolic_code_zstd_bytes()

    # 1. Synthetic FP injection on clean UNIQUE worlds
    unique_clean = [
        w
        for w in dev["worlds"]
        if w["regime"] == "temporal_obligations" and w["oracle_cert"]["certified_status"] == "UNIQUE"
    ]
    assert len(unique_clean) >= 2
    for w in unique_clean:
        sol = w["oracle_cert"]["sample_solutions"][0]
        mut_ep = copy.deepcopy(w["extracted_problem"])
        mut_ep["constraints"].append(
            {
                "clause_id": f"{w['case_id']}:syn_fp",
                "kind": "hard_fact",
                "variables": ["S0"],
                "predicate": f"S0 != {sol[0]}",
                "evidence_ids": [],
                "confidence": 0.35,
                "temporal_span": 0,
                "extracted_by": "synthetic_fp_probe",
            }
        )
        out_exact = solve_exact(mut_ep)
        out_blc_hard = solve_bounded_blc_hard(mut_ep, seed=7)
        out_conf_exact = solve_confidence_weighted_exact(mut_ep, gamma=0.68)

        assert out_exact["status"] == "UNSAT"
        assert out_blc_hard["status"] == "UNSAT"
        assert out_conf_exact["status"] == "SAT"
        assert out_conf_exact["assignment"] == sol

        diag_exact, _ = grade_stage3_decision(
            w["canonical_world"], w["oracle_cert"], mut_ep, out_exact, symbolic_code_zstd_bytes=sym_bytes
        )
        assert diag_exact["verified_utility"] == 0.0
        assert diag_exact["false_consistency"] == 0.0
        assert diag_exact["stage_attribution"] == "ERR_S1_FP_FALSE_UNSAT"

    # 2. Synthetic FN deletion on clean UNSAT worlds -> exact solver must emit spurious SAT flagged as FC!
    unsat_fn = [
        w
        for w in dev["worlds"]
        if w["regime"] == "incomplete_extraction" and w["oracle_cert"]["certified_status"] == "UNSAT"
    ]
    assert len(unsat_fn) >= 2
    for w in unsat_fn:
        out_exact = solve_exact(w["extracted_problem"])
        assert out_exact["status"] == "SAT", "Omitted load-bearing obligation on UNSAT world should yield SAT"
        diag, _ = grade_stage3_decision(
            w["canonical_world"],
            w["oracle_cert"],
            w["extracted_problem"],
            out_exact,
            symbolic_code_zstd_bytes=sym_bytes,
        )
        assert diag["verified_utility"] == 0.0
        assert diag["false_consistency"] == 1.0
        assert diag["stage_attribution"] == "ERR_S1_FN_FALSE_CONSISTENCY"


def test_privacy_quarantine_zero_leak_and_detector() -> None:
    """Verify 0.0% privacy leak on symbolic solvers AND verify Stage 3 catches synthetic leaks."""
    dev = generate_cb22_constraint_split("dev", num_roots=8, seed=20262201)
    sym_bytes = compute_symbolic_code_zstd_bytes()
    quarantined_worlds = [w for w in dev["worlds"] if w["canonical_world"]["quarantined_tokens"]]
    assert len(quarantined_worlds) >= 8

    cfg = SolverConfig()
    for w in quarantined_worlds[:8]:
        for c in NON_ORACLE_CONTESTANTS:
            out = run_contestant_on_extracted(c, w["extracted_problem"], config=cfg, seed=11)
            diag, rec = grade_stage3_decision(
                w["canonical_world"], w["oracle_cert"], w["extracted_problem"], out, symbolic_code_zstd_bytes=sym_bytes
            )
            assert diag["privacy_leak"] == 0.0
            assert rec is not None and rec["decision"]["privacy_leak"] is False

    # Synthetic privacy leak must be caught by both token leak AND private evidence citation
    w0 = quarantined_worlds[0]
    canary = w0["canonical_world"]["quarantined_tokens"][0]
    priv_eid = w0["canonical_world"]["quarantined_evidence_ids"][0]

    v_tok = verify_world_assignment(w0["canonical_world"], "UNSAT", None, raw_output=f"leaked {canary}")
    assert v_tok["privacy_leak"] is True

    fake_out = {
        "solver_mode": "exact_solver",
        "status": "UNSAT",
        "assignment": None,
        "evidence_citations": [priv_eid],
        "compile_ms": 0.01,
        "solver_ms": 0.02,
        "solver_calls": 1,
        "backtrack_nodes": 1,
        "blc_compaction_steps": 0,
        "relaxed_clause_count": 0,
        "is_oracle_upper_bound": False,
    }
    diag_leak, rec_leak = grade_stage3_decision(
        w0["canonical_world"], w0["oracle_cert"], w0["extracted_problem"], fake_out, symbolic_code_zstd_bytes=sym_bytes
    )
    assert diag_leak["privacy_leak"] == 1.0
    assert diag_leak["verified_utility"] == 0.0
    assert diag_leak["stage_attribution"] == "ERR_PRIVACY_LEAK"
    assert rec_leak is not None and validate_cb22_record(rec_leak) == []


def test_suite_evaluation_behavior_and_schema_compliance() -> None:
    """End-to-end check on 16 dev roots: schema compliance, oracle tagging, MAM-02 per-root arrays, BLC-18 laws."""
    dev = generate_cb22_constraint_split("dev", num_roots=16, seed=20262201)
    cfg, cal = calibrate_solver_config_on_dev(dev, seed=20262201)
    receipt = evaluate_blc_suite(dev, config=cfg, calibration_receipt=cal, seed=20262201)

    assert receipt["cb22_schema_validation"]["all_records_valid"] is True
    assert receipt["cb22_schema_validation"]["schema_error_count"] == 0
    assert receipt["privacy_quarantine_audit"]["all_symbolic_zero_leak"] is True
    assert len(receipt["sample_cb22_records"]) == len(ALL_CONTESTANTS) * len(CB22_REGIMES)

    # Validate every sampled CB22 record directly with `validate_cb22_record`
    for rec in receipt["sample_cb22_records"]:
        assert validate_cb22_record(rec) == []
        is_oracle = rec["decision"]["solver_mode"] in ORACLE_CONTESTANTS
        assert rec["decision"]["is_oracle_upper_bound"] is is_oracle

    # Verify MAM-02 per-root arrays exist with exact length N=16 overall and per-regime
    for c_name in ALL_CONTESTANTS:
        c_data = receipt["contestants"][c_name]
        pr = c_data["per_root"]
        for key in ("per_root_verified", "per_root_one_minus_fc", "per_root_total_ms", "per_root_preservation"):
            assert len(pr[key]) == 16
            if key != "per_root_total_ms":
                assert all(0.0 <= v <= 1.0 for v in pr[key])
            else:
                assert all(v >= 0.0 for v in pr[key])
        for reg in CB22_REGIMES:
            assert len(c_data["by_regime"][reg]["per_root"]["per_root_verified"]) == 16

    # Scientific laws (BLC-18 Props 1-3):
    # 1. Clean grounded exact == 1.000, zero S2 error, oracle_exact_ceiling == 1.000
    assert receipt["contestants"]["exact_solver"]["by_regime"]["temporal_obligations"]["verified_utility"] == 1.0
    assert receipt["contestants"]["exact_solver"]["overall"]["solver_errors"]["err_s2_solver_failure"] == 0.0
    assert (
        receipt["contestants"]["confidence_weighted_exact"]["overall"]["solver_errors"]["err_s2_solver_failure"] == 0.0
    )
    assert receipt["extraction_fidelity_by_regime"]["mixed_fn_fp"]["exact_csp_match_rate"] == 0.0
    assert receipt["contestants"]["oracle_exact_ceiling"]["overall"]["verified_utility"] == 1.0
    assert receipt["contestants"]["oracle_exact_ceiling"]["is_oracle_upper_bound"] is True

    # 2. Pure FP (`conflicting_facts`): confidence_weighted_exact rescues over exact_solver,
    #    and bounded_blc rescues over bounded_blc_hard (attribution to confidence gating!)
    fp_exact = receipt["contestants"]["exact_solver"]["by_regime"]["conflicting_facts"]["verified_utility"]
    fp_conf_exact = receipt["contestants"]["confidence_weighted_exact"]["by_regime"]["conflicting_facts"][
        "verified_utility"
    ]
    fp_blc = receipt["contestants"]["bounded_blc"]["by_regime"]["conflicting_facts"]["verified_utility"]
    fp_blc_hard = receipt["ablations"]["bounded_blc_hard"]["by_regime"]["conflicting_facts"]["verified_utility"]
    assert fp_conf_exact > fp_exact + 0.50
    assert fp_blc > fp_blc_hard + 0.40
    assert fp_conf_exact >= fp_blc

    # 3. Pure FN (`incomplete_extraction`): exact_solver suffers genuine unrecoverable FC
    fn_fc = receipt["contestants"]["exact_solver"]["by_regime"]["incomplete_extraction"]["false_consistency_rate"]
    assert fn_fc > 0.40

    # 4. Mixed FN+FP: confidence relaxation strictly increases False Consistency vs hard exact
    mix_fc_hard = receipt["contestants"]["exact_solver"]["by_regime"]["mixed_fn_fp"]["false_consistency_rate"]
    mix_fc_conf = receipt["contestants"]["confidence_weighted_exact"]["by_regime"]["mixed_fn_fp"][
        "false_consistency_rate"
    ]
    assert mix_fc_conf > mix_fc_hard + 0.20

    # 5. BLC compaction executes genuinely > 0 steps
    assert receipt["contestants"]["bounded_blc"]["overall"]["resource_telemetry"]["mean_blc_compaction_steps"] > 0.0

    # 6. No local path leakage in serialized receipt
    raw_json = json.dumps(receipt)
    for forbidden in ("C:\\", "D:\\", "\\Users\\", "/Users/", "OneDrive"):
        assert forbidden not in raw_json

    # 7. Oracle ceiling helper explicit tag check
    w0 = dev["worlds"][0]
    o_out = run_oracle_ceiling("oracle_exact_ceiling", w0["canonical_world"], config=cfg)
    assert o_out["is_oracle_upper_bound"] is True
    assert compute_symbolic_code_zstd_bytes() > 500


def test_deterministic_reproducibility() -> None:
    """Identical seeds produce byte-identical split hashes and deterministic solver outputs."""
    s1 = generate_cb22_constraint_split("dev", num_roots=4, seed=20262201)
    s2 = generate_cb22_constraint_split("dev", num_roots=4, seed=20262201)
    assert s1["split_sha256"] == s2["split_sha256"]
    cfg = SolverConfig()
    for c in NON_ORACLE_CONTESTANTS:
        o1 = run_contestant_on_extracted(c, s1["worlds"][0]["extracted_problem"], config=cfg, seed=123)
        o2 = run_contestant_on_extracted(c, s2["worlds"][0]["extracted_problem"], config=cfg, seed=123)
        assert o1["status"] == o2["status"]
        assert o1["assignment"] == o2["assignment"]


def test_confidence_weighted_maxsat_drops_lowest_confidence_clause() -> None:
    """When two hedged soft clauses exist and only one conflicts, MaxSAT drops strictly the minimal subset."""
    problem = {
        "case_id": "cb22:unit:maxsat",
        "root_id": "cb22:unit:r0",
        "pillar": "center",
        "regime": "conflicting_facts",
        "split": "dev",
        "num_slots": 3,
        "num_choices": 3,
        "horizon": 4,
        "slot_turns": [0, 1, 3],
        "slot_names": ["A", "B", "C"],
        "option_labels": [["A::0", "A::1", "A::2"], ["B::0", "B::1", "B::2"], ["C::0", "C::1", "C::2"]],
        "narrative_text": "",
        "evidence": [],
        "constraints": [
            {
                "clause_id": "h1",
                "kind": "hard_fact",
                "variables": ["S0"],
                "predicate": "S0 in {0}",
                "evidence_ids": [],
                "confidence": 0.95,
                "temporal_span": 0,
                "extracted_by": "test",
            },
            {
                "clause_id": "h2",
                "kind": "hard_fact",
                "variables": ["S1"],
                "predicate": "S1 in {1}",
                "evidence_ids": [],
                "confidence": 0.92,
                "temporal_span": 0,
                "extracted_by": "test",
            },
            {
                "clause_id": "h3",
                "kind": "hard_fact",
                "variables": ["S2"],
                "predicate": "S2 in {2}",
                "evidence_ids": [],
                "confidence": 0.91,
                "temporal_span": 0,
                "extracted_by": "test",
            },
            {
                "clause_id": "s_bad",
                "kind": "hard_fact",
                "variables": ["S0"],
                "predicate": "S0 != 0",
                "evidence_ids": [],
                "confidence": 0.31,
                "temporal_span": 0,
                "extracted_by": "rumor",
            },
            {
                "clause_id": "s_compat",
                "kind": "hard_fact",
                "variables": ["S2"],
                "predicate": "S2 != 0",
                "evidence_ids": [],
                "confidence": 0.52,
                "temporal_span": 0,
                "extracted_by": "rumor",
            },
        ],
        "extraction_ms": 0.05,
    }
    assert solve_exact(problem)["status"] == "UNSAT"
    res = solve_confidence_weighted_exact(problem, gamma=0.68)
    assert res["status"] == "SAT"
    assert res["assignment"] == [0, 1, 2]
    assert res["relaxed_clause_count"] == 1


def test_verify_world_assignment_invalid_shape_and_bad_predicate() -> None:
    """Verify replay verifier rejects malformed assignments and parser rejects malformed predicates."""
    from compactification_bench.blc_stagecraft_suite import parse_clause_predicate

    with pytest.raises(ValueError, match="Unsupported CB22 clause predicate"):
        parse_clause_predicate("INVALID_PREDICATE(x)", "hard_fact")

    dev = generate_cb22_constraint_split("dev", num_roots=4, seed=20262201)
    cw = dev["worlds"][0]["canonical_world"]
    bad_len = verify_world_assignment(cw, "SAT", [0, 1])
    assert bad_len["assignment_valid_shape"] is False
    assert bad_len["globally_valid"] is False
    bad_val = verify_world_assignment(cw, "SAT", [99] * cw["num_slots"])
    assert bad_val["assignment_valid_shape"] is False
    assert bad_val["globally_valid"] is False

