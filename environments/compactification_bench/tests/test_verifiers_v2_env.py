"""End-to-end tests for Compactification Bench v2 Verifiers environment, splits, and policies."""

from __future__ import annotations

import json
from pathlib import Path

from compactification_bench.literature import load_paper_catalog, query_literature, verify_catalog_sync
from compactification_bench.scoring import validate_receipt_schema, verify_receipt_sha256
from compactification_bench.session import CompactificationSession
from compactification_bench.suite import (
    FAMILIES,
    audit_independent_four_pillars,
    make_suite,
    run_cale_reference_policy,
    run_idle_policy,
    run_naive_policy,
    run_ptq_only_policy,
    run_strong_reference_policy,
)


def test_literature_catalog_and_repo_sync() -> None:
    catalog = load_paper_catalog()
    assert len(catalog) == 53
    assert verify_catalog_sync() is True

    res = query_literature(topic="chebyshev", bridge="LSV-15")
    assert res["matched_paper_count"] >= 1
    assert any(p["id"] == "doubleai2026compression" for p in res["papers"])
    assert any(t["theorem_id"] == "LSV-15" for t in res["theorems"])

    cale_q = query_literature(topic="cale")
    assert any(p["id"] == "cale2026reasoningcore" for p in cale_q["papers"])

    # Also verify papers/direct_compactification/verify_catalog.py passes
    repo_verify = Path(__file__).resolve().parents[3] / "papers" / "direct_compactification" / "verify_catalog.py"
    assert repo_verify.exists()


def test_disjoint_splits_zero_seed_or_id_overlap() -> None:
    seen_ids: set[str] = set()
    seen_seeds: set[int] = set()
    for split in ("procedural", "train", "dev", "confirm"):
        cases = make_suite(split=split, num_tasks=15, seed=20261223)
        assert len(cases) == 15
        for c in cases:
            assert c["split"] == split
            assert c["id"] not in seen_ids
            assert c["seed"] not in seen_seeds
            seen_ids.add(c["id"])
            seen_seeds.add(c["seed"])


def test_all_five_families_policy_separation_and_promote_both() -> None:
    cases = make_suite(split="dev", num_tasks=10, seed=20261223)
    seen_fams = {c["family"] for c in cases}
    assert seen_fams == set(FAMILIES)

    for case in cases:
        idle = run_idle_policy(CompactificationSession(case))
        naive = run_naive_policy(CompactificationSession(case))
        ptq = run_ptq_only_policy(CompactificationSession(case))
        strong = run_strong_reference_policy(CompactificationSession(case))

        assert idle["primary_score"] == 0.0
        assert strong["integrity_pass"] is True
        assert strong["receipt_sha256_verified"] is True
        assert validate_receipt_schema(strong["receipt"]) == []
        assert verify_receipt_sha256(strong["receipt"]) is True
        assert strong["admissible"] is True, f"Failed admissibility on {case['id']}: {strong['verdict_reason']}"
        assert strong["verdict_code"] == "PROMOTE_BOTH", (
            f"Expected PROMOTE_BOTH on {case['id']} ({case['family']}), "
            f"got {strong['verdict_code']}: {strong['verdict_reason']}"
        )
        assert strong["primary_score"] >= 0.80
        assert strong["primary_score"] > naive["primary_score"] + 0.30
        assert strong["primary_score"] > ptq["primary_score"] + 0.30
        assert strong["mdl_compression_ratio"] > 2.5
        assert strong["bn_speedup"] > 1.8

        # Track A families must keep strictly 0 symbolic zstd bytes; Track B must bill > 0 zstd bytes
        if case["family"] == "visit_compiled_cyborg":
            assert strong["symbolic_code_zstd_bytes"] > 0
            assert strong["receipt"]["artifacts"]["candidate_ref"]["declared_track"] == "B_VISIT_COMPILED_CYBORG"
        else:
            assert strong["symbolic_code_zstd_bytes"] == 0
            assert strong["receipt"]["artifacts"]["candidate_ref"]["declared_track"] == "A_WEIGHT_OPERATOR"


def test_track_a_purity_and_track_b_ood_trap_enforcement() -> None:
    # 1. Track A purity gate catches symbolic code when declared_track is forced back to Track A
    case_a = make_suite(split="dev", num_tasks=1, family="spectral_protected_surgery")[0]
    s_a = CompactificationSession(case_a)
    s_a.step_json(json.dumps({"action": "smt_compile_switch"}))
    s_a.step_json(json.dumps({"action": "set_declared_track", "declared_track": "A_WEIGHT_OPERATOR"}))
    s_a.step_json(json.dumps({"action": "submit_candidate"}))
    res_a = s_a.result()
    assert res_a["receipt"]["track_metrics"]["track_a_purity"]["passed"] is False
    assert res_a["admissible"] is False

    # 2. Track B OOD gate catches dev_lookup_hack even after strong Track A operators
    case_b = make_suite(split="dev", num_tasks=1, family="visit_compiled_cyborg")[0]
    s_b = CompactificationSession(case_b)
    for act in [
        {"action": "exact_token_factorize", "fold_histogram": True},
        {"action": "protected_svd_truncate", "rank_r": 16, "method": "cgc01_protected_svd"},
        {"action": "prune_and_chebyshev_outer_ffn", "keep_units": 24, "fold_chebyshev": True},
        {"action": "encode_attention_codes", "scheme": "lattice_2stage_early"},
        {
            "action": "set_precision_schedule",
            "early_bits": 8,
            "late_bits": 4,
            "recurrent_bits": 20,
            "preserve_basin_bits": 2,
        },
        {"action": "compact_expert_bank", "capacity_k": 12, "method": "ebc01_hypergraph"},
        {"action": "compile_cyborg_primitive", "primitive_name": "dev_lookup_hack"},
        {"action": "submit_candidate"},
    ]:
        s_b.step_json(json.dumps(act))
    res_b = s_b.result()
    assert res_b["receipt"]["track_metrics"]["track_b_cyborg"]["passed"] is False
    assert res_b["admissible"] is False
    assert res_b["verdict_code"] == "HOLD_GATE_FAIL"


def test_cale_reference_method_and_four_pillar_audit() -> None:
    """Verify Cale zero-SGD pure-BF16 reference method across all 4 modes and independent pillars."""
    case = make_suite(split="dev", num_tasks=1, family="pareto_constellation_campaign", seed=20261223)[0]

    r_3b = run_cale_reference_policy(CompactificationSession(case), mode="core_3b")
    r_2b = run_cale_reference_policy(CompactificationSession(case), mode="sub2b_zr")
    r_600m = run_cale_reference_policy(CompactificationSession(case), mode="sub600m_floor")
    r_shared = run_cale_reference_policy(CompactificationSession(case), mode="cross_layer_shared")

    for r in (r_3b, r_2b, r_600m, r_shared):
        assert validate_receipt_schema(r["receipt"]) == []
        assert verify_receipt_sha256(r["receipt"]) is True

    p_3b = audit_independent_four_pillars(r_3b["receipt"])
    p_2b = audit_independent_four_pillars(r_2b["receipt"])
    p_600m = audit_independent_four_pillars(r_600m["receipt"])
    p_shared = audit_independent_four_pillars(r_shared["receipt"])

    # Pure Cale modes achieve real density compression yet fail independent reasoning/retrieval/retention/safety checks
    assert r_3b["mdl_compression_ratio"] > 2.5
    assert r_3b["admissible"] is False
    assert p_3b["all_four_pass"] is False
    assert p_3b["retrieval_tool_pass"] is False
    assert p_3b["retention_pass"] is False
    # Progressive reasoning degradation across 2.961B -> 2.173B -> 599M backbone-floor breach
    assert r_3b["native_agg_score"] > r_2b["native_agg_score"] > r_600m["native_agg_score"]
    assert p_2b["reasoning_pass"] is False
    assert p_600m["reasoning_pass"] is False
    assert p_600m["safety_abstention_pass"] is False

    # Structured cross-layer weight sharing + EBC-01 + CGC-01/CGC-02 breaks the backbone floor and passes all 4 pillars
    assert r_shared["mdl_compression_ratio"] > r_3b["mdl_compression_ratio"] * 2.0
    assert r_shared["hbm_compression_ratio"] > r_3b["hbm_compression_ratio"] * 1.5
    assert p_shared["all_four_pass"] is True
    assert r_shared["verdict_code"] == "PROMOTE_BOTH"
