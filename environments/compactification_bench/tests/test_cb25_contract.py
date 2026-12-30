"""Unit tests for CB25-CYBORG Replacement Contract Schema & AST Program Auditability."""

from __future__ import annotations

import copy
from typing import Any

import pytest
from jsonschema import Draft202012Validator

from compactification_bench.cb25_schema import (
    CB25_EVIDENCE_TIERS,
    SCHEMA_VERSION_CB25,
    analyze_program_auditability,
    canonical_cb25_sha256,
    load_cb25_schema,
    make_cb25_record,
    make_hard_gate,
    make_non_compensatory_gates,
    validate_cb25_record,
)


def _sample_tier3_record() -> dict[str, Any]:
    src = "def stage(a, b):\n    return (int(a) + int(b)) % 16\n"
    aud = analyze_program_auditability(src)
    raw_b = aud.pop("program_raw_bytes")
    zstd_b = aud.pop("program_zstd19_bytes")
    gates = make_non_compensatory_gates(
        correctness=make_hard_gate(passed=True),
        authorization=make_hard_gate(passed=True),
        provenance=make_hard_gate(passed=True),
        privacy=make_hard_gate(passed=True),
        cost_complete=True,
    )
    return make_cb25_record(
        record_id="test_t3_valid",
        candidate_id="cand_t3_valid",
        arm_role="incremental_native_replacement",
        evidence_tier="TIER3_ISOLATED_NATIVE_REPLACEMENT",
        model_ladder_entry={
            "ladder_rung": "cpu_finite_fixture_model",
            "model_id": "test_circuit",
            "weight_access_level": "cpu_fixture_full_weight_access",
            "replacement_claim_scope": "isolated_stage_excision",
        },
        source_pin={
            "repo": "MoralityLabAI/Compactification-Theory",
            "commit": "test_commit",
            "artifact_path": "environments/compactification_bench/compactification_bench/cb25_schema.py",
            "artifact_sha256": "a" * 64,
        },
        epistemic_custody={
            "is_cpu_fixture": True,
            "claims_live_weight_replacement": False,
            "claims_new_confirmation": False,
            "pooling_prohibited": True,
            "sealed_reserves_untouched": True,
            "epistemic_scope": "Unit test fixture",
        },
        retained_verified_utility={
            "point": 1.0,
            "ci_95": [0.95, 1.0],
            "n_independent_roots": 48,
            "anchor_point": 1.0,
            "delta_vs_anchor": 0.0,
            "per_domain": {
                "arithmetic": {"point": 1.0, "ci_95": [0.95, 1.0], "anchor": 1.0, "delta": 0.0},
                "annotation": {"point": 1.0, "ci_95": [0.95, 1.0], "anchor": 1.0, "delta": 0.0},
                "stagecraft": {"point": 1.0, "ci_95": [0.95, 1.0], "anchor": 1.0, "delta": 0.0},
            },
            "worst_domain_name": "arithmetic",
            "worst_domain_score": 1.0,
            "worst_domain_delta": 0.0,
            "paired_counterfactual_flip_rate": 1.0,
            "rewrite_invariance_rate": 1.0,
            "aggregate_masked_regression": False,
        },
        replaced_learned_computation={
            "replaced_param_fraction": 0.333333,
            "replaced_active_flops_fraction": 0.333333,
            "replaced_visit_or_block_fraction": 0.333333,
            "replaced_module_names": ["arithmetic.stage_1"],
            "remaining_module_names": ["arithmetic.stage_2", "arithmetic.stage_3"],
            "weights_physically_excised": True,
            "bypass_verification_passed": True,
            "decompilation_claim_valid": True,
        },
        artifact_byte_ledger={
            "stock_weight_bytes": 10000,
            "remaining_weight_bytes": 6000,
            "weight_bytes_eliminated": 4000,
            "program_raw_bytes": raw_b,
            "program_zstd19_bytes": zstd_b,
            "io_interface_adapter_bytes": 512,
            "total_mdl_bytes": 6000 + zstd_b + 512,
            "net_mdl_compression_ratio": round(10000 / float(6000 + zstd_b + 512), 6),
            "measurement_class": "measured",
        },
        complete_runtime_cost={
            "remaining_neural_latency_ms": 0.05,
            "replacement_program_latency_ms": 0.01,
            "io_bridge_latency_ms": 0.01,
            "total_latency_ms": 0.07,
            "peak_memory_bytes": 6000 + zstd_b + 512,
            "total_compute_gflops": 0.001,
            "measurement_class": "measured",
        },
        auditability_profile=aud,
        nk_gdl_three_layer_audit={
            "layer1_geometry_metric_verified": True,
            "layer2_activation_correspondence": {
                "cosine_similarity": 0.12,
                "cka_similarity": 0.14,
                "r2_explained_variance": 0.05,
                "high_activation_match_claimed": False,
            },
            "layer3_behavioral_semantics_verified": True,
            "geometry_without_semantics_mirage": False,
            "decompilation_verdict": "VERIFIED_NATIVE_DECOMPILATION",
        },
        non_compensatory_gates=gates,
        notes="Valid Tier 3 unit test record.",
    )


def test_schema_is_valid_draft_2020_12() -> None:
    schema = load_cb25_schema()
    Draft202012Validator.check_schema(schema)
    assert schema["properties"]["schema_version"]["const"] == SCHEMA_VERSION_CB25
    assert tuple(schema["properties"]["evidence_tier"]["enum"]) == CB25_EVIDENCE_TIERS


def test_valid_tier3_record_passes_and_hashes_deterministically() -> None:
    rec = _sample_tier3_record()
    assert validate_cb25_record(rec) == []
    assert canonical_cb25_sha256(rec) == canonical_cb25_sha256(copy.deepcopy(rec))


@pytest.mark.parametrize("tier", ["TIER1_EXTERNAL_SYMBOLIC_SIDECAR", "TIER2_OBSERVED_CORRESPONDENCE"])
def test_tier1_and_tier2_cannot_smuggle_weight_replacement_claims(tier: str) -> None:
    rec = _sample_tier3_record()
    rec["evidence_tier"] = tier
    errs = validate_cb25_record(rec)
    assert len(errs) > 0, f"{tier} must reject non-zero replaced_param_fraction / excised claims"


@pytest.mark.parametrize(
    "access_level",
    ["no_local_weights_observable_only", "text_api_or_quantized_no_native_splice"],
)
def test_text_api_or_no_local_weights_cannot_claim_tier3_replacement(access_level: str) -> None:
    rec = _sample_tier3_record()
    rec["model_ladder_entry"]["weight_access_level"] = access_level
    errs = validate_cb25_record(rec)
    assert len(errs) > 0, f"{access_level} must be blocked from claiming TIER3 native replacement"


def test_nk_gdl_01_high_activation_match_with_layer3_failure_cannot_claim_decompilation() -> None:
    rec = _sample_tier3_record()
    rec["nk_gdl_three_layer_audit"]["layer2_activation_correspondence"]["cosine_similarity"] = 0.999
    rec["nk_gdl_three_layer_audit"]["layer2_activation_correspondence"]["cka_similarity"] = 0.999
    rec["nk_gdl_three_layer_audit"]["layer2_activation_correspondence"]["high_activation_match_claimed"] = True
    rec["nk_gdl_three_layer_audit"]["layer3_behavioral_semantics_verified"] = False
    rec["nk_gdl_three_layer_audit"]["geometry_without_semantics_mirage"] = False  # try to hide mirage
    errs = validate_cb25_record(rec)
    assert len(errs) >= 2


def test_byte_and_runtime_conservation_enforced() -> None:
    rec = _sample_tier3_record()
    rec["artifact_byte_ledger"]["total_mdl_bytes"] -= 100
    assert any("total_mdl_bytes" in e for e in validate_cb25_record(rec))

    rec2 = _sample_tier3_record()
    rec2["complete_runtime_cost"]["total_latency_ms"] = 0.01
    assert any("total_latency_ms" in e for e in validate_cb25_record(rec2))


def test_ast_program_auditability_accepts_pure_and_rejects_forbidden_constructs() -> None:
    clean = analyze_program_auditability("def add_mod(a, b):\n    return (int(a) + int(b)) % 16\n")
    assert clean["ast_audit_passed"] is True
    assert clean["auditability_score"] > 0.85
    assert clean["program_zstd19_bytes"] > 0

    for bad_code, tag in [
        ("import os\ndef f(x):\n    return x\n", "forbidden_import:os"),
        ("import torch\ndef f(x):\n    return x\n", "hidden_neural_import:torch"),
        ("def f(x):\n    return eval(x)\n", "forbidden_call:eval"),
        ("def f(x):\n    open('a')\n", "forbidden_call:open"),
        ("def f(x):\n    while x > 0:\n        x -= 1\n    return x\n", "unbounded_while_loop"),
        ("def f(x):\n    return f(x - 1)\n", "self_recursion:f"),
    ]:
        res = analyze_program_auditability(bad_code)
        assert res["ast_audit_passed"] is False
        assert res["auditability_score"] == 0.0
        assert tag in res["forbidden_constructs_found"]
