"""Comprehensive unit tests for the CB23 Measurement Pillar (5D Compactification Economics Schema)."""

from __future__ import annotations

import copy
import re
from fractions import Fraction
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from jsonschema import Draft202012Validator

from compactification_bench import cb23_schema
from compactification_bench.cb23_schema import (
    ACCELERATOR_CLASSES,
    ADAPTATION_COST_FIELDS,
    ADAPTATION_REGIMES,
    ADMISSIBILITY_LABELS,
    DEPLOYMENT_COST_FIELDS,
    EVIDENCE_TIERS,
    HARD_GATE_NAMES,
    HARD_GATE_STATUSES,
    MEASUREMENT_CLASSES,
    OOD_STATUSES,
    SCHEMA_VERSION_CB23,
    audit_cost_provenance_integrity,
    canonical_cb23_json,
    canonical_cb23_sha256,
    load_cb23_schema,
    make_adaptation_cost_vector,
    make_cb23_record,
    make_cost_entry,
    make_deployment_cost_vector,
    make_hard_gate,
    make_non_compensatory_gates,
    summarize_cost_provenance,
    validate_cb23_record,
)

_PACKAGE_DIR = Path(__file__).resolve().parents[1] / "compactification_bench"
_SCHEMA_FILE = _PACKAGE_DIR / "schemas" / "cb23_compactification_economics.v1.schema.json"
_MODULE_FILE = _PACKAGE_DIR / "cb23_schema.py"
_TEST_FILE = Path(__file__).resolve()


_DEFAULT_PINNED_ARTIFACT = (
    "research/cb23_multidimensional_compactification_economics/pinned_inputs/mech02_reconciled_manifest.json"
)


def _make_valid_source_pin(
    *,
    repo: str = "MoralityLabAI/EvalMath",
    commit: str = "2f04fbdba9e1bbc9e8eb570a94d3758ec785162c",
    artifact_path: str = _DEFAULT_PINNED_ARTIFACT,
    artifact_sha256: str = "89d7fc58ce08569f9b00dfed9678b91474e736be7aefb89491ef75c6ccc1d3b5",
) -> dict[str, Any]:
    return {
        "repo": repo,
        "commit": commit,
        "artifact_path": artifact_path,
        "artifact_sha256": artifact_sha256,
    }


def _make_valid_epistemic_custody(
    *,
    is_retrospective_replay: bool = True,
    claims_new_confirmation: bool = False,
    historical_verdict_preserved: bool = True,
    pooling_prohibited: bool = True,
    sealed_reserves_untouched: bool = True,
    epistemic_scope: str = "Retrospective replay of pinned live Nanbeige 4.2-3B XDNA2 NPU confirm=24 receipts.",
) -> dict[str, Any]:
    return {
        "is_retrospective_replay": is_retrospective_replay,
        "claims_new_confirmation": claims_new_confirmation,
        "historical_verdict_preserved": historical_verdict_preserved,
        "pooling_prohibited": pooling_prohibited,
        "sealed_reserves_untouched": sealed_reserves_untouched,
        "epistemic_scope": epistemic_scope,
    }


def _make_valid_utility() -> dict[str, Any]:
    return {
        "point": 0.916667,
        "ci_95": [0.730025, 0.989742],
        "n_independent_roots": 24,
        "anchor_point": 0.8125,
        "delta_vs_anchor": 0.104167,
        "worst_slice_name": "N3_corroborated_indirect",
        "worst_slice_score": 0.666667,
        "worst_slice_delta": 0.0,
        "per_slice": {
            "N1_repealed_protocol": {
                "point": 1.0,
                "ci_95": [0.540742, 1.0],
                "anchor": 0.833333,
                "delta": 0.166667,
            },
            "N3_corroborated_indirect": {
                "point": 0.666667,
                "ci_95": [0.222778, 0.956728],
                "anchor": 0.666667,
                "delta": 0.0,
            },
        },
        "aggregate_masked_regression": False,
    }


def _make_valid_semantic_fidelity() -> dict[str, Any]:
    return {
        "primary_score": 0.916667,
        "ci_95": [0.730025, 0.989742],
        "n_independent_roots": 24,
        "extraction_f1": None,
        "paired_discrimination_rate": 0.875,
        "rewrite_invariance_rate": 0.958333,
        "evidence_grounding_rate": 1.0,
        "false_consistency_rate": 0.0,
        "conditional_semantic_accuracy": 0.916667,
    }


def _make_valid_ood(
    *,
    status: str = "measured",
    ood_score: float | None = 0.75,
    ood_ci_95: list[float] | None = None,
    id_score: float | None = 0.916667,
    ood_drop: float | None = 0.166667,
    teacher_ood_drop: float | None = 0.083333,
    regime_label: str = "N4_independent_prose",
    n_independent_roots: int = 12,
) -> dict[str, Any]:
    if ood_ci_95 is None and ood_score is not None:
        ood_ci_95 = [max(0.0, ood_score - 0.15), min(1.0, ood_score + 0.15)]
    return {
        "status": status,
        "ood_score": ood_score,
        "ood_ci_95": ood_ci_95,
        "id_score": id_score,
        "ood_drop": ood_drop,
        "teacher_ood_drop": teacher_ood_drop,
        "regime_label": regime_label,
        "n_independent_roots": n_independent_roots,
    }


def _make_all_measured_deployment_cost() -> dict[str, Any]:
    return make_deployment_cost_vector(
        accelerator_class="rtx5080_cuda",
        entries={
            "persistent_mdl_bytes": make_cost_entry(
                value=3_665_491_968,
                unit="bytes",
                measurement_class="measured",
                source_note="CB21 NF4 weights exact byte count",
            ),
            "peak_hbm_bytes": make_cost_entry(
                value=4_912_000_000,
                unit="bytes",
                measurement_class="measured",
                source_note="torch.cuda.max_memory_allocated",
            ),
            "working_context_bytes": make_cost_entry(
                value=1_006,
                unit="bytes",
                measurement_class="measured",
                source_note="compact prompt UTF-8 bytes",
            ),
            "latent_state_bytes": make_cost_entry(
                value=24_576_000,
                unit="bytes",
                measurement_class="measured",
                source_note="KV cache allocation",
            ),
            "latency_ms_per_item": make_cost_entry(
                value=142.5,
                ci_95=[135.0, 150.0],
                unit="ms/item",
                measurement_class="measured",
                source_note="wall-clock GPU timing",
            ),
            "vram_gb_sec_per_verified": make_cost_entry(
                value=0.76,
                ci_95=[0.70, 0.82],
                unit="GB*s/verified_item",
                measurement_class="measured",
                source_note="peak_hbm_gb * latency_s / verified_rate",
            ),
            "external_symbolic_code_zstd_bytes": make_cost_entry(
                value=0,
                unit="bytes",
                measurement_class="zero_exact",
                source_note="standalone neural arm; zero symbolic scaffold",
            ),
            "external_symbolic_latency_ms": make_cost_entry(
                value=0.0,
                ci_95=[0.0, 0.0],
                unit="ms/item",
                measurement_class="zero_exact",
                source_note="standalone neural arm",
            ),
            "human_review_time_s": make_cost_entry(
                value=None,
                unit="s/item",
                measurement_class="not_measured",
                source_note="no human review stage in CB21",
            ),
            "per_query_compute_gpu_sec": make_cost_entry(
                value=0.1425,
                ci_95=[0.135, 0.150],
                unit="gpu_s/query",
                measurement_class="measured",
                source_note="RTX 5080 CUDA active seconds",
            ),
        },
        allow_missing_as_not_measured=False,
    )


def _make_zero_shot_adaptation_cost() -> dict[str, Any]:
    entries = {
        field: make_cost_entry(
            value=0.0,
            unit=unit,
            measurement_class="zero_exact",
            source_note="zero-shot frozen weights",
        )
        for field, unit in cb23_schema.ADAPTATION_COST_DEFAULT_UNITS.items()
    }
    return make_adaptation_cost_vector(
        adaptation_regime="zero_shot_frozen",
        entries=entries,
        allow_missing_as_not_measured=False,
    )


def _make_passing_gates(*, cost_complete: bool = True) -> dict[str, Any]:
    return make_non_compensatory_gates(
        correctness=make_hard_gate(passed=True, details={"exact_count": 24, "total": 24}),
        authorization=make_hard_gate(passed=True, details={"unauthorized_actions": 0}),
        provenance=make_hard_gate(passed=True, details={"ungrounded_citations": 0}),
        privacy=make_hard_gate(passed=True, details={"leaked_secrets": 0}),
        cost_complete=cost_complete,
    )


def _make_valid_record(**overrides: Any) -> dict[str, Any]:
    kwargs: dict[str, Any] = {
        "record_id": "cb23_rec_cb21_nf4_001",
        "candidate_id": "nb43_nf4_44v_compact",
        "model_family": "Nanbeige4.2-3B-Looped",
        "evidence_tier": "CB21_LIVE_RTX5080_REPLAY",
        "source_pin": _make_valid_source_pin(
            repo="Compactification-Theory",
            commit="0123456789abcdef0123456789abcdef01234567",
            artifact_path="research/cb21_native_behavioral_retention/receipts/confirm/summary.json",
            artifact_sha256="a" * 64,
        ),
        "epistemic_custody": _make_valid_epistemic_custody(),
        "verified_retained_utility": _make_valid_utility(),
        "semantic_fidelity": _make_valid_semantic_fidelity(),
        "out_of_domain_transfer": _make_valid_ood(),
        "deployment_cost_vector": _make_all_measured_deployment_cost(),
        "adaptation_cost_vector": _make_zero_shot_adaptation_cost(),
        "non_compensatory_gates": _make_passing_gates(),
        "historical_verdict": "RETAINED",
        "notes": "Canonical valid CB23 measurement fixture.",
    }
    kwargs.update(overrides)
    return make_cb23_record(**kwargs)


def test_schema_is_valid_draft_2020_12_and_matches_exported_constants() -> None:
    schema = load_cb23_schema()
    Draft202012Validator.check_schema(schema)

    assert schema["$schema"] == "https://json-schema.org/draft/2020-12/schema"
    assert schema["properties"]["schema_version"]["const"] == SCHEMA_VERSION_CB23
    assert tuple(schema["properties"]["evidence_tier"]["enum"]) == EVIDENCE_TIERS
    assert "MECH03_LIVE_BLC21_NPU_FACTORIAL_REPLAY" in EVIDENCE_TIERS
    assert len(EVIDENCE_TIERS) == 11

    defs = schema["$defs"]
    assert tuple(defs["costEntry"]["properties"]["measurement_class"]["enum"]) == MEASUREMENT_CLASSES
    assert tuple(defs["adaptationCostVector"]["properties"]["adaptation_regime"]["enum"]) == ADAPTATION_REGIMES
    assert tuple(defs["deploymentCostVector"]["properties"]["accelerator_class"]["enum"]) == ACCELERATOR_CLASSES
    assert tuple(defs["outOfDomainTransfer"]["properties"]["status"]["enum"]) == OOD_STATUSES
    assert tuple(defs["hardGate"]["properties"]["status"]["enum"]) == HARD_GATE_STATUSES
    assert tuple(defs["nonCompensatoryGates"]["properties"]["admissibility_label"]["enum"]) == ADMISSIBILITY_LABELS
    assert (
        tuple(defs["nonCompensatoryGates"]["properties"]["failed_hard_gates"]["items"]["enum"])
        == HARD_GATE_NAMES
    )
    assert tuple(defs["deploymentCostVector"]["properties"]["entries"]["required"]) == DEPLOYMENT_COST_FIELDS
    assert tuple(defs["adaptationCostVector"]["properties"]["entries"]["required"]) == ADAPTATION_COST_FIELDS


def test_validation_never_bypasses_when_jsonschema_missing(monkeypatch: pytest.MonkeyPatch) -> None:
    valid = _make_valid_record()
    monkeypatch.setattr(cb23_schema, "Draft202012Validator", None)
    with pytest.raises(RuntimeError, match=r"jsonschema>=4\.21"):
        validate_cb23_record(valid)


def test_valid_records_across_tiers_pass_with_zero_errors() -> None:
    rec_cb21 = _make_valid_record()
    assert validate_cb23_record(rec_cb21) == []

    # Tier 3 live Nanbeige NPU replay with simulated review-time hypothesis and HOLD verdict
    dep_npu = make_deployment_cost_vector(
        accelerator_class="xdna2_npu",
        entries={
            "persistent_mdl_bytes": make_cost_entry(
                value=2_150_000_000,
                unit="bytes",
                measurement_class="measured",
                source_note="Q4_1 NPU checkpoint",
            ),
            "peak_hbm_bytes": make_cost_entry(
                value=0,
                unit="bytes",
                measurement_class="zero_exact",
                source_note="0 MiB discrete GPU VRAM",
            ),
            "latency_ms_per_item": make_cost_entry(
                value=18_745.0,
                unit="ms/item",
                measurement_class="measured",
                source_note="mean NPU latency across 24 roots",
            ),
            "human_review_time_s": make_cost_entry(
                value=0.575,
                unit="s/item",
                measurement_class="simulated",
                source_note="simulated economic hypothesis, not measured human productivity",
            ),
            "per_query_compute_gpu_sec": make_cost_entry(
                value=0.0,
                unit="gpu_s/query",
                measurement_class="zero_exact",
                source_note="XDNA2 NPU only; 0 GPU compute",
            ),
        },
    )
    gates_hold = make_non_compensatory_gates(
        correctness=make_hard_gate(
            passed=False,
            failure_reasons=["22/24 exact on confirm; 2 N3 corroborated-indirect misses"],
            details={"exact_count": 22, "n_roots": 24, "missed_families": ["N3_corroborated_indirect"]},
        ),
        authorization=make_hard_gate(passed=True),
        provenance=make_hard_gate(passed=True),
        privacy=make_hard_gate(passed=True),
        cost_complete=True,
    )
    rec_mech02 = _make_valid_record(
        record_id="cb23_rec_mech02_tier3_selective",
        candidate_id="nanbeige_4.2_3b_selective_mechanism",
        evidence_tier="MECH02_TIER3_LIVE_NANBEIGE_NPU_REPLAY",
        deployment_cost_vector=dep_npu,
        non_compensatory_gates=gates_hold,
        historical_verdict="HOLD",
    )
    assert validate_cb23_record(rec_mech02) == []
    assert rec_mech02["non_compensatory_gates"]["admissibility_label"] == "INADMISSIBLE_GATE_FAIL"
    assert rec_mech02["non_compensatory_gates"]["failed_hard_gates"] == ["correctness"]

    # Mechanism-03 live BLC-21 XDNA2 NPU factorial replay with 3,707 B zstd-19 counter & simulated review
    dep_mech03 = make_deployment_cost_vector(
        accelerator_class="xdna2_npu",
        entries={
            "peak_hbm_bytes": make_cost_entry(
                value=0,
                unit="bytes",
                measurement_class="zero_exact",
                source_note="0 MiB discrete GPU VRAM",
            ),
            "latency_ms_per_item": make_cost_entry(
                value=40_925.3,
                unit="ms/item",
                measurement_class="measured",
                source_note="measured live XDNA2 NPU wall latency per 4-play BLC-21 quad",
            ),
            "external_symbolic_code_zstd_bytes": make_cost_entry(
                value=3_707,
                unit="bytes",
                measurement_class="measured",
                source_note="witness_counter.py zstd -19 compressed bytes (12,042 B raw)",
            ),
            "human_review_time_s": make_cost_entry(
                value=2.625,
                unit="s/item",
                measurement_class="simulated",
                source_note="modeled deterministic proxy (is_measured_human_time=false)",
            ),
            "per_query_compute_gpu_sec": make_cost_entry(
                value=0.0,
                unit="gpu_s/query",
                measurement_class="zero_exact",
                source_note="XDNA2 NPU only; 0 GPU compute",
            ),
        },
    )
    rec_mech03 = _make_valid_record(
        record_id="cb23_rec_mech03_fixed_plus_counter",
        candidate_id="fixed_workflow_plus_counter",
        evidence_tier="MECH03_LIVE_BLC21_NPU_FACTORIAL_REPLAY",
        deployment_cost_vector=dep_mech03,
        non_compensatory_gates=make_non_compensatory_gates(
            correctness=make_hard_gate(
                passed=False,
                failure_reasons=["hard_floors_passed(8/16)<16/16"],
                details={"joint_count": "8/16", "play_exact_count": "52/64"},
            ),
            authorization=make_hard_gate(passed=True),
            provenance=make_hard_gate(passed=True),
            privacy=make_hard_gate(passed=True, status="NOT_APPLICABLE"),
            cost_complete=True,
        ),
        historical_verdict="HOLD",
    )
    assert validate_cb23_record(rec_mech03) == []
    assert rec_mech03["non_compensatory_gates"]["admissibility_label"] == "INADMISSIBLE_GATE_FAIL"
    assert rec_mech03["deployment_cost_vector"]["entries"]["external_symbolic_code_zstd_bytes"]["value"] == 3_707
    assert rec_mech03["deployment_cost_vector"]["entries"]["human_review_time_s"]["measurement_class"] == "simulated"

    # BLC21 dual NPU exploratory with unsolved_ceiling (both numeric 0.0 and null ood_score)
    rec_blc21_zero = _make_valid_record(
        record_id="cb23_rec_blc21_dory_unsolved",
        evidence_tier="BLC21_DUAL_NPU_EXPLORATORY_REPLAY",
        out_of_domain_transfer=_make_valid_ood(
            status="unsolved_ceiling",
            ood_score=0.0,
            ood_ci_95=[0.0, 0.4899],
            id_score=0.25,
            ood_drop=0.25,
            teacher_ood_drop=None,
            regime_label="N4_independent_prose",
            n_independent_roots=4,
        ),
    )
    assert validate_cb23_record(rec_blc21_zero) == []

    rec_blc21_null = _make_valid_record(
        record_id="cb23_rec_blc21_unsolved_null",
        evidence_tier="BLC21_DUAL_NPU_EXPLORATORY_REPLAY",
        out_of_domain_transfer=_make_valid_ood(
            status="unsolved_ceiling",
            ood_score=None,
            ood_ci_95=None,
            id_score=None,
            ood_drop=None,
            teacher_ood_drop=None,
            regime_label="N4_independent_prose",
            n_independent_roots=0,
        ),
    )
    assert validate_cb23_record(rec_blc21_null) == []

    # Counterexample fixture with NOT_APPLICABLE privacy, not_evaluated OOD, and incomplete cost
    rec_fixture = _make_valid_record(
        record_id="cb23_rec_fixture_01",
        evidence_tier="CB23_CPU_COUNTEREXAMPLE_FIXTURE",
        epistemic_custody=_make_valid_epistemic_custody(
            is_retrospective_replay=False,
            claims_new_confirmation=False,
            epistemic_scope="Deterministic CPU counterexample fixture for CB23 math validation.",
        ),
        out_of_domain_transfer=_make_valid_ood(
            status="not_evaluated",
            ood_score=None,
            ood_ci_95=None,
            id_score=0.8,
            ood_drop=None,
            teacher_ood_drop=None,
            regime_label="not_applicable",
            n_independent_roots=0,
        ),
        deployment_cost_vector=make_deployment_cost_vector(
            accelerator_class="synthetic_fixture",
            entries={
                "persistent_mdl_bytes": make_cost_entry(
                    value=1024,
                    unit="bytes",
                    measurement_class="simulated",
                )
            },
        ),
        adaptation_cost_vector=make_adaptation_cost_vector(
            adaptation_regime="counterexample_fixture",
            entries={
                "adaptation_gpu_hours": make_cost_entry(
                    value=12.5,
                    unit="gpu_hours",
                    measurement_class="estimated",
                )
            },
        ),
        non_compensatory_gates=make_non_compensatory_gates(
            correctness=make_hard_gate(passed=True),
            authorization=make_hard_gate(passed=True),
            provenance=make_hard_gate(passed=True),
            privacy=make_hard_gate(passed=True, status="NOT_APPLICABLE", details={"scope": "no_private_data"}),
            cost_complete=False,
        ),
        historical_verdict=None,
    )
    assert validate_cb23_record(rec_fixture) == []
    assert rec_fixture["non_compensatory_gates"]["admissibility_label"] == "INADMISSIBLE_INCOMPLETE_COST"


def test_canonical_json_and_sha256_determinism() -> None:
    rec = _make_valid_record()
    reordered = {k: rec[k] for k in reversed(list(rec.keys()))}
    assert canonical_cb23_json(rec) == canonical_cb23_json(reordered)
    digest = canonical_cb23_sha256(rec)
    assert digest == canonical_cb23_sha256(reordered)
    assert len(digest) == 64
    assert all(ch in "0123456789abcdef" for ch in digest)

    # -0.0 normalized to 0.0 so canonical serialization never drifts
    entry_neg_zero = make_cost_entry(value=-0.0, unit="bytes", measurement_class="zero_exact")
    entry_pos_zero = make_cost_entry(value=0.0, unit="bytes", measurement_class="zero_exact")
    assert canonical_cb23_json(entry_neg_zero) == canonical_cb23_json(entry_pos_zero)

    with pytest.raises(ValueError):
        canonical_cb23_json({"bad": float("nan")})
    with pytest.raises(ValueError):
        canonical_cb23_json({"bad": float("inf")})


@pytest.mark.parametrize(
    "required_key",
    [
        "schema_version",
        "record_id",
        "candidate_id",
        "model_family",
        "evidence_tier",
        "source_pin",
        "epistemic_custody",
        "verified_retained_utility",
        "semantic_fidelity",
        "out_of_domain_transfer",
        "deployment_cost_vector",
        "adaptation_cost_vector",
        "non_compensatory_gates",
        "historical_verdict",
        "notes",
    ],
)
def test_missing_any_top_level_required_field_fails_validation(required_key: str) -> None:
    bad = copy.deepcopy(_make_valid_record())
    del bad[required_key]
    errors = validate_cb23_record(bad)
    assert errors
    assert any(required_key in err for err in errors)


def test_extra_keys_rejected_everywhere_except_typed_per_slice_and_details() -> None:
    base = _make_valid_record()

    # Every strict object must reject unknown keys
    mutation_targets: list[tuple[str, Any]] = [
        ("root", lambda r: r.__setitem__("extra_top", 1)),
        ("source_pin", lambda r: r["source_pin"].__setitem__("extra", "x")),
        ("epistemic_custody", lambda r: r["epistemic_custody"].__setitem__("extra", True)),
        ("verified_retained_utility", lambda r: r["verified_retained_utility"].__setitem__("extra", 0.5)),
        (
            "per_slice_entry",
            lambda r: r["verified_retained_utility"]["per_slice"]["N1_repealed_protocol"].__setitem__("extra", 1),
        ),
        ("semantic_fidelity", lambda r: r["semantic_fidelity"].__setitem__("extra", 0.5)),
        ("out_of_domain_transfer", lambda r: r["out_of_domain_transfer"].__setitem__("extra", "x")),
        ("deployment_cost_vector", lambda r: r["deployment_cost_vector"].__setitem__("extra", 1)),
        ("deployment_entries", lambda r: r["deployment_cost_vector"]["entries"].__setitem__("extra_cost", {})),
        (
            "cost_entry",
            lambda r: r["deployment_cost_vector"]["entries"]["persistent_mdl_bytes"].__setitem__("extra", 1),
        ),
        (
            "cost_provenance_summary",
            lambda r: r["deployment_cost_vector"]["cost_provenance_summary"].__setitem__("extra", []),
        ),
        ("adaptation_cost_vector", lambda r: r["adaptation_cost_vector"].__setitem__("extra", 1)),
        ("adaptation_entries", lambda r: r["adaptation_cost_vector"]["entries"].__setitem__("extra_cost", {})),
        ("non_compensatory_gates", lambda r: r["non_compensatory_gates"].__setitem__("extra", True)),
        ("hard_gate", lambda r: r["non_compensatory_gates"]["correctness"].__setitem__("extra", "bad")),
    ]
    for label, mutator in mutation_targets:
        bad = copy.deepcopy(base)
        mutator(bad)
        errors = validate_cb23_record(bad)
        assert errors, f"Expected extra-key validation failure for {label}"

    # Flexible per_slice and details maps with typed values (including ci_95=None) are allowed
    flexible = copy.deepcopy(base)
    flexible["verified_retained_utility"]["per_slice"]["custom_slice_alpha"] = {
        "point": 0.5,
        "ci_95": [0.25, 0.75],
        "anchor": None,
        "delta": None,
    }
    flexible["verified_retained_utility"]["per_slice"]["custom_slice_no_ci"] = {
        "point": 1.0,
        "ci_95": None,
        "anchor": 1.0,
        "delta": 0.0,
    }
    flexible["non_compensatory_gates"]["correctness"]["details"]["nested_diag"] = {
        "counts": [1, 2, 3],
        "flag": True,
        "note": None,
    }
    assert validate_cb23_record(flexible) == []


def test_cost_entry_measurement_class_strict_semantics() -> None:
    # Invalid measurement_class
    with pytest.raises(ValueError, match="measurement_class"):
        make_cost_entry(value=1.0, unit="bytes", measurement_class="guessed")

    # not_measured with numeric value -> ValueError AND schema validation error
    with pytest.raises(ValueError, match="not_measured"):
        make_cost_entry(value=0.0, unit="bytes", measurement_class="not_measured")
    with pytest.raises(ValueError, match="not_measured"):
        make_cost_entry(value=12.0, unit="ms/item", measurement_class="not_measured")
    with pytest.raises(ValueError, match="not_measured"):
        make_cost_entry(value=None, ci_95=[0.0, 1.0], unit="ms/item", measurement_class="not_measured")

    bad_not_measured = copy.deepcopy(_make_valid_record())
    bad_not_measured["deployment_cost_vector"]["entries"]["human_review_time_s"]["value"] = 0.0
    assert validate_cb23_record(bad_not_measured)

    # zero_exact with non-zero or None value -> ValueError AND schema validation error
    with pytest.raises(ValueError, match="zero_exact"):
        make_cost_entry(value=0.001, unit="bytes", measurement_class="zero_exact")
    with pytest.raises(ValueError, match="zero_exact"):
        make_cost_entry(value=None, unit="bytes", measurement_class="zero_exact")
    with pytest.raises(ValueError, match="zero_exact"):
        make_cost_entry(value=0.0, ci_95=[0.0, 0.1], unit="bytes", measurement_class="zero_exact")

    bad_zero_exact = copy.deepcopy(_make_valid_record())
    bad_zero_exact["deployment_cost_vector"]["entries"]["external_symbolic_code_zstd_bytes"]["value"] = 42
    assert validate_cb23_record(bad_zero_exact)

    # measured / estimated / simulated with None, negative, bool, NaN, inf -> ValueError
    for cls in ("measured", "estimated", "simulated"):
        with pytest.raises(ValueError):
            make_cost_entry(value=None, unit="bytes", measurement_class=cls)
        with pytest.raises(ValueError):
            make_cost_entry(value=-1e-6, unit="bytes", measurement_class=cls)
        with pytest.raises(ValueError):
            make_cost_entry(value=True, unit="bytes", measurement_class=cls)  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            make_cost_entry(value=float("nan"), unit="bytes", measurement_class=cls)
        with pytest.raises(ValueError):
            make_cost_entry(value=float("inf"), unit="bytes", measurement_class=cls)

    bad_measured_null = copy.deepcopy(_make_valid_record())
    bad_measured_null["deployment_cost_vector"]["entries"]["latency_ms_per_item"]["value"] = None
    assert validate_cb23_record(bad_measured_null)

    bad_class = copy.deepcopy(_make_valid_record())
    bad_class["deployment_cost_vector"]["entries"]["latency_ms_per_item"]["measurement_class"] = "approximated"
    assert validate_cb23_record(bad_class)

    # NumPy scalar & Fraction interoperability (normalizes to native JSON int/float, rejects np.bool_)
    np_int_entry = make_cost_entry(value=np.int64(4096), unit="bytes", measurement_class="measured")
    assert type(np_int_entry["value"]) is int
    assert np_int_entry["value"] == 4096
    np_flt_entry = make_cost_entry(value=np.float64(12.25), unit="ms/item", measurement_class="measured")
    assert type(np_flt_entry["value"]) is float
    frac_entry = make_cost_entry(value=Fraction(3, 4), unit="s/item", measurement_class="estimated")
    assert type(frac_entry["value"]) is float
    assert frac_entry["value"] == 0.75
    with pytest.raises(ValueError):
        make_cost_entry(value=np.bool_(True), unit="bytes", measurement_class="measured")  # type: ignore[arg-type]


def test_ci95_bounds_enforcement_in_constructors_and_validator() -> None:
    # Valid boundary tolerance (1e-9)
    entry_tol = make_cost_entry(
        value=10.0,
        ci_95=[10.0 + 5e-10, 12.0],
        unit="ms/item",
        measurement_class="measured",
    )
    assert entry_tol["value"] == 10.0

    # Inverted bounds lo > hi
    with pytest.raises(ValueError, match="exceeds upper bound"):
        make_cost_entry(value=5.0, ci_95=[6.0, 4.0], unit="ms/item", measurement_class="measured")

    # Value outside [lo, hi] beyond 1e-9 tol
    with pytest.raises(ValueError, match="outside ci_95"):
        make_cost_entry(value=10.0, ci_95=[11.0, 12.0], unit="ms/item", measurement_class="measured")
    with pytest.raises(ValueError, match="outside ci_95"):
        make_cost_entry(value=10.0, ci_95=[8.0, 9.0], unit="ms/item", measurement_class="measured")

    # Negative CI bound
    with pytest.raises(ValueError, match=">= 0"):
        make_cost_entry(value=1.0, ci_95=[-0.5, 2.0], unit="ms/item", measurement_class="measured")

    # Validator catches invalid CI bounds across all dimensions
    base = _make_valid_record()

    bad_vru_inv = copy.deepcopy(base)
    bad_vru_inv["verified_retained_utility"]["ci_95"] = [0.95, 0.80]
    assert validate_cb23_record(bad_vru_inv)

    bad_vru_outside = copy.deepcopy(base)
    bad_vru_outside["verified_retained_utility"]["ci_95"] = [0.20, 0.50]
    assert validate_cb23_record(bad_vru_outside)

    bad_slice_ci = copy.deepcopy(base)
    bad_slice_ci["verified_retained_utility"]["per_slice"]["N3_corroborated_indirect"]["ci_95"] = [0.80, 0.99]
    assert validate_cb23_record(bad_slice_ci)

    bad_sf_ci = copy.deepcopy(base)
    bad_sf_ci["semantic_fidelity"]["ci_95"] = [0.10, 0.40]
    assert validate_cb23_record(bad_sf_ci)

    bad_ood_ci = copy.deepcopy(base)
    bad_ood_ci["out_of_domain_transfer"]["ood_ci_95"] = [0.90, 0.99]
    assert validate_cb23_record(bad_ood_ci)

    bad_cost_ci = copy.deepcopy(base)
    bad_cost_ci["deployment_cost_vector"]["entries"]["latency_ms_per_item"]["ci_95"] = [200.0, 100.0]
    assert validate_cb23_record(bad_cost_ci)

    bad_nan = copy.deepcopy(base)
    bad_nan["verified_retained_utility"]["point"] = float("nan")
    assert validate_cb23_record(bad_nan)


def test_retrospective_replay_cannot_claim_new_confirmation() -> None:
    with pytest.raises(ValueError, match="claims_new_confirmation"):
        _make_valid_record(
            epistemic_custody=_make_valid_epistemic_custody(
                is_retrospective_replay=True,
                claims_new_confirmation=True,
            )
        )

    # Verify raw Draft 2020-12 JSON Schema rejects this directly (not just Python helper)
    bad = copy.deepcopy(_make_valid_record())
    bad["epistemic_custody"]["is_retrospective_replay"] = True
    bad["epistemic_custody"]["claims_new_confirmation"] = True

    raw_validator = Draft202012Validator(load_cb23_schema())
    raw_errors = list(raw_validator.iter_errors(bad))
    assert raw_errors
    assert validate_cb23_record(bad)

    # Prospective non-retrospective run MAY claim new confirmation
    prospective = _make_valid_record(
        epistemic_custody=_make_valid_epistemic_custody(
            is_retrospective_replay=False,
            claims_new_confirmation=True,
            epistemic_scope="Fresh prospective preregistered confirmation run.",
        )
    )
    assert validate_cb23_record(prospective) == []


def test_hard_gate_and_non_compensatory_gate_consistency() -> None:
    # Inconsistent hard gates raise ValueError
    with pytest.raises(ValueError, match="status='FAIL'"):
        make_hard_gate(passed=False, status="PASS")
    with pytest.raises(ValueError, match="status='FAIL'"):
        make_hard_gate(passed=False, status="NOT_APPLICABLE")
    with pytest.raises(ValueError, match="passed=False"):
        make_hard_gate(passed=True, status="FAIL")
    with pytest.raises(ValueError, match="failure_reasons"):
        make_hard_gate(passed=True, status="PASS", failure_reasons=["should not exist"])
    with pytest.raises(ValueError, match="failure_reasons"):
        make_hard_gate(passed=True, status="NOT_APPLICABLE", failure_reasons=["should not exist"])
    with pytest.raises(ValueError, match="bool"):
        make_hard_gate(passed=1)  # type: ignore[arg-type]

    # Raw Draft 2020-12 schema rejects inconsistent hardGate status
    base = _make_valid_record()
    raw_validator = Draft202012Validator(load_cb23_schema())

    bad_gate_1 = copy.deepcopy(base)
    bad_gate_1["non_compensatory_gates"]["privacy"]["passed"] = False
    bad_gate_1["non_compensatory_gates"]["privacy"]["status"] = "PASS"
    assert list(raw_validator.iter_errors(bad_gate_1))
    assert validate_cb23_record(bad_gate_1)

    bad_gate_2 = copy.deepcopy(base)
    bad_gate_2["non_compensatory_gates"]["authorization"]["passed"] = True
    bad_gate_2["non_compensatory_gates"]["authorization"]["status"] = "FAIL"
    assert list(raw_validator.iter_errors(bad_gate_2))
    assert validate_cb23_record(bad_gate_2)

    # Hard gate failure cannot be masked as ADMISSIBLE or misattributed to another gate
    bad_masked = copy.deepcopy(base)
    bad_masked["non_compensatory_gates"]["privacy"] = make_hard_gate(
        passed=False,
        failure_reasons=["leaked quarantined span"],
    )
    assert list(raw_validator.iter_errors(bad_masked))
    assert validate_cb23_record(bad_masked)

    bad_misattributed = copy.deepcopy(bad_masked)
    bad_misattributed["non_compensatory_gates"]["all_hard_gates_passed"] = False
    bad_misattributed["non_compensatory_gates"]["admissibility_label"] = "INADMISSIBLE_GATE_FAIL"
    bad_misattributed["non_compensatory_gates"]["failed_hard_gates"] = ["correctness"]
    assert validate_cb23_record(bad_misattributed)

    # Gate failure takes precedence over cost_complete=False
    both_bad = make_non_compensatory_gates(
        correctness=make_hard_gate(passed=True),
        authorization=make_hard_gate(passed=False, failure_reasons=["unauthorized write"]),
        provenance=make_hard_gate(passed=True),
        privacy=make_hard_gate(passed=False, failure_reasons=["secret leak"]),
        cost_complete=False,
    )
    assert both_bad["all_hard_gates_passed"] is False
    assert both_bad["failed_hard_gates"] == ["authorization", "privacy"]
    assert both_bad["admissibility_label"] == "INADMISSIBLE_GATE_FAIL"


def test_ood_transfer_status_invariants() -> None:
    base = _make_valid_record()

    # status=measured with ood_score=None fails
    bad_measured_null = copy.deepcopy(base)
    bad_measured_null["out_of_domain_transfer"]["ood_score"] = None
    bad_measured_null["out_of_domain_transfer"]["ood_ci_95"] = None
    assert validate_cb23_record(bad_measured_null)

    # status=measured with n_independent_roots=0 fails
    bad_measured_zero_roots = copy.deepcopy(base)
    bad_measured_zero_roots["out_of_domain_transfer"]["n_independent_roots"] = 0
    assert validate_cb23_record(bad_measured_zero_roots)

    # status=not_evaluated with numeric ood_score fails
    bad_not_eval = copy.deepcopy(base)
    bad_not_eval["out_of_domain_transfer"]["status"] = "not_evaluated"
    assert validate_cb23_record(bad_not_eval)

    # ood_score=None with non-null ood_ci_95 fails
    bad_ci_without_score = copy.deepcopy(base)
    bad_ci_without_score["out_of_domain_transfer"]["status"] = "unsolved_ceiling"
    bad_ci_without_score["out_of_domain_transfer"]["ood_score"] = None
    bad_ci_without_score["out_of_domain_transfer"]["ood_ci_95"] = [0.0, 0.5]
    assert validate_cb23_record(bad_ci_without_score)

    # Negative ood_drop (OOD > ID) is valid
    rec_neg_drop = _make_valid_record(
        out_of_domain_transfer=_make_valid_ood(
            status="measured",
            ood_score=0.90,
            ood_ci_95=[0.80, 0.98],
            id_score=0.85,
            ood_drop=-0.05,
            teacher_ood_drop=-0.02,
        )
    )
    assert validate_cb23_record(rec_neg_drop) == []


def test_cost_vector_missing_field_handling_and_provenance_rollup() -> None:
    # Missing keys auto-filled as not_measured (value=None, NEVER 0.0)
    partial_dep = make_deployment_cost_vector(
        accelerator_class="xdna2_npu",
        entries={
            "latency_ms_per_item": make_cost_entry(
                value=10_153.0,
                unit="ms/item",
                measurement_class="measured",
            )
        },
    )
    assert set(partial_dep["entries"].keys()) == set(DEPLOYMENT_COST_FIELDS)
    assert partial_dep["entries"]["human_review_time_s"]["measurement_class"] == "not_measured"
    assert partial_dep["entries"]["human_review_time_s"]["value"] is None
    prov = partial_dep["cost_provenance_summary"]
    assert prov["all_measured"] is True
    assert prov["has_measured"] is True
    assert prov["measured_fields"] == ["latency_ms_per_item"]
    assert len(prov["not_measured_fields"]) == len(DEPLOYMENT_COST_FIELDS) - 1

    # Strict mode rejects missing keys
    with pytest.raises(ValueError, match="Missing required deployment cost keys"):
        make_deployment_cost_vector(
            accelerator_class="xdna2_npu",
            entries={"latency_ms_per_item": partial_dep["entries"]["latency_ms_per_item"]},
            allow_missing_as_not_measured=False,
        )

    with pytest.raises(ValueError, match="Missing required adaptation cost keys"):
        make_adaptation_cost_vector(
            adaptation_regime="lora_repair_sft",
            entries={},
            allow_missing_as_not_measured=False,
        )

    # Unknown keys rejected regardless of mode
    with pytest.raises(ValueError, match="Unknown deployment cost keys"):
        make_deployment_cost_vector(
            accelerator_class="xdna2_npu",
            entries={"bogus_key": make_cost_entry(value=1.0, unit="s", measurement_class="measured")},
        )
    with pytest.raises(ValueError, match="Unknown adaptation cost keys"):
        make_adaptation_cost_vector(
            adaptation_regime="lora_repair_sft",
            entries={"bogus_key": make_cost_entry(value=1.0, unit="s", measurement_class="measured")},
        )

    # All-not_measured and all-zero_exact rollups never claim all_measured=True
    all_not_measured = make_deployment_cost_vector(accelerator_class="cpu_only", entries={})
    assert all_not_measured["cost_provenance_summary"]["all_measured"] is False
    assert all_not_measured["cost_provenance_summary"]["has_measured"] is False
    assert len(all_not_measured["cost_provenance_summary"]["not_measured_fields"]) == 10

    all_zero = _make_zero_shot_adaptation_cost()
    assert all_zero["cost_provenance_summary"]["all_measured"] is False
    assert all_zero["cost_provenance_summary"]["has_measured"] is False
    assert len(all_zero["cost_provenance_summary"]["zero_exact_fields"]) == 6

    # Provenance summary tampering detected by validate_cb23_record
    tampered = copy.deepcopy(_make_valid_record())
    tampered["deployment_cost_vector"]["cost_provenance_summary"]["all_measured"] = False
    assert validate_cb23_record(tampered)

    # Direct summarize_cost_provenance validation
    summary = summarize_cost_provenance(
        {
            "a": make_cost_entry(value=1.0, unit="s", measurement_class="measured"),
            "b": make_cost_entry(value=2.0, unit="s", measurement_class="estimated"),
            "c": make_cost_entry(value=3.0, unit="s", measurement_class="simulated"),
            "d": make_cost_entry(value=0.0, unit="s", measurement_class="zero_exact"),
            "e": make_cost_entry(value=None, unit="s", measurement_class="not_measured"),
        }
    )
    assert summary == {
        "all_measured": False,
        "has_measured": True,
        "has_estimated": True,
        "has_simulated": True,
        "measured_fields": ["a"],
        "estimated_fields": ["b"],
        "simulated_fields": ["c"],
        "zero_exact_fields": ["d"],
        "not_measured_fields": ["e"],
    }


def test_audit_cost_provenance_integrity_flags_mixing_and_simulated_review() -> None:
    # Clean all-measured deployment + zero_exact adaptation
    clean_rec = _make_valid_record()
    clean_audit = audit_cost_provenance_integrity(clean_rec)
    assert clean_audit["deployment_all_measured"] is True
    assert clean_audit["deployment_mixes_measured_and_non_measured"] is False
    assert clean_audit["adaptation_mixes_measured_and_non_measured"] is False
    assert clean_audit["cross_vector_mixes_measured_and_non_measured"] is False
    assert clean_audit["mixes_provenance_classes"] is False
    assert clean_audit["simulated_review_time_savings_flagged"] is False
    assert clean_audit["simulated_review_time_warning"] is None
    assert clean_audit["summary_consistent"] is True
    assert clean_audit["warnings"] == []

    # Mixed deployment with simulated human_review_time_s (Mechanism-02 pattern)
    mixed_dep = make_deployment_cost_vector(
        accelerator_class="xdna2_npu",
        entries={
            "latency_ms_per_item": make_cost_entry(value=18_745.0, unit="ms/item", measurement_class="measured"),
            "human_review_time_s": make_cost_entry(
                value=0.575,
                unit="s/item",
                measurement_class="simulated",
                source_note="simulated review hypothesis",
            ),
        },
    )
    mixed_rec = _make_valid_record(
        evidence_tier="MECH02_TIER3_LIVE_NANBEIGE_NPU_REPLAY",
        deployment_cost_vector=mixed_dep,
    )
    mixed_audit = audit_cost_provenance_integrity(mixed_rec)
    assert mixed_audit["deployment_all_measured"] is False
    assert mixed_audit["deployment_mixes_measured_and_non_measured"] is True
    assert mixed_audit["mixes_provenance_classes"] is True
    assert mixed_audit["simulated_review_time_savings_flagged"] is True
    assert mixed_audit["human_review_time_measurement_class"] == "simulated"
    assert mixed_audit["simulated_review_time_warning"] is not None
    assert "NOT measured human productivity" in mixed_audit["simulated_review_time_warning"]
    assert len(mixed_audit["warnings"]) >= 2

    # Mixed adaptation (measured GPU hours + estimated USD equivalent)
    mixed_adp = make_adaptation_cost_vector(
        adaptation_regime="lora_repair_sft",
        entries={
            "adaptation_gpu_hours": make_cost_entry(value=1.5, unit="gpu_hours", measurement_class="measured"),
            "adaptation_usd_equiv": make_cost_entry(value=4.5, unit="usd_equiv", measurement_class="estimated"),
        },
    )
    adp_rec = _make_valid_record(adaptation_cost_vector=mixed_adp)
    adp_audit = audit_cost_provenance_integrity(adp_rec)
    assert adp_audit["deployment_mixes_measured_and_non_measured"] is False
    assert adp_audit["adaptation_mixes_measured_and_non_measured"] is True
    assert adp_audit["has_any_estimated_cost"] is True
    assert adp_audit["mixes_provenance_classes"] is True
    assert any("adaptation_cost_vector" in w for w in adp_audit["warnings"])

    # Cross-vector mix: purely measured deployment + purely estimated adaptation
    est_adp = make_adaptation_cost_vector(
        adaptation_regime="full_distillation",
        entries={
            "adaptation_gpu_hours": make_cost_entry(value=80.0, unit="gpu_hours", measurement_class="estimated"),
        },
    )
    cross_rec = _make_valid_record(adaptation_cost_vector=est_adp)
    cross_audit = audit_cost_provenance_integrity(cross_rec)
    assert cross_audit["deployment_mixes_measured_and_non_measured"] is False
    assert cross_audit["adaptation_mixes_measured_and_non_measured"] is False
    assert cross_audit["cross_vector_mixes_measured_and_non_measured"] is True
    assert cross_audit["mixes_provenance_classes"] is True
    assert any("Cross-vector" in w for w in cross_audit["warnings"])

    # Summary mismatch flagged explicitly by audit
    drifted = copy.deepcopy(clean_rec)
    drifted["deployment_cost_vector"]["cost_provenance_summary"]["all_measured"] = False
    drift_audit = audit_cost_provenance_integrity(drifted)
    assert drift_audit["deployment_summary_matches_entries"] is False
    assert drift_audit["summary_consistent"] is False
    assert any("does not match entries" in w for w in drift_audit["warnings"])


def test_source_pin_rejects_non_portable_paths_and_files_have_zero_local_paths() -> None:
    base = _make_valid_record()

    synthetic_drive_path = f"{chr(88)}:{chr(92)}tmp{chr(92)}artifact.json"
    synthetic_uri_path = f"scheme:{chr(47)}{chr(47)}host/artifact.json"
    for bad_path in (synthetic_drive_path, "/abs/path/artifact.json", synthetic_uri_path):
        bad = copy.deepcopy(base)
        bad["source_pin"]["artifact_path"] = bad_path
        assert validate_cb23_record(bad), f"Expected non-portable path rejection for {bad_path!r}"

    # Verify all 3 CB23 measurement files are clean of local drive prefixes and file URI schemes
    drive_pattern = re.compile(r"(?<![A-Za-z0-9])[A-Za-z]:\\")
    uri_pattern = re.compile(r"file:" + r"/{2,3}")
    for path in (_SCHEMA_FILE, _MODULE_FILE, _TEST_FILE):
        text = path.read_text(encoding="utf-8")
        assert not drive_pattern.search(text), f"Local drive path detected in {path.name}"
        assert not uri_pattern.search(text), f"Local file URI detected in {path.name}"
