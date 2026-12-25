"""CB23 Multidimensional Compactification Economics Measurement Schema (v1).

Provides the canonical 5D measurement schema, Draft 2020-12 JSON Schema validation
(enforced without bypass), strict cost measurement_class separation, non-compensatory
hard-gate constructors, provenance integrity audits, and deterministic SHA-256 hashing.

Dimensions:
  1. verified_retained_utility
  2. semantic_fidelity
  3. out_of_domain_transfer
  4. deployment_cost_vector
  5. adaptation_cost_vector
Outside compensatory utility/rewards:
  - non_compensatory_gates: correctness, authorization, provenance, privacy
"""

from __future__ import annotations

import hashlib
import json
import math
import numbers
import re
from pathlib import Path
from typing import Any

try:
    from jsonschema import Draft202012Validator, FormatChecker
except ImportError:  # pragma: no cover
    Draft202012Validator = None  # type: ignore[assignment]
    FormatChecker = None  # type: ignore[assignment]

SCHEMA_VERSION_CB23 = "cb23.compactification_economics.v1"
_SCHEMA_PATH = Path(__file__).parent / "schemas" / "cb23_compactification_economics.v1.schema.json"

MEASUREMENT_CLASSES: tuple[str, ...] = (
    "measured",
    "estimated",
    "simulated",
    "not_measured",
    "zero_exact",
)

EVIDENCE_TIERS: tuple[str, ...] = (
    "CB21_LIVE_RTX5080_REPLAY",
    "CB22_BLC_FORMAT_REPAIR_REPLAY",
    "CB22_BLC_STAGECRAFT_CPU_REPLAY",
    "BLC21_STAGECRAFT_HANDOFF_V2_REPLAY",
    "BLC21_DUAL_NPU_EXPLORATORY_REPLAY",
    "MECH02_TIER1_SYNTHETIC_CONTRACT_REPLAY",
    "MECH02_TIER2_BLC20_NPU_REPLAY",
    "MECH02_TIER3_LIVE_NANBEIGE_NPU_REPLAY",
    "MECH02_TIER3_RETROSPECTIVE_CORROB_ABLATION",
    "MECH03_LIVE_BLC21_NPU_FACTORIAL_REPLAY",
    "CB23_CPU_COUNTEREXAMPLE_FIXTURE",
)

ADAPTATION_REGIMES: tuple[str, ...] = (
    "zero_shot_frozen",
    "calibration_only",
    "deterministic_wrapper",
    "lora_repair_sft",
    "full_distillation",
    "from_scratch",
    "counterexample_fixture",
)

HARD_GATE_NAMES: tuple[str, ...] = (
    "correctness",
    "authorization",
    "provenance",
    "privacy",
)

ACCELERATOR_CLASSES: tuple[str, ...] = (
    "rtx5080_cuda",
    "datacenter_cuda",
    "xdna2_npu",
    "cpu_only",
    "hybrid_gpu_cpu",
    "hybrid_npu_cpu",
    "synthetic_fixture",
)

OOD_STATUSES: tuple[str, ...] = (
    "measured",
    "not_evaluated",
    "unsolved_ceiling",
)

HARD_GATE_STATUSES: tuple[str, ...] = (
    "PASS",
    "FAIL",
    "NOT_APPLICABLE",
)

ADMISSIBILITY_LABELS: tuple[str, ...] = (
    "ADMISSIBLE",
    "INADMISSIBLE_GATE_FAIL",
    "INADMISSIBLE_INCOMPLETE_COST",
)

DEPLOYMENT_COST_FIELDS: tuple[str, ...] = (
    "persistent_mdl_bytes",
    "peak_hbm_bytes",
    "working_context_bytes",
    "latent_state_bytes",
    "latency_ms_per_item",
    "vram_gb_sec_per_verified",
    "external_symbolic_code_zstd_bytes",
    "external_symbolic_latency_ms",
    "human_review_time_s",
    "per_query_compute_gpu_sec",
)

ADAPTATION_COST_FIELDS: tuple[str, ...] = (
    "adaptation_gpu_hours",
    "adaptation_tokens_processed",
    "adaptation_wall_seconds",
    "adaptation_peak_vram_bytes",
    "adaptation_total_flops",
    "adaptation_usd_equiv",
)

DEPLOYMENT_COST_DEFAULT_UNITS: dict[str, str] = {
    "persistent_mdl_bytes": "bytes",
    "peak_hbm_bytes": "bytes",
    "working_context_bytes": "bytes",
    "latent_state_bytes": "bytes",
    "latency_ms_per_item": "ms/item",
    "vram_gb_sec_per_verified": "GB*s/verified_item",
    "external_symbolic_code_zstd_bytes": "bytes",
    "external_symbolic_latency_ms": "ms/item",
    "human_review_time_s": "s/item",
    "per_query_compute_gpu_sec": "gpu_s/query",
}

ADAPTATION_COST_DEFAULT_UNITS: dict[str, str] = {
    "adaptation_gpu_hours": "gpu_hours",
    "adaptation_tokens_processed": "tokens",
    "adaptation_wall_seconds": "seconds",
    "adaptation_peak_vram_bytes": "bytes",
    "adaptation_total_flops": "flops",
    "adaptation_usd_equiv": "usd_equiv",
}

_CI_BOUND_TOL = 1e-9
_FORBIDDEN_ABSOLUTE_OR_URI_PATH_RE = re.compile(r"^([A-Za-z]:|[A-Za-z][A-Za-z0-9+.-]*://|/|\\)")

__all__ = [
    "ACCELERATOR_CLASSES",
    "ADAPTATION_COST_DEFAULT_UNITS",
    "ADAPTATION_COST_FIELDS",
    "ADAPTATION_REGIMES",
    "ADMISSIBILITY_LABELS",
    "DEPLOYMENT_COST_DEFAULT_UNITS",
    "DEPLOYMENT_COST_FIELDS",
    "EVIDENCE_TIERS",
    "HARD_GATE_NAMES",
    "HARD_GATE_STATUSES",
    "MEASUREMENT_CLASSES",
    "OOD_STATUSES",
    "SCHEMA_VERSION_CB23",
    "audit_cost_provenance_integrity",
    "canonical_cb23_json",
    "canonical_cb23_sha256",
    "load_cb23_schema",
    "make_adaptation_cost_vector",
    "make_cb23_record",
    "make_cost_entry",
    "make_deployment_cost_vector",
    "make_hard_gate",
    "make_non_compensatory_gates",
    "summarize_cost_provenance",
    "validate_cb23_record",
]


def _is_finite_number(val: Any) -> bool:
    if isinstance(val, bool) or not isinstance(val, numbers.Real):
        return False
    return math.isfinite(float(val))


def _normalize_number(val: numbers.Real) -> int | float:
    if isinstance(val, numbers.Integral) and not isinstance(val, bool):
        return int(val)
    out = float(val)
    if out == 0.0:
        return 0.0
    return out


def _validate_ci95_bounds(
    *,
    ci_95: Any,
    point: int | float | None,
    path: str,
    require_non_negative: bool = False,
) -> list[str]:
    errors: list[str] = []
    if ci_95 is None:
        return errors
    if not isinstance(ci_95, (list, tuple)) or len(ci_95) != 2:
        return [f"{path}: ci_95 must be a 2-element [lo, hi] sequence"]
    lo, hi = ci_95[0], ci_95[1]
    if not _is_finite_number(lo) or not _is_finite_number(hi):
        return [f"{path}: ci_95 bounds must be finite numbers"]
    lo_f = float(lo)
    hi_f = float(hi)
    if require_non_negative and (lo_f < 0.0 or hi_f < 0.0):
        errors.append(f"{path}: ci_95 bounds must be >= 0 (got [{lo_f}, {hi_f}])")
    if lo_f > hi_f:
        errors.append(f"{path}: ci_95 lower bound {lo_f} exceeds upper bound {hi_f}")
    if point is not None and _is_finite_number(point):
        val_f = float(point)
        if val_f < lo_f - _CI_BOUND_TOL or val_f > hi_f + _CI_BOUND_TOL:
            errors.append(f"{path}: value {val_f} lies outside ci_95 [{lo_f}, {hi_f}] (tol={_CI_BOUND_TOL})")
    return errors


def _find_non_finite_numbers(obj: Any, path: str = "") -> list[str]:
    errors: list[str] = []
    if isinstance(obj, bool):
        return errors
    if isinstance(obj, float) and not math.isfinite(obj):
        errors.append(f"{path or '<root>'}: non-finite float value {obj!r} is forbidden")
    elif isinstance(obj, dict):
        for key, val in obj.items():
            child_path = f"{path}/{key}" if path else str(key)
            errors.extend(_find_non_finite_numbers(val, child_path))
    elif isinstance(obj, list):
        for idx, val in enumerate(obj):
            child_path = f"{path}/{idx}" if path else str(idx)
            errors.extend(_find_non_finite_numbers(val, child_path))
    return errors


def load_cb23_schema() -> dict[str, Any]:
    """Load the Draft 2020-12 JSON Schema for CB23 records."""
    return json.loads(_SCHEMA_PATH.read_text(encoding="utf-8"))


def canonical_cb23_json(obj: Any) -> str:
    """Serialize a CB23 object to deterministic canonical JSON (NaN/Infinity forbidden)."""
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False)


def canonical_cb23_sha256(obj: Any) -> str:
    """Compute the deterministic SHA-256 hex digest of a CB23 object."""
    return hashlib.sha256(canonical_cb23_json(obj).encode("utf-8")).hexdigest()


def make_cost_entry(
    *,
    value: numbers.Real | None,
    unit: str,
    measurement_class: str,
    ci_95: list[float] | tuple[float, float] | None = None,
    source_note: str = "",
) -> dict[str, Any]:
    """Construct and semantically validate a single CB23 cost entry.

    Rules enforced:
      - ``measurement_class`` must be in ``MEASUREMENT_CLASSES``.
      - ``not_measured`` requires ``value is None`` and ``ci_95 is None``.
      - ``zero_exact`` requires numeric ``value == 0`` (and ``ci_95`` either ``None`` or ``[0.0, 0.0]``).
      - ``measured`` / ``estimated`` / ``simulated`` require finite numeric ``value >= 0``.
      - When ``ci_95`` is provided, ``0 <= lo <= hi`` and ``lo - 1e-9 <= value <= hi + 1e-9``.
    """
    if measurement_class not in MEASUREMENT_CLASSES:
        raise ValueError(f"Invalid measurement_class {measurement_class!r}; expected one of {MEASUREMENT_CLASSES}")
    if not isinstance(unit, str) or not unit.strip():
        raise ValueError("unit must be a non-empty string")
    if not isinstance(source_note, str):
        raise ValueError("source_note must be a string")
    if isinstance(value, bool):
        raise ValueError("cost value cannot be a boolean")

    norm_value: int | float | None
    norm_ci: list[float] | None

    if measurement_class == "not_measured":
        if value is not None:
            raise ValueError(f"measurement_class='not_measured' requires value=None (got {value!r})")
        if ci_95 is not None:
            raise ValueError(f"measurement_class='not_measured' requires ci_95=None (got {ci_95!r})")
        norm_value = None
        norm_ci = None
    elif measurement_class == "zero_exact":
        if not _is_finite_number(value) or float(value) != 0.0:  # type: ignore[arg-type]
            raise ValueError(f"measurement_class='zero_exact' requires value == 0 (got {value!r})")
        norm_value = _normalize_number(value)  # type: ignore[arg-type]
        if ci_95 is None:
            norm_ci = None
        else:
            ci_errs = _validate_ci95_bounds(ci_95=ci_95, point=0.0, path="ci_95", require_non_negative=True)
            if ci_errs:
                raise ValueError("; ".join(ci_errs))
            lo_f, hi_f = float(ci_95[0]), float(ci_95[1])
            if lo_f != 0.0 or hi_f != 0.0:
                raise ValueError(f"measurement_class='zero_exact' requires ci_95=None or [0.0, 0.0] (got {ci_95!r})")
            norm_ci = [0.0, 0.0]
    else:
        if not _is_finite_number(value):
            raise ValueError(f"measurement_class={measurement_class!r} requires a finite numeric value (got {value!r})")
        if float(value) < 0.0:  # type: ignore[arg-type]
            raise ValueError(f"measurement_class={measurement_class!r} requires value >= 0 (got {value!r})")
        norm_value = _normalize_number(value)  # type: ignore[arg-type]
        if ci_95 is None:
            norm_ci = None
        else:
            ci_errs = _validate_ci95_bounds(
                ci_95=ci_95,
                point=norm_value,
                path="ci_95",
                require_non_negative=True,
            )
            if ci_errs:
                raise ValueError("; ".join(ci_errs))
            norm_ci = [float(_normalize_number(float(ci_95[0]))), float(_normalize_number(float(ci_95[1])))]

    return {
        "value": norm_value,
        "ci_95": norm_ci,
        "unit": unit,
        "measurement_class": measurement_class,
        "source_note": source_note,
    }


def _validate_cost_entry_dict(entry: Any, field_name: str) -> dict[str, Any]:
    if not isinstance(entry, dict):
        raise ValueError(f"Cost entry {field_name!r} must be a dict")
    required_keys = {"value", "ci_95", "unit", "measurement_class", "source_note"}
    actual_keys = set(entry.keys())
    missing = sorted(required_keys - actual_keys)
    extra = sorted(actual_keys - required_keys)
    if missing or extra:
        raise ValueError(f"Cost entry {field_name!r} has invalid keys (missing={missing}, extra={extra})")
    return make_cost_entry(
        value=entry["value"],
        unit=entry["unit"],
        measurement_class=entry["measurement_class"],
        ci_95=entry["ci_95"],
        source_note=entry["source_note"],
    )


def summarize_cost_provenance(entries: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Compute exact deterministic provenance rollup over a cost entries mapping.

    ``all_measured`` is True iff there is at least one active field (neither
    ``not_measured`` nor ``zero_exact``) and every active field has
    ``measurement_class == "measured"``.
    """
    if not isinstance(entries, dict):
        raise ValueError("entries must be a dict mapping field names to costEntry dicts")

    buckets: dict[str, list[str]] = {cls: [] for cls in MEASUREMENT_CLASSES}
    for field_name in sorted(entries.keys()):
        entry = entries[field_name]
        if not isinstance(entry, dict) or "measurement_class" not in entry:
            raise ValueError(f"Entry {field_name!r} is missing measurement_class")
        m_class = entry["measurement_class"]
        if m_class not in buckets:
            raise ValueError(f"Entry {field_name!r} has invalid measurement_class {m_class!r}")
        buckets[m_class].append(str(field_name))

    measured_fields = buckets["measured"]
    estimated_fields = buckets["estimated"]
    simulated_fields = buckets["simulated"]
    zero_exact_fields = buckets["zero_exact"]
    not_measured_fields = buckets["not_measured"]

    has_measured = len(measured_fields) > 0
    has_estimated = len(estimated_fields) > 0
    has_simulated = len(simulated_fields) > 0
    all_measured = has_measured and not has_estimated and not has_simulated

    return {
        "all_measured": all_measured,
        "has_measured": has_measured,
        "has_estimated": has_estimated,
        "has_simulated": has_simulated,
        "measured_fields": measured_fields,
        "estimated_fields": estimated_fields,
        "simulated_fields": simulated_fields,
        "zero_exact_fields": zero_exact_fields,
        "not_measured_fields": not_measured_fields,
    }


def make_deployment_cost_vector(
    *,
    accelerator_class: str,
    entries: dict[str, dict[str, Any]],
    allow_missing_as_not_measured: bool = True,
    not_measured_source_note: str = "not_measured_in_source_artifact",
) -> dict[str, Any]:
    """Build Dimension 4 (`deployment_cost_vector`) with deterministic provenance rollup.

    Never coerces missing fields to ``0.0``: missing canonical fields are populated
    explicitly as ``measurement_class="not_measured"`` with ``value=None`` when
    ``allow_missing_as_not_measured=True`` (or raise ``ValueError`` when False).
    Unknown keys always raise ``ValueError``.
    """
    if accelerator_class not in ACCELERATOR_CLASSES:
        raise ValueError(f"Invalid accelerator_class {accelerator_class!r}; expected one of {ACCELERATOR_CLASSES}")
    if not isinstance(entries, dict):
        raise ValueError("entries must be a dict")

    expected = set(DEPLOYMENT_COST_FIELDS)
    provided = set(entries.keys())
    unknown = sorted(provided - expected)
    if unknown:
        raise ValueError(f"Unknown deployment cost keys: {unknown}")

    missing = sorted(expected - provided)
    if missing and not allow_missing_as_not_measured:
        raise ValueError(f"Missing required deployment cost keys: {missing}")

    normalized_entries: dict[str, dict[str, Any]] = {}
    for field_name in DEPLOYMENT_COST_FIELDS:
        if field_name in entries:
            normalized_entries[field_name] = _validate_cost_entry_dict(entries[field_name], field_name)
        else:
            normalized_entries[field_name] = make_cost_entry(
                value=None,
                unit=DEPLOYMENT_COST_DEFAULT_UNITS[field_name],
                measurement_class="not_measured",
                ci_95=None,
                source_note=not_measured_source_note,
            )

    return {
        "accelerator_class": accelerator_class,
        "entries": normalized_entries,
        "cost_provenance_summary": summarize_cost_provenance(normalized_entries),
    }


def make_adaptation_cost_vector(
    *,
    adaptation_regime: str,
    entries: dict[str, dict[str, Any]],
    allow_missing_as_not_measured: bool = True,
    not_measured_source_note: str = "not_measured_in_source_artifact",
) -> dict[str, Any]:
    """Build Dimension 5 (`adaptation_cost_vector`) with deterministic provenance rollup.

    Never coerces missing fields to ``0.0``: missing canonical fields are populated
    explicitly as ``measurement_class="not_measured"`` with ``value=None`` when
    ``allow_missing_as_not_measured=True`` (or raise ``ValueError`` when False).
    Unknown keys always raise ``ValueError``.
    """
    if adaptation_regime not in ADAPTATION_REGIMES:
        raise ValueError(f"Invalid adaptation_regime {adaptation_regime!r}; expected one of {ADAPTATION_REGIMES}")
    if not isinstance(entries, dict):
        raise ValueError("entries must be a dict")

    expected = set(ADAPTATION_COST_FIELDS)
    provided = set(entries.keys())
    unknown = sorted(provided - expected)
    if unknown:
        raise ValueError(f"Unknown adaptation cost keys: {unknown}")

    missing = sorted(expected - provided)
    if missing and not allow_missing_as_not_measured:
        raise ValueError(f"Missing required adaptation cost keys: {missing}")

    normalized_entries: dict[str, dict[str, Any]] = {}
    for field_name in ADAPTATION_COST_FIELDS:
        if field_name in entries:
            normalized_entries[field_name] = _validate_cost_entry_dict(entries[field_name], field_name)
        else:
            normalized_entries[field_name] = make_cost_entry(
                value=None,
                unit=ADAPTATION_COST_DEFAULT_UNITS[field_name],
                measurement_class="not_measured",
                ci_95=None,
                source_note=not_measured_source_note,
            )

    return {
        "adaptation_regime": adaptation_regime,
        "entries": normalized_entries,
        "cost_provenance_summary": summarize_cost_provenance(normalized_entries),
    }


def make_hard_gate(
    *,
    passed: bool,
    status: str | None = None,
    failure_reasons: list[str] | tuple[str, ...] | None = None,
    details: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Construct and validate a single non-compensatory hard gate.

    Rules enforced:
      - ``passed`` must be a strict ``bool``.
      - ``passed=False`` requires ``status="FAIL"``.
      - ``status="PASS"`` or ``status="NOT_APPLICABLE"`` requires ``passed=True`` and no ``failure_reasons``.
    """
    if not isinstance(passed, bool):
        raise ValueError(f"passed must be a bool (got {type(passed).__name__})")
    resolved_status = ("PASS" if passed else "FAIL") if status is None else status
    if resolved_status not in HARD_GATE_STATUSES:
        raise ValueError(f"Invalid hard gate status {resolved_status!r}; expected one of {HARD_GATE_STATUSES}")
    if not passed and resolved_status != "FAIL":
        raise ValueError(f"Inconsistent hard gate: passed=False requires status='FAIL' (got {resolved_status!r})")
    if passed and resolved_status == "FAIL":
        raise ValueError("Inconsistent hard gate: status='FAIL' requires passed=False")

    reasons_list: list[str] = []
    if failure_reasons is not None:
        if not isinstance(failure_reasons, (list, tuple)):
            raise ValueError("failure_reasons must be a list or tuple of non-empty strings")
        for reason in failure_reasons:
            if not isinstance(reason, str) or not reason.strip():
                raise ValueError(f"Each failure_reason must be a non-empty string (got {reason!r})")
            reasons_list.append(reason)

    if passed and reasons_list:
        raise ValueError(f"Passing hard gate (status={resolved_status!r}) cannot contain failure_reasons")

    details_dict: dict[str, Any]
    if details is None:
        details_dict = {}
    elif isinstance(details, dict):
        non_finite = _find_non_finite_numbers(details, "details")
        if non_finite:
            raise ValueError("; ".join(non_finite))
        details_dict = dict(details)
    else:
        raise ValueError("details must be a dict or None")

    return {
        "passed": passed,
        "status": resolved_status,
        "failure_reasons": reasons_list,
        "details": details_dict,
    }


def _validate_hard_gate_dict(gate: Any, gate_name: str) -> dict[str, Any]:
    if not isinstance(gate, dict):
        raise ValueError(f"Hard gate {gate_name!r} must be a dict")
    required_keys = {"passed", "status", "failure_reasons", "details"}
    actual_keys = set(gate.keys())
    missing = sorted(required_keys - actual_keys)
    extra = sorted(actual_keys - required_keys)
    if missing or extra:
        raise ValueError(f"Hard gate {gate_name!r} has invalid keys (missing={missing}, extra={extra})")
    return make_hard_gate(
        passed=gate["passed"],
        status=gate["status"],
        failure_reasons=gate["failure_reasons"],
        details=gate["details"],
    )


def make_non_compensatory_gates(
    *,
    correctness: dict[str, Any],
    authorization: dict[str, Any],
    provenance: dict[str, Any],
    privacy: dict[str, Any],
    cost_complete: bool = True,
) -> dict[str, Any]:
    """Assemble the strictly non-compensatory hard gates block and admissibility label."""
    if not isinstance(cost_complete, bool):
        raise ValueError(f"cost_complete must be a bool (got {type(cost_complete).__name__})")

    raw_gates = {
        "correctness": correctness,
        "authorization": authorization,
        "provenance": provenance,
        "privacy": privacy,
    }
    validated_gates = {name: _validate_hard_gate_dict(raw_gates[name], name) for name in HARD_GATE_NAMES}
    failed_hard_gates = [name for name in HARD_GATE_NAMES if not validated_gates[name]["passed"]]
    all_hard_gates_passed = len(failed_hard_gates) == 0

    if not all_hard_gates_passed:
        admissibility_label = "INADMISSIBLE_GATE_FAIL"
    elif not cost_complete:
        admissibility_label = "INADMISSIBLE_INCOMPLETE_COST"
    else:
        admissibility_label = "ADMISSIBLE"

    return {
        "correctness": validated_gates["correctness"],
        "authorization": validated_gates["authorization"],
        "provenance": validated_gates["provenance"],
        "privacy": validated_gates["privacy"],
        "cost_complete": cost_complete,
        "all_hard_gates_passed": all_hard_gates_passed,
        "failed_hard_gates": failed_hard_gates,
        "admissibility_label": admissibility_label,
    }


def _check_semantic_invariants(record: dict[str, Any]) -> list[str]:
    """Check cross-field semantic invariants not expressible in pure JSON Schema."""
    errors: list[str] = []
    errors.extend(_find_non_finite_numbers(record))

    # Source pin hygiene: artifact_path must be repo-relative (no drive letters, URIs, or absolute roots)
    source_pin = record.get("source_pin")
    if isinstance(source_pin, dict):
        artifact_path = source_pin.get("artifact_path")
        if isinstance(artifact_path, str) and _FORBIDDEN_ABSOLUTE_OR_URI_PATH_RE.search(artifact_path):
            errors.append(
                f"source_pin/artifact_path: must be a portable repo-relative path (got {artifact_path!r})"
            )

    # Dimension 1: verified_retained_utility CI bounds
    vru = record.get("verified_retained_utility")
    if isinstance(vru, dict):
        errors.extend(
            _validate_ci95_bounds(
                ci_95=vru.get("ci_95"),
                point=vru.get("point"),
                path="verified_retained_utility/ci_95",
                require_non_negative=True,
            )
        )
        per_slice = vru.get("per_slice")
        if isinstance(per_slice, dict):
            for slice_name, s_obj in sorted(per_slice.items()):
                if isinstance(s_obj, dict) and s_obj.get("ci_95") is not None:
                    errors.extend(
                        _validate_ci95_bounds(
                            ci_95=s_obj.get("ci_95"),
                            point=s_obj.get("point"),
                            path=f"verified_retained_utility/per_slice/{slice_name}/ci_95",
                            require_non_negative=True,
                        )
                    )

    # Dimension 2: semantic_fidelity CI bounds
    sf = record.get("semantic_fidelity")
    if isinstance(sf, dict):
        errors.extend(
            _validate_ci95_bounds(
                ci_95=sf.get("ci_95"),
                point=sf.get("primary_score"),
                path="semantic_fidelity/ci_95",
                require_non_negative=True,
            )
        )

    # Dimension 3: out_of_domain_transfer CI bounds
    ood = record.get("out_of_domain_transfer")
    if isinstance(ood, dict) and ood.get("ood_ci_95") is not None:
        errors.extend(
            _validate_ci95_bounds(
                ci_95=ood.get("ood_ci_95"),
                point=ood.get("ood_score"),
                path="out_of_domain_transfer/ood_ci_95",
                require_non_negative=True,
            )
        )

    # Dimensions 4 & 5: cost entries CI bounds + provenance summary consistency
    for vec_key in ("deployment_cost_vector", "adaptation_cost_vector"):
        vec = record.get(vec_key)
        if not isinstance(vec, dict):
            continue
        entries = vec.get("entries")
        if isinstance(entries, dict):
            all_valid_classes = True
            for field_name, entry in sorted(entries.items()):
                if not isinstance(entry, dict):
                    all_valid_classes = False
                    continue
                if entry.get("measurement_class") not in MEASUREMENT_CLASSES:
                    all_valid_classes = False
                if entry.get("ci_95") is not None:
                    errors.extend(
                        _validate_ci95_bounds(
                            ci_95=entry.get("ci_95"),
                            point=entry.get("value"),
                            path=f"{vec_key}/entries/{field_name}/ci_95",
                            require_non_negative=True,
                        )
                    )
            summary = vec.get("cost_provenance_summary")
            if all_valid_classes and isinstance(summary, dict):
                expected_summary = summarize_cost_provenance(entries)
                for bool_key in ("all_measured", "has_measured", "has_estimated", "has_simulated"):
                    if summary.get(bool_key) != expected_summary[bool_key]:
                        errors.append(
                            f"{vec_key}/cost_provenance_summary/{bool_key}: "
                            f"expected {expected_summary[bool_key]!r}, got {summary.get(bool_key)!r}"
                        )
                for list_key in (
                    "measured_fields",
                    "estimated_fields",
                    "simulated_fields",
                    "zero_exact_fields",
                    "not_measured_fields",
                ):
                    actual_list = summary.get(list_key)
                    if isinstance(actual_list, list) and set(actual_list) != set(expected_summary[list_key]):
                        errors.append(
                            f"{vec_key}/cost_provenance_summary/{list_key}: "
                            f"expected fields {expected_summary[list_key]!r}, got {actual_list!r}"
                        )

    # Non-compensatory hard gates rollup consistency
    ncg = record.get("non_compensatory_gates")
    if isinstance(ncg, dict):
        gate_passed_map: dict[str, bool] = {}
        for gname in HARD_GATE_NAMES:
            gobj = ncg.get(gname)
            if isinstance(gobj, dict) and isinstance(gobj.get("passed"), bool):
                gate_passed_map[gname] = gobj["passed"]
        if len(gate_passed_map) == len(HARD_GATE_NAMES):
            expected_failed = [g for g in HARD_GATE_NAMES if not gate_passed_map[g]]
            expected_all_passed = len(expected_failed) == 0
            actual_failed = ncg.get("failed_hard_gates")
            if isinstance(actual_failed, list) and set(actual_failed) != set(expected_failed):
                errors.append(
                    f"non_compensatory_gates/failed_hard_gates: "
                    f"expected {expected_failed!r}, got {actual_failed!r}"
                )
            if isinstance(ncg.get("all_hard_gates_passed"), bool) and (
                ncg["all_hard_gates_passed"] != expected_all_passed
            ):
                errors.append(
                    f"non_compensatory_gates/all_hard_gates_passed: "
                    f"expected {expected_all_passed!r}, got {ncg['all_hard_gates_passed']!r}"
                )
            if isinstance(ncg.get("cost_complete"), bool):
                if not expected_all_passed:
                    expected_label = "INADMISSIBLE_GATE_FAIL"
                elif not ncg["cost_complete"]:
                    expected_label = "INADMISSIBLE_INCOMPLETE_COST"
                else:
                    expected_label = "ADMISSIBLE"
                if ncg.get("admissibility_label") != expected_label:
                    errors.append(
                        f"non_compensatory_gates/admissibility_label: "
                        f"expected {expected_label!r}, got {ncg.get('admissibility_label')!r}"
                    )

    return errors


def validate_cb23_record(record: dict[str, Any]) -> list[str]:
    """Validate a CB23 record against Draft 2020-12 JSON Schema plus semantic invariants.

    Raises ``RuntimeError`` if ``jsonschema`` is unavailable — validation is NEVER bypassed.
    Returns an empty list if and only if the record is valid.
    """
    if Draft202012Validator is None or FormatChecker is None:  # pragma: no cover
        raise RuntimeError("jsonschema>=4.21 is required to validate CB23 records")

    validator = Draft202012Validator(load_cb23_schema(), format_checker=FormatChecker())
    schema_errors = sorted(validator.iter_errors(record), key=lambda e: [str(p) for p in e.path])
    messages = [f"{'/'.join(str(p) for p in e.path) or '<root>'}: {e.message}" for e in schema_errors]

    if isinstance(record, dict):
        for err in _check_semantic_invariants(record):
            if err not in messages:
                messages.append(err)

    return messages


def make_cb23_record(
    *,
    record_id: str,
    candidate_id: str,
    model_family: str,
    evidence_tier: str,
    source_pin: dict[str, Any],
    epistemic_custody: dict[str, Any],
    verified_retained_utility: dict[str, Any],
    semantic_fidelity: dict[str, Any],
    out_of_domain_transfer: dict[str, Any],
    deployment_cost_vector: dict[str, Any],
    adaptation_cost_vector: dict[str, Any],
    non_compensatory_gates: dict[str, Any],
    historical_verdict: str | None = None,
    notes: str = "",
) -> dict[str, Any]:
    """Construct a complete CB23 record and enforce all schema and epistemic invariants.

    Raises ``ValueError`` if any Draft 2020-12 schema rule or semantic invariant fails
    (including retrospective replays claiming ``claims_new_confirmation=True``).
    """
    if not isinstance(epistemic_custody, dict):
        raise ValueError("epistemic_custody must be a dict")
    if epistemic_custody.get("is_retrospective_replay") is True and (
        epistemic_custody.get("claims_new_confirmation") is True
    ):
        raise ValueError(
            "Epistemic custody violation: retrospective replay cannot set claims_new_confirmation=True"
        )

    record: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION_CB23,
        "record_id": record_id,
        "candidate_id": candidate_id,
        "model_family": model_family,
        "evidence_tier": evidence_tier,
        "source_pin": source_pin,
        "epistemic_custody": epistemic_custody,
        "verified_retained_utility": verified_retained_utility,
        "semantic_fidelity": semantic_fidelity,
        "out_of_domain_transfer": out_of_domain_transfer,
        "deployment_cost_vector": deployment_cost_vector,
        "adaptation_cost_vector": adaptation_cost_vector,
        "non_compensatory_gates": non_compensatory_gates,
        "historical_verdict": historical_verdict,
        "notes": notes,
    }

    errors = validate_cb23_record(record)
    if errors:
        raise ValueError("Invalid CB23 record: " + "; ".join(errors))

    return record


def audit_cost_provenance_integrity(record: dict[str, Any]) -> dict[str, Any]:
    """Audit deployment and adaptation cost provenance integrity for a CB23 record.

    Checks whether deployment or adaptation cost vectors mix ``measured`` with
    ``estimated`` or ``simulated`` entries, detects provenance summary drift,
    and explicitly flags simulated ``human_review_time_s`` savings as an economic
    hypothesis rather than measured human productivity.
    """
    if not isinstance(record, dict):
        raise ValueError("record must be a dict")
    if "deployment_cost_vector" not in record or "adaptation_cost_vector" not in record:
        raise ValueError("record must contain deployment_cost_vector and adaptation_cost_vector")

    dep_vec = record["deployment_cost_vector"]
    adp_vec = record["adaptation_cost_vector"]
    dep_entries = dep_vec["entries"]
    adp_entries = adp_vec["entries"]

    dep_prov = summarize_cost_provenance(dep_entries)
    adp_prov = summarize_cost_provenance(adp_entries)

    dep_summary_matches = dep_vec.get("cost_provenance_summary") == dep_prov
    adp_summary_matches = adp_vec.get("cost_provenance_summary") == adp_prov

    dep_mixes = dep_prov["has_measured"] and (dep_prov["has_estimated"] or dep_prov["has_simulated"])
    adp_mixes = adp_prov["has_measured"] and (adp_prov["has_estimated"] or adp_prov["has_simulated"])
    cross_mixes = (dep_prov["has_measured"] or adp_prov["has_measured"]) and (
        dep_prov["has_estimated"]
        or dep_prov["has_simulated"]
        or adp_prov["has_estimated"]
        or adp_prov["has_simulated"]
    )

    review_entry = dep_entries.get("human_review_time_s", {})
    review_class = review_entry.get("measurement_class")
    simulated_review_flagged = review_class == "simulated"
    simulated_review_warning = (
        "human_review_time_s has measurement_class='simulated': review-time savings are a "
        "simulated economic hypothesis, NOT measured human productivity."
        if simulated_review_flagged
        else None
    )

    warnings: list[str] = []
    if dep_mixes:
        warnings.append(
            "deployment_cost_vector mixes measured fields "
            f"({dep_prov['measured_fields']}) with estimated/simulated fields "
            f"(estimated={dep_prov['estimated_fields']}, simulated={dep_prov['simulated_fields']})."
        )
    if adp_mixes:
        warnings.append(
            "adaptation_cost_vector mixes measured fields "
            f"({adp_prov['measured_fields']}) with estimated/simulated fields "
            f"(estimated={adp_prov['estimated_fields']}, simulated={adp_prov['simulated_fields']})."
        )
    if cross_mixes and not (dep_mixes or adp_mixes):
        warnings.append(
            "Cross-vector provenance mix: measured costs in one cost vector are paired with "
            "estimated/simulated costs in the other."
        )
    if simulated_review_warning is not None:
        warnings.append(simulated_review_warning)
    if not dep_summary_matches:
        warnings.append("deployment_cost_vector.cost_provenance_summary does not match entries.")
    if not adp_summary_matches:
        warnings.append("adaptation_cost_vector.cost_provenance_summary does not match entries.")

    return {
        "record_id": record.get("record_id"),
        "evidence_tier": record.get("evidence_tier"),
        "deployment_mixes_measured_and_non_measured": dep_mixes,
        "adaptation_mixes_measured_and_non_measured": adp_mixes,
        "cross_vector_mixes_measured_and_non_measured": cross_mixes,
        "mixes_provenance_classes": dep_mixes or adp_mixes or cross_mixes,
        "deployment_all_measured": dep_prov["all_measured"],
        "adaptation_all_measured": adp_prov["all_measured"],
        "deployment_has_estimated": dep_prov["has_estimated"],
        "deployment_has_simulated": dep_prov["has_simulated"],
        "adaptation_has_estimated": adp_prov["has_estimated"],
        "adaptation_has_simulated": adp_prov["has_simulated"],
        "has_any_estimated_cost": dep_prov["has_estimated"] or adp_prov["has_estimated"],
        "has_any_simulated_cost": dep_prov["has_simulated"] or adp_prov["has_simulated"],
        "human_review_time_measurement_class": review_class,
        "simulated_review_time_savings_flagged": simulated_review_flagged,
        "simulated_review_time_warning": simulated_review_warning,
        "deployment_summary_matches_entries": dep_summary_matches,
        "adaptation_summary_matches_entries": adp_summary_matches,
        "summary_consistent": dep_summary_matches and adp_summary_matches,
        "deployment_provenance": dep_prov,
        "adaptation_provenance": adp_prov,
        "warnings": warnings,
    }
