"""CB24 Session-State Compactification Schema & Invariant Validator (Goal 3: Center/East Boundary).

Complements CB23 (`cb23.compactification_economics.v1`) with explicit, separate accounting for
session-state compactification engines (e.g., Hybrid CLS-v2) vs full-context and standard retrieval
controls across five explicit measurement blocks:
  1. `prefill_cost`      (cold O(L) prefill, TTT steps, materialization, peak prefill bytes)
  2. `retained_state`    (cold register partition, active session KV, auxiliary O(L) fallback store)
  3. `fallback_cost`     (fallback rate, false escalations, true rescues, charged fallback latency/bytes)
  4. `semantic_fidelity` (exact answer, paired flip, rewrite invariance, grounding, false consistency)
  5. `abstention`        (precision/recall/F1 on unanswerable/deadlock probes, silent false passes)

Enforces Draft 2020-12 JSON Schema without bypass plus non-compensatory hard gates requiring that
any enabled fallback MUST be explicitly charged in the cost ledger (zero silent unbilled O(L) rescue).
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any, Mapping

try:
    from jsonschema import Draft202012Validator, FormatChecker
except ImportError:  # pragma: no cover
    Draft202012Validator = None  # type: ignore[assignment]
    FormatChecker = None  # type: ignore[assignment]

SCHEMA_VERSION_CB24 = "cb24.session_state_compactification.v1"
_SCHEMA_PATH = Path(__file__).parent / "schemas" / "cb24_session_state_compactification.v1.schema.json"


def load_cb24_schema() -> dict[str, Any]:
    return json.loads(_SCHEMA_PATH.read_text(encoding="utf-8"))


def canonical_cb24_json(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False)


def canonical_cb24_sha256(obj: Any) -> str:
    return hashlib.sha256(canonical_cb24_json(obj).encode("utf-8")).hexdigest()


def _check_finite(obj: Any, path: str = "") -> list[str]:
    errs: list[str] = []
    if isinstance(obj, bool):
        return errs
    if isinstance(obj, float) and not math.isfinite(obj):
        errs.append(f"{path or '<root>'}: non-finite float {obj!r}")
    elif isinstance(obj, dict):
        for k, v in obj.items():
            errs.extend(_check_finite(v, f"{path}/{k}" if path else str(k)))
    elif isinstance(obj, list):
        for idx, v in enumerate(obj):
            errs.extend(_check_finite(v, f"{path}/{idx}" if path else str(idx)))
    return errs


def validate_cb24_record(record: Mapping[str, Any], *, require_jsonschema: bool = True) -> list[str]:
    """Validate one CB24 record against Draft 2020-12 JSON Schema plus accounting invariants."""
    errors = _check_finite(record)
    if Draft202012Validator is not None:
        validator = Draft202012Validator(load_cb24_schema(), format_checker=FormatChecker())
        for err in sorted(validator.iter_errors(record), key=lambda e: list(e.absolute_path)):
            loc = "/".join(str(x) for x in err.absolute_path) or "<root>"
            errors.append(f"jsonschema[{loc}]: {err.message}")
    elif require_jsonschema:  # pragma: no cover
        errors.append("jsonschema package is required for Draft 2020-12 validation")

    if errors:
        return errors

    # Semantic accounting invariants
    ret = record["retained_state"]
    if ret["cold_register_bytes"] < (
        ret["neocortex_fast_weight_bytes"]
        + ret["hippocampus_episodic_bytes"]
        + ret["spill_boundary_bytes"]
    ):
        errors.append("retained_state: cold_register_bytes smaller than sum of partition components")
    if ret["total_live_session_bytes"] < ret["cold_register_bytes"] + ret["active_session_kv_bytes"]:
        errors.append("retained_state: total_live_session_bytes < cold_register_bytes + active_session_kv_bytes")
    if ret["effective_total_retained_bytes"] < ret["total_live_session_bytes"] + ret["auxiliary_source_store_bytes"]:
        errors.append(
            "retained_state: effective_total_retained_bytes < total_live_session_bytes + auxiliary_source_store_bytes"
        )

    fb = record["fallback_cost"]
    gates = record["non_compensatory_gates"]
    if fb["fallback_enabled"] and fb["fallback_rate"] > 0.0 and fb["fallback_cost_charged"]:
        if fb["mean_fallback_latency_ms"] <= 0.0:
            errors.append("fallback_cost: fallback_rate > 0 with charged=True requires mean_fallback_latency_ms > 0")
        if ret["auxiliary_source_store_bytes"] <= 0 and record["compactification_boundary"] != "full_context_control":
            errors.append(
                "retained_state: charged O(L) fallback requires non-zero auxiliary_source_store_bytes"
            )
    if fb["fallback_enabled"] and not fb["fallback_cost_charged"]:
        if gates["fallback_cost_charged"] is not False:
            errors.append("non_compensatory_gates: uncharged fallback must fail fallback_cost_charged gate")
        if gates["admissibility_label"] == "ADMISSIBLE":
            errors.append("non_compensatory_gates: uncharged fallback cannot be ADMISSIBLE")

    sf = record["semantic_fidelity"]
    lo, hi = sf["exact_answer_ci_95"]
    if not (lo - 1e-9 <= sf["exact_answer_acc"] <= hi + 1e-9):
        errors.append("semantic_fidelity: exact_answer_acc lies outside exact_answer_ci_95")

    expected_failed = [
        k
        for k in (
            "fallback_cost_charged",
            "zero_silent_false_pass",
            "semantic_fidelity_floor",
            "abstention_calibrated",
        )
        if not gates[k]
    ]
    if set(gates["failed_hard_gates"]) != set(expected_failed):
        errors.append(
            f"non_compensatory_gates: failed_hard_gates={gates['failed_hard_gates']} != {expected_failed}"
        )
    if gates["all_hard_gates_passed"] != (len(expected_failed) == 0):
        errors.append("non_compensatory_gates: all_hard_gates_passed inconsistent with failed_hard_gates")

    return errors


def assert_valid_cb24_record(record: Mapping[str, Any]) -> None:
    errs = validate_cb24_record(record, require_jsonschema=True)
    if errs:
        raise ValueError("Invalid CB24 record:\n  - " + "\n  - ".join(errs))


def build_non_compensatory_gates(
    *,
    fallback_cost_charged: bool,
    silent_false_pass_rate: float,
    semantic_fidelity_floor: bool,
    abstention_calibrated: bool,
) -> dict[str, Any]:
    zero_silent = silent_false_pass_rate <= 1e-12
    failed: list[str] = []
    if not fallback_cost_charged:
        failed.append("fallback_cost_charged")
    if not zero_silent:
        failed.append("zero_silent_false_pass")
    if not semantic_fidelity_floor:
        failed.append("semantic_fidelity_floor")
    if not abstention_calibrated:
        failed.append("abstention_calibrated")

    if not fallback_cost_charged:
        label = "INADMISSIBLE_UNCHARGED_FALLBACK"
    elif failed:
        label = "INADMISSIBLE_GATE_FAIL"
    else:
        label = "ADMISSIBLE"

    return {
        "fallback_cost_charged": bool(fallback_cost_charged),
        "zero_silent_false_pass": bool(zero_silent),
        "semantic_fidelity_floor": bool(semantic_fidelity_floor),
        "abstention_calibrated": bool(abstention_calibrated),
        "all_hard_gates_passed": len(failed) == 0,
        "failed_hard_gates": failed,
        "admissibility_label": label,
    }
