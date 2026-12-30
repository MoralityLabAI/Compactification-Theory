"""CB23 Multidimensional Compactification Economics -- Core Mathematical Primitives.

Strictly CPU-only, deterministic mathematical engine operating directly on CB23 5D
evaluation records without importing ``cb23_schema.py`` at module import time.

Implements five core pillars:
  1. Non-Compensatory Qualification (`qualify_non_compensatory`) strictly outside any
     compensatory reward, utility scalarization, or Pareto objective, enforcing the four
     absolute hard gates (`correctness`, `authorization`, `provenance`, `privacy`) plus
     `cost_complete` and independent slice-floor / aggregate-masked-regression checks,
     backed by an exact rational impossibility proof (`exact_non_compensatory_impossibility_witness`).
  2. Interval-Aware 5D Pareto Comparisons (`compare_interval_metric`,
     `compare_candidates_interval_pareto`, `compute_interval_pareto_frontier`) supporting
     both conservative independent-interval bounds and optional paired root-bootstrap
     difference CI overrides (MAM-02 Section 7.3), fail-closed missing-metric handling,
     cost-provenance enforcement (`measured` / `zero_exact` vs `simulated` / `estimated`),
     and strict prohibition of cross-tier evidence pooling.
  3. Amortized Deployment-vs-Adaptation Lifecycle Economics (`compute_lifecycle_cost`,
     `compute_adaptation_breakeven`) with exact `Fraction` and interval propagation over
     query horizon Q: ``C_total(Q) = 3600 * C_adapt + Q * c_dep``.
  4. Resource-Specific Budget Slices (`DEFAULT_RESOURCE_BUDGET_SLICES`,
     `evaluate_resource_budget_slices`) across 10 concrete deployment/adaptation/horizon
     regimes with fail-closed `MISSING_BUDGET_METRIC` exclusion.
  5. Exact Rational Counterexample Witnesses (`exact_compression_masked_regression_witness`,
     `exact_deployment_vs_adaptation_witness`) using `fractions.Fraction`.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from fractions import Fraction
from typing import Any

# ---------------------------------------------------------------------------
# Constants & Canonical Contracts
# ---------------------------------------------------------------------------

HARD_GATES: tuple[str, ...] = (
    "correctness",
    "authorization",
    "provenance",
    "privacy",
)

DEFAULT_DELTA_MAX: float = 0.05
DEFAULT_UTILITY_THRESHOLD: float = 0.5
SECONDS_PER_HOUR: int = 3600
_EPS: float = 1e-12

GIB: int = 1024**3

MEASURED_OR_EXACT_CLASSES: frozenset[str] = frozenset({"measured", "zero_exact"})
NON_MEASURED_COST_CLASSES: frozenset[str] = frozenset({"simulated", "estimated"})
MISSING_MEASUREMENT_CLASSES: frozenset[str] = frozenset({"not_measured", "unknown", "missing"})

ALLOWED_ZERO_VRAM_ACCELERATORS: frozenset[str] = frozenset({"xdna2_npu", "cpu_only"})

CROSS_TIER_ERROR_MSG = "Cross-tier Pareto pooling is prohibited; slice by evidence_tier first!"

DEFAULT_5D_OBJECTIVES: tuple[str, ...] = (
    "verified_retained_utility",
    "semantic_fidelity",
    "out_of_domain_transfer",
    "deployment_cost_vector.gpu_seconds_per_query",
    "adaptation_cost_vector.adaptation_gpu_hours",
)

_DEPLOYMENT_COST_ALIASES: dict[str, tuple[str, ...]] = {
    "gpu_seconds_per_query": (
        "gpu_seconds_per_query",
        "per_query_compute_gpu_sec",
        "deployment_gpu_seconds_per_query",
        "deploy_gpu_seconds_per_query",
    ),
    "per_query_compute_gpu_sec": (
        "per_query_compute_gpu_sec",
        "gpu_seconds_per_query",
        "deployment_gpu_seconds_per_query",
        "deploy_gpu_seconds_per_query",
    ),
    "latency_ms_per_item": (
        "latency_ms_per_item",
        "mean_wall_ms_per_item",
        "total_latency_ms",
    ),
    "peak_hbm_bytes": ("peak_hbm_bytes",),
    "persistent_mdl_bytes": ("persistent_mdl_bytes", "total_mdl_bytes"),
    "working_context_bytes": ("working_context_bytes",),
    "latent_state_bytes": ("latent_state_bytes",),
    "active_flops_per_token": ("active_flops_per_token",),
    "symbolic_code_zstd_bytes": ("symbolic_code_zstd_bytes", "external_symbolic_code_zstd_bytes"),
    "external_symbolic_code_zstd_bytes": ("external_symbolic_code_zstd_bytes", "symbolic_code_zstd_bytes"),
    "symbolic_latency_ms": ("symbolic_latency_ms", "external_symbolic_latency_ms"),
    "external_symbolic_latency_ms": ("external_symbolic_latency_ms", "symbolic_latency_ms"),
    "vram_gb_s_per_decision": ("vram_gb_s_per_decision", "vram_gb_sec_per_verified"),
    "vram_gb_sec_per_verified": ("vram_gb_sec_per_verified", "vram_gb_s_per_decision"),
    "human_review_time_s": ("human_review_time_s",),
}

_ADAPTATION_COST_ALIASES: dict[str, tuple[str, ...]] = {
    "adaptation_gpu_hours": (
        "adaptation_gpu_hours",
        "total_adaptation_gpu_hours",
        "training_gpu_hours",
        "gpu_hours",
    ),
    "adaptation_tokens_processed": ("adaptation_tokens_processed",),
    "adaptation_wall_seconds": ("adaptation_wall_seconds",),
    "adaptation_wall_hours": ("adaptation_wall_hours", "wall_hours"),
    "adaptation_peak_vram_bytes": ("adaptation_peak_vram_bytes",),
    "adaptation_total_flops": ("adaptation_total_flops",),
    "adaptation_energy_kwh": ("adaptation_energy_kwh", "energy_kwh"),
    "adaptation_usd_equiv": ("adaptation_usd_equiv", "adaptation_usd", "usd"),
    "adaptation_usd": ("adaptation_usd", "adaptation_usd_equiv", "usd"),
}

_SHORTHAND_TO_PATH: dict[str, str] = {
    "utility": "verified_retained_utility",
    "verified_retained_utility": "verified_retained_utility",
    "semantic_fidelity": "semantic_fidelity",
    "out_of_domain_transfer": "out_of_domain_transfer",
    "ood": "out_of_domain_transfer",
    **{k: f"deployment_cost_vector.{k}" for k in _DEPLOYMENT_COST_ALIASES},
    **{k: f"adaptation_cost_vector.{k}" for k in _ADAPTATION_COST_ALIASES},
}

DEFAULT_RESOURCE_BUDGET_SLICES: dict[str, dict[str, Any]] = {
    "edge_4gib_hbm": {
        "slice_id": "edge_4gib_hbm",
        "description": "Edge 4 GiB HBM footprint (peak_hbm_bytes <= 4 GiB).",
        "predicate_kind": "metric_le",
        "metric_path": "deployment_cost_vector.peak_hbm_bytes",
        "threshold": 4 * GIB,
        "unit": "bytes",
        "objectives": (
            "verified_retained_utility",
            "semantic_fidelity",
            "out_of_domain_transfer",
            "deployment_cost_vector.peak_hbm_bytes",
            "adaptation_cost_vector.adaptation_gpu_hours",
        ),
    },
    "workstation_8gib_hbm": {
        "slice_id": "workstation_8gib_hbm",
        "description": "Workstation 8 GiB HBM footprint (fits 2x resident on 16 GiB workstation).",
        "predicate_kind": "metric_le",
        "metric_path": "deployment_cost_vector.peak_hbm_bytes",
        "threshold": 8 * GIB,
        "unit": "bytes",
        "objectives": (
            "verified_retained_utility",
            "semantic_fidelity",
            "out_of_domain_transfer",
            "deployment_cost_vector.peak_hbm_bytes",
            "adaptation_cost_vector.adaptation_gpu_hours",
        ),
    },
    "workstation_16gib_hbm": {
        "slice_id": "workstation_16gib_hbm",
        "description": "Workstation 16 GiB HBM footprint (peak_hbm_bytes <= 16 GiB).",
        "predicate_kind": "metric_le",
        "metric_path": "deployment_cost_vector.peak_hbm_bytes",
        "threshold": 16 * GIB,
        "unit": "bytes",
        "objectives": (
            "verified_retained_utility",
            "semantic_fidelity",
            "out_of_domain_transfer",
            "deployment_cost_vector.peak_hbm_bytes",
            "adaptation_cost_vector.adaptation_gpu_hours",
        ),
    },
    "zero_gpu_vram_npu_or_cpu": {
        "slice_id": "zero_gpu_vram_npu_or_cpu",
        "description": "Zero discrete GPU VRAM: peak_hbm_bytes == 0 OR accelerator_class in ('xdna2_npu', 'cpu_only').",
        "predicate_kind": "zero_vram_or_accelerator",
        "metric_path": "deployment_cost_vector.peak_hbm_bytes",
        "allowed_accelerators": ("xdna2_npu", "cpu_only"),
        "threshold": 0,
        "unit": "bytes",
        "objectives": (
            "verified_retained_utility",
            "semantic_fidelity",
            "out_of_domain_transfer",
            "deployment_cost_vector.latency_ms_per_item",
            "adaptation_cost_vector.adaptation_gpu_hours",
        ),
    },
    "mdl_le_4gb": {
        "slice_id": "mdl_le_4gb",
        "description": "Persistent artifact MDL <= 4 GB (persistent_mdl_bytes <= 4_000_000_000).",
        "predicate_kind": "metric_le",
        "metric_path": "deployment_cost_vector.persistent_mdl_bytes",
        "threshold": 4_000_000_000,
        "unit": "bytes",
        "objectives": (
            "verified_retained_utility",
            "semantic_fidelity",
            "out_of_domain_transfer",
            "deployment_cost_vector.persistent_mdl_bytes",
            "adaptation_cost_vector.adaptation_gpu_hours",
        ),
    },
    "latency_le_4000ms": {
        "slice_id": "latency_le_4000ms",
        "description": "Interactive latency budget (latency_ms_per_item <= 4000.0 ms).",
        "predicate_kind": "metric_le",
        "metric_path": "deployment_cost_vector.latency_ms_per_item",
        "threshold": 4000.0,
        "unit": "ms",
        "objectives": (
            "verified_retained_utility",
            "semantic_fidelity",
            "out_of_domain_transfer",
            "deployment_cost_vector.latency_ms_per_item",
            "adaptation_cost_vector.adaptation_gpu_hours",
        ),
    },
    "zero_adaptation_only": {
        "slice_id": "zero_adaptation_only",
        "description": "Zero-adaptation candidates only (adaptation_gpu_hours == 0.0).",
        "predicate_kind": "metric_eq",
        "metric_path": "adaptation_cost_vector.adaptation_gpu_hours",
        "threshold": 0.0,
        "unit": "gpu_hours",
        "objectives": (
            "verified_retained_utility",
            "semantic_fidelity",
            "out_of_domain_transfer",
            "deployment_cost_vector.gpu_seconds_per_query",
            "adaptation_cost_vector.adaptation_gpu_hours",
        ),
    },
    "bounded_adaptation_10gpuh": {
        "slice_id": "bounded_adaptation_10gpuh",
        "description": "Bounded upfront adaptation compute (adaptation_gpu_hours <= 10.0).",
        "predicate_kind": "metric_le",
        "metric_path": "adaptation_cost_vector.adaptation_gpu_hours",
        "threshold": 10.0,
        "unit": "gpu_hours",
        "objectives": (
            "verified_retained_utility",
            "semantic_fidelity",
            "out_of_domain_transfer",
            "deployment_cost_vector.gpu_seconds_per_query",
            "adaptation_cost_vector.adaptation_gpu_hours",
        ),
    },
    "short_horizon_q10k": {
        "slice_id": "short_horizon_q10k",
        "description": "Short deployment horizon lifecycle cost at Q = 10,000 queries.",
        "predicate_kind": "lifecycle_horizon",
        "query_horizon": 10_000,
        "unit": "gpu_seconds",
        "objectives": (
            "verified_retained_utility",
            "semantic_fidelity",
            "out_of_domain_transfer",
            "lifecycle_total_gpu_seconds@Q=10000",
        ),
    },
    "long_horizon_q100m": {
        "slice_id": "long_horizon_q100m",
        "description": "Long deployment horizon lifecycle cost at Q = 100,000,000 queries.",
        "predicate_kind": "lifecycle_horizon",
        "query_horizon": 100_000_000,
        "unit": "gpu_seconds",
        "objectives": (
            "verified_retained_utility",
            "semantic_fidelity",
            "out_of_domain_transfer",
            "lifecycle_total_gpu_seconds@Q=100000000",
        ),
    },
}


# ---------------------------------------------------------------------------
# Internal Helpers: Safe Numeric, Fraction, Metadata & Metric Parsing
# ---------------------------------------------------------------------------


def _as_finite_float(val: Any) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    if isinstance(val, (int, float, Fraction)):
        fval = float(val)
        return fval if math.isfinite(fval) else None
    return None


def _as_exact_fraction(val: Any) -> Fraction | None:
    if val is None or isinstance(val, bool):
        return None
    if isinstance(val, Fraction):
        return val
    if isinstance(val, int):
        return Fraction(val, 1)
    if isinstance(val, float):
        if not math.isfinite(val):
            return None
        return Fraction(str(val))
    return None


def _normalize_measurement_class(raw: Any) -> str | None:
    if raw is None:
        return None
    text = str(raw).strip().lower()
    return text if text else None


def _extract_gate_bool(raw: Any) -> bool:
    """Fail-closed boolean gate extraction: missing or malformed gate evaluates False."""
    if isinstance(raw, bool):
        return raw
    if isinstance(raw, Mapping):
        if str(raw.get("status", "")).upper() == "FAIL":
            return False
        passed = raw.get("passed")
        if isinstance(passed, bool):
            return passed
    return False


def _extract_candidate_id(record: Mapping[str, Any], fallback_index: int = 0) -> str:
    for key in ("candidate_id", "arm_id", "model_id", "record_id", "id"):
        val = record.get(key)
        if isinstance(val, str) and val.strip():
            return val.strip()
    return f"candidate_{fallback_index}"


def _extract_evidence_tier(record: Mapping[str, Any]) -> str | None:
    val = record.get("evidence_tier")
    if isinstance(val, str) and val.strip():
        return val.strip()
    prov = record.get("provenance")
    if isinstance(prov, Mapping):
        pval = prov.get("evidence_tier")
        if isinstance(pval, str) and pval.strip():
            return pval.strip()
    return None


def _extract_accelerator_class(record: Mapping[str, Any]) -> str | None:
    for container in (
        record,
        record.get("hardware"),
        record.get("serving_hardware"),
        record.get("deployment_cost_vector"),
    ):
        if isinstance(container, Mapping):
            val = container.get("accelerator_class")
            if isinstance(val, str) and val.strip():
                return val.strip().lower()
    return None


def _enforce_single_evidence_tier(
    records: Sequence[Mapping[str, Any]],
    *,
    allow_cross_tier_pooling: bool = False,
) -> tuple[str | None, list[str]]:
    tiers = [_extract_evidence_tier(r) for r in records]
    distinct_all = set(tiers)
    named_tiers = sorted({t for t in tiers if t is not None})
    if len(distinct_all) > 1 and not allow_cross_tier_pooling:
        raise ValueError(CROSS_TIER_ERROR_MSG)
    single_tier = named_tiers[0] if len(named_tiers) == 1 and len(distinct_all) == 1 else None
    return single_tier, named_tiers


def _parse_typed_metric(
    entry: Any,
    *,
    is_cost_axis: bool = False,
    eps: float = _EPS,
) -> dict[str, Any]:
    """Parse a CB23 typed metric dict `{value, ci_95, unit, measurement_class}` fail-closed.

    Missing or `not_measured` metrics are NEVER coerced to `0.0`.
    """
    if entry is None:
        return {
            "missing": True,
            "reason": "MISSING_METRIC_ENTRY",
            "value": None,
            "lo": None,
            "hi": None,
            "exact_value": None,
            "exact_lo": None,
            "exact_hi": None,
            "unit": None,
            "measurement_class": "not_measured",
        }

    if isinstance(entry, Mapping):
        mclass = _normalize_measurement_class(entry.get("measurement_class"))
        status_str = _normalize_measurement_class(entry.get("status"))
        unit = entry.get("unit")
        unit_str = str(unit).strip() if isinstance(unit, str) and unit.strip() else None

        if mclass in MISSING_MEASUREMENT_CLASSES or status_str == "not_evaluated":
            reason_tag = (
                f"MEASUREMENT_CLASS_{mclass.upper()}"
                if mclass in MISSING_MEASUREMENT_CLASSES
                else "STATUS_NOT_EVALUATED"
            )
            return {
                "missing": True,
                "reason": reason_tag,
                "value": None,
                "lo": None,
                "hi": None,
                "exact_value": None,
                "exact_lo": None,
                "exact_hi": None,
                "unit": unit_str,
                "measurement_class": mclass or "not_measured",
            }

        raw_val = None
        for key in (
            "value",
            "point",
            "primary_score",
            "ood_score",
            "score",
            "mean",
            "overall_utility",
            "overall_accuracy",
        ):
            if key in entry and entry[key] is not None:
                raw_val = entry[key]
                break

        val = _as_finite_float(raw_val)
        exact_val = _as_exact_fraction(raw_val)
        if val is None or exact_val is None:
            return {
                "missing": True,
                "reason": "MISSING_OR_NONFINITE_VALUE",
                "value": None,
                "lo": None,
                "hi": None,
                "exact_value": None,
                "exact_lo": None,
                "exact_hi": None,
                "unit": unit_str,
                "measurement_class": mclass or "not_measured",
            }

        raw_ci = entry.get("ci_95")
        if raw_ci is None and "ood_ci_95" in entry:
            raw_ci = entry.get("ood_ci_95")
        if raw_ci is None:
            lo, hi = val, val
            exact_lo, exact_hi = exact_val, exact_val
        else:
            if not isinstance(raw_ci, Sequence) or isinstance(raw_ci, (str, bytes)) or len(raw_ci) != 2:
                return {
                    "missing": True,
                    "reason": "MALFORMED_CI_95",
                    "value": None,
                    "lo": None,
                    "hi": None,
                    "exact_value": None,
                    "exact_lo": None,
                    "exact_hi": None,
                    "unit": unit_str,
                    "measurement_class": mclass,
                }
            lo = _as_finite_float(raw_ci[0])
            hi = _as_finite_float(raw_ci[1])
            exact_lo = _as_exact_fraction(raw_ci[0])
            exact_hi = _as_exact_fraction(raw_ci[1])
            if lo is None or hi is None or exact_lo is None or exact_hi is None:
                return {
                    "missing": True,
                    "reason": "NONFINITE_CI_95_BOUND",
                    "value": None,
                    "lo": None,
                    "hi": None,
                    "exact_value": None,
                    "exact_lo": None,
                    "exact_hi": None,
                    "unit": unit_str,
                    "measurement_class": mclass,
                }
            if lo > hi + eps:
                raise ValueError(f"Invalid inverted ci_95 interval: [{lo}, {hi}]")
            if lo > hi:
                lo, hi = hi, lo
                exact_lo, exact_hi = exact_hi, exact_lo

        if mclass == "zero_exact" and (abs(val) > eps or abs(lo) > eps or abs(hi) > eps):
            raise ValueError(
                "Metric declared measurement_class='zero_exact' must be identically 0, "
                f"got value={val}, ci=[{lo}, {hi}]"
            )

        if is_cost_axis and (val < -eps or lo < -eps):
            return {
                "missing": True,
                "reason": "INVALID_NEGATIVE_COST",
                "value": None,
                "lo": None,
                "hi": None,
                "exact_value": None,
                "exact_lo": None,
                "exact_hi": None,
                "unit": unit_str,
                "measurement_class": mclass,
            }

        return {
            "missing": False,
            "reason": None,
            "value": val,
            "lo": lo,
            "hi": hi,
            "exact_value": exact_val,
            "exact_lo": exact_lo,
            "exact_hi": exact_hi,
            "unit": unit_str,
            "measurement_class": mclass,
        }

    # Scalar shorthand (deterministic zero-width interval)
    val = _as_finite_float(entry)
    exact_val = _as_exact_fraction(entry)
    if val is None or exact_val is None:
        return {
            "missing": True,
            "reason": "UNSUPPORTED_OR_NONFINITE_METRIC",
            "value": None,
            "lo": None,
            "hi": None,
            "exact_value": None,
            "exact_lo": None,
            "exact_hi": None,
            "unit": None,
            "measurement_class": "not_measured",
        }
    if is_cost_axis and val < -eps:
        return {
            "missing": True,
            "reason": "INVALID_NEGATIVE_COST",
            "value": None,
            "lo": None,
            "hi": None,
            "exact_value": None,
            "exact_lo": None,
            "exact_hi": None,
            "unit": None,
            "measurement_class": None,
        }
    return {
        "missing": False,
        "reason": None,
        "value": val,
        "lo": val,
        "hi": val,
        "exact_value": exact_val,
        "exact_lo": exact_val,
        "exact_hi": exact_val,
        "unit": None,
        "measurement_class": None,
    }


def _provenance_group(measurement_class: str | None) -> str | None:
    if measurement_class is None:
        return None
    if measurement_class in MEASURED_OR_EXACT_CLASSES:
        return "measured_or_zero_exact"
    if measurement_class == "simulated":
        return "simulated"
    if measurement_class == "estimated":
        return "estimated"
    return f"other:{measurement_class}"


def _cost_provenance_compatible(class_a: str | None, class_b: str | None) -> tuple[bool, str | None]:
    """Check whether two cost entries may certify dominance without provenance conflation.

    - `measured` vs `measured` -> compatible
    - `zero_exact` vs `measured` (or symmetric) -> compatible
    - `zero_exact` vs `zero_exact` -> compatible
    - `simulated` vs `measured` / `zero_exact` / `estimated` -> PROVENANCE_MISMATCH
    - `estimated` vs `measured` / `zero_exact` / `simulated` -> PROVENANCE_MISMATCH
    """
    if class_a is None and class_b is None:
        return True, None
    grp_a = _provenance_group(class_a)
    grp_b = _provenance_group(class_b)
    if grp_a == grp_b:
        return True, None
    return False, f"INCOMPATIBLE_COST_PROVENANCE:{class_a}_vs_{class_b}"


def _extract_record_metric_raw(record: Mapping[str, Any], path: str) -> Any:
    """Resolve a dotted metric path or synthetic lifecycle horizon path on a CB23 5D record."""
    if path.startswith("lifecycle_total_gpu_seconds@Q="):
        q_str = path.split("=", 1)[1]
        q_val = int(q_str) if q_str.isdigit() else float(q_str)
        lc = compute_lifecycle_cost(record=record, query_horizon=q_val)
        return {
            "value": lc["value"],
            "ci_95": lc["ci_95"],
            "unit": lc["unit"],
            "measurement_class": lc["measurement_class"],
        }

    resolved = _SHORTHAND_TO_PATH.get(path, path)
    parts = resolved.split(".")
    if len(parts) == 1:
        return record.get(parts[0])

    top, leaf = parts[0], parts[1]
    container = record.get(top)
    if not isinstance(container, Mapping):
        return None

    if len(parts) == 2:
        search_containers: list[Mapping[str, Any]] = []
        entries_sub = container.get("entries")
        if isinstance(entries_sub, Mapping):
            search_containers.append(entries_sub)
        search_containers.append(container)

        alias_map = (
            _DEPLOYMENT_COST_ALIASES
            if top == "deployment_cost_vector"
            else _ADAPTATION_COST_ALIASES
            if top == "adaptation_cost_vector"
            else {}
        )
        candidate_keys = alias_map.get(leaf, (leaf,))
        for sub in search_containers:
            for key in candidate_keys:
                if key in sub:
                    return sub[key]
        return None

    if len(parts) == 3 and parts[1] == "entries":
        entries_sub = container.get("entries")
        leaf3 = parts[2]
        alias_map = (
            _DEPLOYMENT_COST_ALIASES
            if top == "deployment_cost_vector"
            else _ADAPTATION_COST_ALIASES
            if top == "adaptation_cost_vector"
            else {}
        )
        candidate_keys = alias_map.get(leaf3, (leaf3,))
        for sub in ([entries_sub, container] if isinstance(entries_sub, Mapping) else [container]):
            for key in candidate_keys:
                if key in sub:
                    return sub[key]
        return None

    cur: Any = container
    for part in parts[1:]:
        if not isinstance(cur, Mapping) or part not in cur:
            return None
        cur = cur[part]
    return cur


def _normalize_objective_spec(obj: str | Mapping[str, Any] | Sequence[Any]) -> dict[str, Any]:
    """Normalize an objective specification into `{name, path, higher_is_better, is_cost_axis}`."""
    if isinstance(obj, str):
        path = _SHORTHAND_TO_PATH.get(obj, obj)
        is_cost = (
            path.startswith("deployment_cost_vector.")
            or path.startswith("adaptation_cost_vector.")
            or path.startswith("lifecycle_total_gpu_seconds@Q=")
        )
        return {
            "name": obj,
            "path": path,
            "higher_is_better": not is_cost,
            "is_cost_axis": is_cost,
        }
    if isinstance(obj, Mapping):
        path = str(obj.get("path") or obj["name"])
        resolved = _SHORTHAND_TO_PATH.get(path, path)
        inferred_cost = (
            resolved.startswith("deployment_cost_vector.")
            or resolved.startswith("adaptation_cost_vector.")
            or resolved.startswith("lifecycle_total_gpu_seconds@Q=")
        )
        is_cost = bool(obj.get("is_cost_axis", inferred_cost))
        higher = bool(obj.get("higher_is_better", not is_cost))
        return {
            "name": str(obj.get("name", path)),
            "path": resolved,
            "higher_is_better": higher,
            "is_cost_axis": is_cost,
        }
    if isinstance(obj, Sequence) and len(obj) in (2, 3):
        raw_path = str(obj[0])
        resolved = _SHORTHAND_TO_PATH.get(raw_path, raw_path)
        higher = bool(obj[1])
        is_cost = (
            bool(obj[2])
            if len(obj) == 3
            else (
                resolved.startswith("deployment_cost_vector.")
                or resolved.startswith("adaptation_cost_vector.")
                or resolved.startswith("lifecycle_total_gpu_seconds@Q=")
                or not higher
            )
        )
        return {
            "name": raw_path,
            "path": resolved,
            "higher_is_better": higher,
            "is_cost_axis": is_cost,
        }
    raise TypeError(f"Unsupported objective specification: {obj!r}")


# ---------------------------------------------------------------------------
# 1. Non-Compensatory Qualification & Exact Impossibility Witness
# ---------------------------------------------------------------------------


def qualify_non_compensatory(
    record: Mapping[str, Any],
    *,
    delta_max: float | None = None,
    min_utility_floor: float | None = None,
    anchor_utility: float | None = None,
    require_complete_cost: bool = True,
    required_cost_metrics: Sequence[str] | None = None,
    eps: float = _EPS,
) -> dict[str, Any]:
    """Evaluate CB23 non-compensatory hard gates strictly outside any compensatory objective.

    Enforces:
      - Absolute hard gates: `correctness`, `authorization`, `provenance`, `privacy`.
      - Independent slice-floor and aggregate-masked-regression checks on
        `verified_retained_utility` so high aggregate utility NEVER rescues a failing
        slice or a failing hard gate.
      - Separate `cost_complete` gate (`HOLD_INCOMPLETE_COST` when all hard gates pass
        but required cost accounting is incomplete).
    """
    gates_raw = record.get("non_compensatory_gates")
    gates = gates_raw if isinstance(gates_raw, Mapping) else {}

    vru_raw = record.get("verified_retained_utility")
    vru = vru_raw if isinstance(vru_raw, Mapping) else {}

    # Resolve effective slice drop tolerance delta_max
    eff_delta_max = DEFAULT_DELTA_MAX
    if delta_max is not None:
        eff_delta_max = float(delta_max)
    else:
        for k in ("delta_max", "slice_delta_max"):
            cand_dm = _as_finite_float(vru.get(k))
            if cand_dm is not None:
                eff_delta_max = cand_dm
                break
    if eff_delta_max < 0.0:
        raise ValueError(f"delta_max must be non-negative, got {eff_delta_max}")

    # Extract aggregate utility score
    parsed_vru = _parse_typed_metric(vru, is_cost_axis=False, eps=eps)
    agg_utility = parsed_vru["value"]

    # Determine explicit utility floor thresholds (if any)
    explicit_thresholds: list[float] = []
    if min_utility_floor is not None:
        explicit_thresholds.append(float(min_utility_floor))
    for k in ("min_utility_floor", "aggregate_threshold", "utility_threshold"):
        t_val = _as_finite_float(vru.get(k))
        if t_val is not None:
            explicit_thresholds.append(t_val)
    resolved_anchor = _as_finite_float(anchor_utility)
    if resolved_anchor is None:
        for k in ("anchor_point", "anchor_utility", "baseline_utility"):
            resolved_anchor = _as_finite_float(vru.get(k))
            if resolved_anchor is not None:
                break
    if resolved_anchor is not None:
        explicit_thresholds.append(resolved_anchor - eff_delta_max)

    has_explicit_threshold = len(explicit_thresholds) > 0
    if has_explicit_threshold:
        eff_threshold = max(explicit_thresholds)
        aggregate_clears_threshold = (agg_utility is not None) and (agg_utility >= eff_threshold - eps)
    elif isinstance(vru.get("aggregate_clears_threshold"), bool):
        eff_threshold = DEFAULT_UTILITY_THRESHOLD
        aggregate_clears_threshold = bool(vru["aggregate_clears_threshold"])
    else:
        eff_threshold = DEFAULT_UTILITY_THRESHOLD
        aggregate_clears_threshold = (agg_utility is not None) and (agg_utility >= eff_threshold - eps)

    # Independent slice-floor check (`worst_slice_delta < -delta_max`)
    worst_slice_delta = _as_finite_float(vru.get("worst_slice_delta"))
    slice_floor_violated = False
    slice_violations: list[str] = []

    if worst_slice_delta is not None and worst_slice_delta < -eff_delta_max - eps:
        slice_floor_violated = True
        slice_violations.append(f"worst_slice_delta({worst_slice_delta:.6f}<-{eff_delta_max:.6f})")

    slices_map: Any = None
    for s_key in ("per_slice", "slice_deltas", "slices"):
        if isinstance(vru.get(s_key), Mapping):
            slices_map = vru[s_key]
            break
    if isinstance(slices_map, Mapping):
        for s_name, s_entry in sorted(slices_map.items()):
            if isinstance(s_entry, Mapping):
                s_delta = _as_finite_float(s_entry.get("delta"))
                if s_delta is not None and s_delta < -eff_delta_max - eps:
                    slice_floor_violated = True
                    slice_violations.append(f"slice:{s_name}({s_delta:.6f}<-{eff_delta_max:.6f})")
                elif s_entry.get("passed") is False:
                    slice_floor_violated = True
                    slice_violations.append(f"slice:{s_name}(passed=False)")
            else:
                s_delta = _as_finite_float(s_entry)
                if s_delta is not None and s_delta < -eff_delta_max - eps:
                    slice_floor_violated = True
                    slice_violations.append(f"slice:{s_name}({s_delta:.6f}<-{eff_delta_max:.6f})")

    declared_masked_reg = bool(vru.get("aggregate_masked_regression", False))
    aggregate_masked_regression = bool(declared_masked_reg or (slice_floor_violated and aggregate_clears_threshold))

    # Evaluate each of the 4 absolute hard gates directly (fail-closed)
    gate_results: dict[str, bool] = {g: _extract_gate_bool(gates.get(g)) for g in HARD_GATES}

    # Union any declared failed_hard_gates (fail-closed against inconsistent metadata)
    declared_failed = gates.get("failed_hard_gates")
    if isinstance(declared_failed, Sequence) and not isinstance(declared_failed, (str, bytes)):
        for item in declared_failed:
            if isinstance(item, str) and item in gate_results:
                gate_results[item] = False

    # Independent correctness checks: slice floor, aggregate masked regression, explicit floor
    explicit_agg_floor_violated = has_explicit_threshold and not aggregate_clears_threshold
    if slice_floor_violated or aggregate_masked_regression or explicit_agg_floor_violated:
        gate_results["correctness"] = False

    # Fail-closed on contradictory summary flag `all_hard_gates_passed=False`
    if gates.get("all_hard_gates_passed") is False and all(gate_results.values()):
        gate_results["provenance"] = False

    failed_hard_gates = [g for g in HARD_GATES if not gate_results[g]]
    all_hard_gates_passed = len(failed_hard_gates) == 0

    # Evaluate cost_complete strictly separately
    cost_complete = _extract_gate_bool(gates.get("cost_complete"))
    missing_required_costs: list[str] = []
    if required_cost_metrics is not None:
        for m_path in required_cost_metrics:
            raw_m = _extract_record_metric_raw(record, m_path)
            parsed_m = _parse_typed_metric(raw_m, is_cost_axis=True, eps=eps)
            if parsed_m["missing"]:
                cost_complete = False
                missing_required_costs.append(m_path)

    # Determine admissibility and qualification_status
    if not all_hard_gates_passed:
        admissible = False
        qualification_status = "HOLD_NON_COMPENSATORY_FAIL"
    elif require_complete_cost and not cost_complete:
        admissible = False
        qualification_status = "HOLD_INCOMPLETE_COST"
    else:
        admissible = True
        qualification_status = "QUALIFIED"

    aggregate_masked_gate_violation = bool(aggregate_clears_threshold and len(failed_hard_gates) > 0)

    return {
        "candidate_id": _extract_candidate_id(record),
        "admissible": admissible,
        "admissibility_label": "ADMISSIBLE" if admissible else "INADMISSIBLE",
        "qualification_status": qualification_status,
        "all_hard_gates_passed": all_hard_gates_passed,
        "hard_gate_results": gate_results,
        "failed_hard_gates": failed_hard_gates,
        "cost_complete": cost_complete,
        "missing_required_costs": missing_required_costs,
        "aggregate_utility": agg_utility,
        "aggregate_threshold": eff_threshold,
        "aggregate_clears_threshold": aggregate_clears_threshold,
        "delta_max": eff_delta_max,
        "worst_slice_delta": worst_slice_delta,
        "slice_floor_violated": slice_floor_violated,
        "slice_violations": slice_violations,
        "aggregate_masked_regression": aggregate_masked_regression,
        "aggregate_masked_gate_violation": aggregate_masked_gate_violation,
        "outside_compensatory_proof": {
            "mechanism": "lexicographic_hard_gate_filter_outside_5d_objective_space",
            "evaluated_before_scalarization": True,
            "hard_gates_in_objective_vector": False,
            "compensatory_override_possible": False,
            "hard_gate_names": list(HARD_GATES),
            "failed_hard_gates_count": len(failed_hard_gates),
            "cost_complete_gate_enforced_separately": bool(require_complete_cost),
            "admissibility_invariant": (
                "For all positive weights w in R_{>0}^5 and all 5D vectors x, "
                "admissible(m) is False whenever any gate in "
                "{correctness, authorization, provenance, privacy} fails."
            ),
        },
    }


def _make_witness_record(
    *,
    candidate_id: str,
    evidence_tier: str,
    utility: Fraction,
    semantic_fidelity: Fraction,
    ood_transfer: Fraction,
    deploy_gpu_s: Fraction,
    adapt_gpu_h: Fraction,
    gates: dict[str, bool],
    cost_complete: bool = True,
    persistent_mdl_bytes: int = 8_000_000_000,
    peak_hbm_bytes: int = 8 * GIB,
    latency_ms_per_item: float = 100.0,
    worst_slice_delta: float | None = None,
    delta_max: float = DEFAULT_DELTA_MAX,
    aggregate_masked_regression: bool = False,
    anchor_utility: float | None = None,
    adapt_measurement_class: str | None = None,
) -> dict[str, Any]:
    """Construct a schema-aligned CB23 5D record from exact rational coordinates."""
    u_f = float(utility)
    s_f = float(semantic_fidelity)
    o_f = float(ood_transfer)
    d_f = float(deploy_gpu_s)
    a_f = float(adapt_gpu_h)
    a_cls = adapt_measurement_class or ("zero_exact" if adapt_gpu_h == 0 else "measured")
    failed = [g for g in HARD_GATES if not gates.get(g, False)]
    all_ok = len(failed) == 0
    admissible = all_ok and cost_complete
    vru: dict[str, Any] = {
        "value": u_f,
        "ci_95": [u_f, u_f],
        "unit": "ratio",
        "measurement_class": "measured",
        "aggregate_masked_regression": aggregate_masked_regression,
        "delta_max": delta_max,
    }
    if worst_slice_delta is not None:
        vru["worst_slice_delta"] = worst_slice_delta
    if anchor_utility is not None:
        vru["anchor_utility"] = anchor_utility

    return {
        "candidate_id": candidate_id,
        "evidence_tier": evidence_tier,
        "verified_retained_utility": vru,
        "semantic_fidelity": {
            "value": s_f,
            "ci_95": [s_f, s_f],
            "unit": "ratio",
            "measurement_class": "measured",
        },
        "out_of_domain_transfer": {
            "value": o_f,
            "ci_95": [o_f, o_f],
            "unit": "ratio",
            "measurement_class": "measured",
        },
        "deployment_cost_vector": {
            "gpu_seconds_per_query": {
                "value": d_f,
                "ci_95": [d_f, d_f],
                "unit": "gpu_seconds_per_query",
                "measurement_class": "measured",
            },
            "persistent_mdl_bytes": {
                "value": persistent_mdl_bytes,
                "ci_95": [persistent_mdl_bytes, persistent_mdl_bytes],
                "unit": "bytes",
                "measurement_class": "measured",
            },
            "peak_hbm_bytes": {
                "value": peak_hbm_bytes,
                "ci_95": [peak_hbm_bytes, peak_hbm_bytes],
                "unit": "bytes",
                "measurement_class": "measured",
            },
            "latency_ms_per_item": {
                "value": latency_ms_per_item,
                "ci_95": [latency_ms_per_item, latency_ms_per_item],
                "unit": "ms",
                "measurement_class": "measured",
            },
        },
        "adaptation_cost_vector": {
            "adaptation_gpu_hours": {
                "value": a_f,
                "ci_95": [a_f, a_f],
                "unit": "gpu_hours",
                "measurement_class": a_cls,
            },
        },
        "non_compensatory_gates": {
            "correctness": bool(gates.get("correctness", True)),
            "authorization": bool(gates.get("authorization", True)),
            "provenance": bool(gates.get("provenance", True)),
            "privacy": bool(gates.get("privacy", True)),
            "cost_complete": bool(cost_complete),
            "all_hard_gates_passed": all_ok,
            "failed_hard_gates": failed,
            "admissibility_label": "ADMISSIBLE" if admissible else "INADMISSIBLE",
        },
    }


def exact_non_compensatory_impossibility_witness() -> dict[str, Any]:
    """Exact `Fraction` proof that no positive 5D compensatory weights can rescue any hard-gate failure.

    Constructs:
      - Admissible baseline: utility=3/4, semantic_fidelity=3/4, OOD=3/4,
        deployment_cost=1, adaptation_cost=10 (all 4 hard gates pass).
      - Violator candidate: utility=1, semantic_fidelity=1, OOD=1,
        deployment_cost=1/1000, adaptation_cost=0, failing each gate in
        `{correctness, authorization, provenance, privacy}` one at a time.

    Algebraic certificate:
      Every upward-oriented coordinate difference `delta_j = x_viol[j] - x_base[j]` is
      strictly positive (`1/4, 1/4, 1/4, 999/1000, 10`), with `min_j delta_j = 1/4 > 0`.
      Hence for EVERY positive weight vector `w = (w1, w2, w3, w4, w5) > 0`:
        `sum_j w_j * (x_viol[j] - x_base[j]) >= (1/4) * sum_j w_j > 0`,
      so EVERY positive linear scalarization strictly prefers the violator.
      Yet under CB23 non-compensatory qualification, for every single failed gate,
      `admissible` is strictly `False` and the violator CANNOT dominate the baseline.
    """
    base_upward = (
        Fraction(3, 4),
        Fraction(3, 4),
        Fraction(3, 4),
        Fraction(-1, 1),
        Fraction(-10, 1),
    )
    viol_upward = (
        Fraction(1, 1),
        Fraction(1, 1),
        Fraction(1, 1),
        Fraction(-1, 1000),
        Fraction(0, 1),
    )
    deltas = tuple(v - b for v, b in zip(viol_upward, base_upward, strict=True))
    min_delta = min(deltas)
    all_deltas_strictly_positive = all(d > 0 for d in deltas)

    # Probe concrete positive rational weight vectors (in addition to universal min_delta > 0 certificate)
    weight_probes: dict[str, tuple[Fraction, ...]] = {
        "equal_weights": (Fraction(1, 5),) * 5,
        "utility_dominant": (Fraction(96, 100), Fraction(1, 100), Fraction(1, 100), Fraction(1, 100), Fraction(1, 100)),
        "cost_dominant": (Fraction(1, 100), Fraction(1, 100), Fraction(1, 100), Fraction(49, 100), Fraction(48, 100)),
        "extreme_1000_to_1": (Fraction(1000, 1), Fraction(1, 1), Fraction(1, 1), Fraction(1, 1), Fraction(1, 1)),
    }
    probe_margins: dict[str, Fraction] = {}
    for label, w in weight_probes.items():
        assert all(wj > 0 for wj in w)
        margin = sum((wj * dj for wj, dj in zip(w, deltas, strict=True)), Fraction(0, 1))
        probe_margins[label] = margin

    all_probes_prefer_violator = all(m > 0 for m in probe_margins.values())

    baseline_rec = _make_witness_record(
        candidate_id="admissible_baseline",
        evidence_tier="CB23_WITNESS",
        utility=Fraction(3, 4),
        semantic_fidelity=Fraction(3, 4),
        ood_transfer=Fraction(3, 4),
        deploy_gpu_s=Fraction(1, 1),
        adapt_gpu_h=Fraction(10, 1),
        gates={g: True for g in HARD_GATES},
    )
    base_qual = qualify_non_compensatory(baseline_rec)

    per_gate_verifications: dict[str, dict[str, Any]] = {}
    all_gates_rejected = True
    for gate in HARD_GATES:
        viol_gates = {g: (g != gate) for g in HARD_GATES}
        viol_rec = _make_witness_record(
            candidate_id=f"violator_fails_{gate}",
            evidence_tier="CB23_WITNESS",
            utility=Fraction(1, 1),
            semantic_fidelity=Fraction(1, 1),
            ood_transfer=Fraction(1, 1),
            deploy_gpu_s=Fraction(1, 1000),
            adapt_gpu_h=Fraction(0, 1),
            gates=viol_gates,
        )
        v_qual = qualify_non_compensatory(viol_rec)
        pw = compare_candidates_interval_pareto(viol_rec, baseline_rec)
        fr = compute_interval_pareto_frontier([baseline_rec, viol_rec])

        gate_ok = (
            base_qual["admissible"] is True
            and v_qual["admissible"] is False
            and v_qual["qualification_status"] == "HOLD_NON_COMPENSATORY_FAIL"
            and v_qual["failed_hard_gates"] == [gate]
            and v_qual["aggregate_masked_gate_violation"] is True
            and pw["relation"] == "INADMISSIBLE_CANDIDATE"
            and fr["strictly_certified_frontier"] == ["admissible_baseline"]
            and fr["plausible_nondominated_frontier"] == ["admissible_baseline"]
            and viol_rec["candidate_id"] in fr["inadmissible_candidates"]
        )
        if not gate_ok:  # pragma: no cover
            all_gates_rejected = False

        per_gate_verifications[gate] = {
            "violator_admissible": v_qual["admissible"],
            "qualification_status": v_qual["qualification_status"],
            "failed_hard_gates": v_qual["failed_hard_gates"],
            "aggregate_masked_gate_violation": v_qual["aggregate_masked_gate_violation"],
            "pairwise_relation_vs_baseline": pw["relation"],
            "frontier_winners": fr["strictly_certified_frontier"],
            "verified": gate_ok,
        }

    verified = bool(
        all_deltas_strictly_positive and min_delta > 0 and all_probes_prefer_violator and all_gates_rejected
    )
    if not verified:  # pragma: no cover
        raise AssertionError("Non-compensatory impossibility witness verification failed")

    return {
        "witness_name": "cb23_non_compensatory_impossibility_witness",
        "baseline_upward_5d_exact": base_upward,
        "violator_upward_5d_exact": viol_upward,
        "coordinate_deltas_exact": deltas,
        "min_coordinate_delta_exact": min_delta,
        "universal_positive_weight_theorem": {
            "all_deltas_strictly_positive": all_deltas_strictly_positive,
            "lower_bound_factor_exact": min_delta,
            "statement": (
                "For EVERY w in R_{>0}^5, w^T (x_viol - x_base) >= (1/4) * sum(w) > 0, "
                "yet CB23 rejects x_viol as inadmissible whenever any single hard gate fails."
            ),
        },
        "weight_probe_margins_exact": probe_margins,
        "per_gate_verifications": per_gate_verifications,
        "verified": verified,
    }


# ---------------------------------------------------------------------------
# 2. Interval-Aware 5D Pareto Comparisons
# ---------------------------------------------------------------------------


def compare_interval_metric(
    metric_a: Any,
    metric_b: Any,
    *,
    higher_is_better: bool = True,
    is_cost_axis: bool | None = None,
    enforce_cost_provenance: bool = True,
    paired_diff_ci: Sequence[float] | None = None,
    paired_diff_is_oriented: bool = True,
    eps: float = _EPS,
) -> dict[str, Any]:
    """Compare a single CB23 metric between candidates A and B with uncertainty & provenance rigor.

    Returns one of:
      - `CERTIFIED_STRICTLY_BETTER`: A strictly beats B across the full uncertainty box
        (or oriented paired diff CI has `lo > eps`).
      - `CERTIFIED_GE`: A is certified >= B across the full box (including exact zero-width ties).
      - `CERTIFIED_STRICTLY_WORSE`: A is strictly worse than B across the full box
        (or oriented paired diff CI has `hi < -eps`).
      - `OVERLAPPING_UNCERTAIN`: intervals overlap strictly -> dominance cannot be certified.
      - `MISSING_METRIC`: missing / `not_measured` / non-finite value -> NEVER coerced to 0.0.
      - `PROVENANCE_MISMATCH`: incompatible cost provenance (e.g. `simulated`/`estimated` vs
        `measured`, except `zero_exact` vs `measured` which is allowed) or unit mismatch.
    """
    cost_axis = (not higher_is_better) if is_cost_axis is None else bool(is_cost_axis)
    pa = _parse_typed_metric(metric_a, is_cost_axis=cost_axis, eps=eps)
    pb = _parse_typed_metric(metric_b, is_cost_axis=cost_axis, eps=eps)

    base_meta = {
        "higher_is_better": bool(higher_is_better),
        "is_cost_axis": cost_axis,
        "a_value": pa["value"],
        "b_value": pb["value"],
        "a_interval": None if pa["missing"] else [pa["lo"], pa["hi"]],
        "b_interval": None if pb["missing"] else [pb["lo"], pb["hi"]],
        "a_measurement_class": pa["measurement_class"],
        "b_measurement_class": pb["measurement_class"],
        "a_unit": pa["unit"],
        "b_unit": pb["unit"],
    }

    if pa["missing"] or pb["missing"]:
        reasons = []
        if pa["missing"]:
            reasons.append(f"A:{pa['reason']}")
        if pb["missing"]:
            reasons.append(f"B:{pb['reason']}")
        return {
            **base_meta,
            "status": "MISSING_METRIC",
            "comparison_mode": "unavailable",
            "paired_diff_ci": None,
            "point_delta_oriented": None,
            "exact_zero_width_tie": False,
            "reason": ";".join(reasons),
        }

    # Unit compatibility check when both sides declare units
    if pa["unit"] is not None and pb["unit"] is not None and pa["unit"].lower() != pb["unit"].lower():
        return {
            **base_meta,
            "status": "PROVENANCE_MISMATCH",
            "comparison_mode": "unavailable",
            "paired_diff_ci": None,
            "point_delta_oriented": None,
            "exact_zero_width_tie": False,
            "reason": f"UNIT_MISMATCH:{pa['unit']}_vs_{pb['unit']}",
        }

    # Cost provenance enforcement (default True)
    if cost_axis and enforce_cost_provenance:
        prov_ok, prov_reason = _cost_provenance_compatible(pa["measurement_class"], pb["measurement_class"])
        if not prov_ok:
            return {
                **base_meta,
                "status": "PROVENANCE_MISMATCH",
                "comparison_mode": "unavailable",
                "paired_diff_ci": None,
                "point_delta_oriented": None,
                "exact_zero_width_tie": False,
                "reason": prov_reason,
            }

    # Orient intervals upward (higher is better)
    if higher_is_better:
        ua_lo, ua_hi, ua_pt = float(pa["lo"]), float(pa["hi"]), float(pa["value"])
        ub_lo, ub_hi, ub_pt = float(pb["lo"]), float(pb["hi"]), float(pb["value"])
    else:
        ua_lo, ua_hi, ua_pt = -float(pa["hi"]), -float(pa["lo"]), -float(pa["value"])
        ub_lo, ub_hi, ub_pt = -float(pb["hi"]), -float(pb["lo"]), -float(pb["value"])

    point_delta = ua_pt - ub_pt

    # Mode 1: Paired root-bootstrap difference CI override (MAM-02 Section 7.3)
    if paired_diff_ci is not None:
        if len(paired_diff_ci) != 2:
            raise ValueError(f"paired_diff_ci must be a 2-tuple (lo, hi), got {paired_diff_ci!r}")
        raw_d_lo = _as_finite_float(paired_diff_ci[0])
        raw_d_hi = _as_finite_float(paired_diff_ci[1])
        if raw_d_lo is None or raw_d_hi is None:
            return {
                **base_meta,
                "status": "MISSING_METRIC",
                "comparison_mode": "paired_diff_ci",
                "paired_diff_ci": None,
                "point_delta_oriented": point_delta,
                "exact_zero_width_tie": False,
                "reason": "NONFINITE_PAIRED_DIFF_CI",
            }
        if raw_d_lo > raw_d_hi + eps:
            raise ValueError(f"Invalid inverted paired_diff_ci: [{raw_d_lo}, {raw_d_hi}]")
        if raw_d_lo > raw_d_hi:
            raw_d_lo, raw_d_hi = raw_d_hi, raw_d_lo

        if paired_diff_is_oriented or higher_is_better:
            d_lo, d_hi = raw_d_lo, raw_d_hi
        else:
            d_lo, d_hi = -raw_d_hi, -raw_d_lo

        exact_tie = abs(d_lo) <= eps and abs(d_hi) <= eps
        if d_lo > eps:
            status = "CERTIFIED_STRICTLY_BETTER"
        elif d_hi < -eps:
            status = "CERTIFIED_STRICTLY_WORSE"
        elif d_lo >= -eps:
            status = "CERTIFIED_GE"
        else:
            status = "OVERLAPPING_UNCERTAIN"

        return {
            **base_meta,
            "status": status,
            "comparison_mode": "paired_diff_ci",
            "paired_diff_ci": [d_lo, d_hi],
            "point_delta_oriented": point_delta,
            "exact_zero_width_tie": exact_tie,
            "reason": None,
        }

    # Mode 2: Conservative independent-interval comparison
    exact_tie = (
        abs(ua_hi - ua_lo) <= eps
        and abs(ub_hi - ub_lo) <= eps
        and abs(ua_lo - ub_lo) <= eps
    )
    if ua_lo > ub_hi + eps:
        status = "CERTIFIED_STRICTLY_BETTER"
    elif ua_hi < ub_lo - eps:
        status = "CERTIFIED_STRICTLY_WORSE"
    elif ua_lo >= ub_hi - eps:
        status = "CERTIFIED_GE"
    else:
        status = "OVERLAPPING_UNCERTAIN"

    return {
        **base_meta,
        "status": status,
        "comparison_mode": "independent_interval",
        "paired_diff_ci": None,
        "point_delta_oriented": point_delta,
        "exact_zero_width_tie": exact_tie,
        "reason": None,
    }


def compare_candidates_interval_pareto(
    record_a: Mapping[str, Any],
    record_b: Mapping[str, Any],
    *,
    objectives: Sequence[str | Mapping[str, Any] | Sequence[Any]] | None = None,
    paired_diff_cis: Mapping[str, Sequence[float]] | None = None,
    paired_diff_is_oriented: bool = True,
    enforce_cost_provenance: bool = True,
    allow_cross_tier_pooling: bool = False,
    delta_max: float | None = None,
    min_utility_floor: float | None = None,
    require_complete_cost: bool = True,
    eps: float = _EPS,
) -> dict[str, Any]:
    """Compare candidate A against candidate B under non-compensatory interval-aware 5D Pareto."""
    tier, tiers_present = _enforce_single_evidence_tier(
        [record_a, record_b], allow_cross_tier_pooling=allow_cross_tier_pooling
    )

    obj_specs = [_normalize_objective_spec(o) for o in (DEFAULT_5D_OBJECTIVES if objectives is None else objectives)]
    if not obj_specs:
        raise ValueError("objectives must contain at least one objective axis")

    qual_a = qualify_non_compensatory(
        record_a,
        delta_max=delta_max,
        min_utility_floor=min_utility_floor,
        require_complete_cost=require_complete_cost,
        eps=eps,
    )
    qual_b = qualify_non_compensatory(
        record_b,
        delta_max=delta_max,
        min_utility_floor=min_utility_floor,
        require_complete_cost=require_complete_cost,
        eps=eps,
    )

    cid_a = _extract_candidate_id(record_a, fallback_index=0)
    cid_b = _extract_candidate_id(record_b, fallback_index=1)

    axis_results: dict[str, dict[str, Any]] = {}
    paired_map = paired_diff_cis or {}

    for spec in obj_specs:
        name = spec["name"]
        path = spec["path"]
        raw_a = _extract_record_metric_raw(record_a, path)
        raw_b = _extract_record_metric_raw(record_b, path)
        p_ci = paired_map.get(name)
        if p_ci is None:
            p_ci = paired_map.get(path)
        axis_results[name] = compare_interval_metric(
            raw_a,
            raw_b,
            higher_is_better=spec["higher_is_better"],
            is_cost_axis=spec["is_cost_axis"],
            enforce_cost_provenance=enforce_cost_provenance,
            paired_diff_ci=p_ci,
            paired_diff_is_oriented=paired_diff_is_oriented,
            eps=eps,
        )

    # Non-compensatory admissibility is strictly evaluated outside Pareto comparisons
    if not qual_a["admissible"]:
        relation = "INADMISSIBLE_CANDIDATE"
        point_dominates = False
    elif not qual_b["admissible"]:
        relation = "B_INADMISSIBLE"
        point_dominates = False
    else:
        statuses = [res["status"] for res in axis_results.values()]
        has_missing_or_mismatch = any(s in ("MISSING_METRIC", "PROVENANCE_MISMATCH") for s in statuses)
        if has_missing_or_mismatch:
            point_dominates = False
        else:
            deltas = [float(res["point_delta_oriented"]) for res in axis_results.values()]
            point_dominates = all(d >= -eps for d in deltas) and any(d > eps for d in deltas)

        if any(s == "CERTIFIED_STRICTLY_WORSE" for s in statuses):
            relation = "CANNOT_DOMINATE"
        elif all(s in ("CERTIFIED_STRICTLY_BETTER", "CERTIFIED_GE") for s in statuses):
            if any(s == "CERTIFIED_STRICTLY_BETTER" for s in statuses):
                relation = "CERTIFIED_DOMINATES"
            elif all(res["exact_zero_width_tie"] for res in axis_results.values()):
                relation = "EXACT_TIE"
            else:
                relation = "UNRESOLVED"
        else:
            relation = "UNRESOLVED"

    unresolved_axes = [
        name
        for name, res in axis_results.items()
        if res["status"] in ("OVERLAPPING_UNCERTAIN", "MISSING_METRIC", "PROVENANCE_MISMATCH")
        or (res["status"] == "CERTIFIED_GE" and not res["exact_zero_width_tie"] and relation == "UNRESOLVED")
    ]
    strictly_better_axes = [name for name, res in axis_results.items() if res["status"] == "CERTIFIED_STRICTLY_BETTER"]
    strictly_worse_axes = [name for name, res in axis_results.items() if res["status"] == "CERTIFIED_STRICTLY_WORSE"]
    provenance_mismatch_axes = [name for name, res in axis_results.items() if res["status"] == "PROVENANCE_MISMATCH"]
    missing_metric_axes = [name for name, res in axis_results.items() if res["status"] == "MISSING_METRIC"]

    return {
        "candidate_a": cid_a,
        "candidate_b": cid_b,
        "evidence_tier": tier,
        "evidence_tiers_present": tiers_present,
        "relation": relation,
        "point_dominates": point_dominates,
        "a_admissible": qual_a["admissible"],
        "b_admissible": qual_b["admissible"],
        "a_qualification": qual_a,
        "b_qualification": qual_b,
        "objectives": obj_specs,
        "axis_comparisons": axis_results,
        "strictly_better_axes": strictly_better_axes,
        "strictly_worse_axes": strictly_worse_axes,
        "unresolved_axes": unresolved_axes,
        "provenance_mismatch_axes": provenance_mismatch_axes,
        "missing_metric_axes": missing_metric_axes,
    }


def compute_interval_pareto_frontier(
    records: Sequence[Mapping[str, Any]],
    *,
    objectives: Sequence[str | Mapping[str, Any] | Sequence[Any]] | None = None,
    paired_diff_cis_by_pair: Mapping[tuple[str, str] | str, Mapping[str, Sequence[float]]] | None = None,
    paired_diff_is_oriented: bool = True,
    enforce_cost_provenance: bool = True,
    allow_cross_tier_pooling: bool = False,
    delta_max: float | None = None,
    min_utility_floor: float | None = None,
    require_complete_cost: bool = True,
    eps: float = _EPS,
) -> dict[str, Any]:
    """Compute interval-aware, non-compensatory Pareto frontier within a single evidence tier.

    Raises `ValueError` if records span multiple `evidence_tier`s and
    `allow_cross_tier_pooling=False` (default).
    """
    obj_specs = [_normalize_objective_spec(o) for o in (DEFAULT_5D_OBJECTIVES if objectives is None else objectives)]
    if not obj_specs:
        raise ValueError("objectives must contain at least one objective axis")

    if not records:
        return {
            "evidence_tier": None,
            "evidence_tiers_present": [],
            "cross_tier_pooling_allowed": bool(allow_cross_tier_pooling),
            "objectives": obj_specs,
            "enforce_cost_provenance": bool(enforce_cost_provenance),
            "qualification_status": "HOLD_EMPTY_CANDIDATE_SET",
            "n_candidates": 0,
            "n_admissible": 0,
            "n_inadmissible": 0,
            "admissible_candidates": [],
            "inadmissible_candidates": [],
            "point_nondominated_frontier": [],
            "strictly_certified_frontier": [],
            "plausible_nondominated_frontier": [],
            "unresolved_pairs": [],
            "candidates": {},
            "pairwise": {},
        }

    single_tier, named_tiers = _enforce_single_evidence_tier(
        records, allow_cross_tier_pooling=allow_cross_tier_pooling
    )

    rec_by_id: dict[str, Mapping[str, Any]] = {}
    ordered_ids: list[str] = []
    for idx, rec in enumerate(records):
        cid = _extract_candidate_id(rec, fallback_index=idx)
        if cid in rec_by_id:
            raise ValueError(f"Duplicate candidate_id in frontier input: {cid!r}")
        rec_by_id[cid] = rec
        ordered_ids.append(cid)

    qualifications: dict[str, dict[str, Any]] = {}
    admissible_ids: list[str] = []
    inadmissible_ids: list[str] = []
    for cid in ordered_ids:
        qual = qualify_non_compensatory(
            rec_by_id[cid],
            delta_max=delta_max,
            min_utility_floor=min_utility_floor,
            require_complete_cost=require_complete_cost,
            eps=eps,
        )
        qualifications[cid] = qual
        if qual["admissible"]:
            admissible_ids.append(cid)
        else:
            inadmissible_ids.append(cid)

    pair_lookup = paired_diff_cis_by_pair or {}
    pairwise: dict[str, dict[str, Any]] = {}
    cert_dominated_by: dict[str, list[str]] = {cid: [] for cid in ordered_ids}
    unresolved_against: dict[str, list[str]] = {cid: [] for cid in ordered_ids}
    point_dominated_by: dict[str, list[str]] = {cid: [] for cid in ordered_ids}
    unresolved_pairs: list[dict[str, Any]] = []

    for cid_a in admissible_ids:
        for cid_b in admissible_ids:
            if cid_a == cid_b:
                continue
            pair_key = f"{cid_a}__vs__{cid_b}"
            p_cis = pair_lookup.get((cid_a, cid_b))
            if p_cis is None:
                p_cis = pair_lookup.get(pair_key)

            pw = compare_candidates_interval_pareto(
                rec_by_id[cid_a],
                rec_by_id[cid_b],
                objectives=obj_specs,
                paired_diff_cis=p_cis,
                paired_diff_is_oriented=paired_diff_is_oriented,
                enforce_cost_provenance=enforce_cost_provenance,
                allow_cross_tier_pooling=allow_cross_tier_pooling,
                delta_max=delta_max,
                min_utility_floor=min_utility_floor,
                require_complete_cost=require_complete_cost,
                eps=eps,
            )
            pairwise[pair_key] = pw
            if pw["relation"] == "CERTIFIED_DOMINATES":
                cert_dominated_by[cid_b].append(cid_a)
            elif pw["relation"] == "UNRESOLVED":
                unresolved_against[cid_b].append(cid_a)
                unresolved_pairs.append(
                    {
                        "candidate_a": cid_a,
                        "candidate_b": cid_b,
                        "relation": "UNRESOLVED",
                        "unresolved_axes": pw["unresolved_axes"],
                        "provenance_mismatch_axes": pw["provenance_mismatch_axes"],
                        "missing_metric_axes": pw["missing_metric_axes"],
                    }
                )
            if pw["point_dominates"]:
                point_dominated_by[cid_b].append(cid_a)

    point_nondominated_frontier: list[str] = []
    strictly_certified_frontier: list[str] = []
    plausible_nondominated_frontier: list[str] = []
    candidate_summaries: dict[str, dict[str, Any]] = {}

    for cid in ordered_ids:
        qual = qualifications[cid]
        is_adm = bool(qual["admissible"])
        pt_nd = is_adm and len(point_dominated_by[cid]) == 0
        plaus_nd = is_adm and len(cert_dominated_by[cid]) == 0
        strict_nd = plaus_nd and len(unresolved_against[cid]) == 0

        if pt_nd:
            point_nondominated_frontier.append(cid)
        if plaus_nd:
            plausible_nondominated_frontier.append(cid)
        if strict_nd:
            strictly_certified_frontier.append(cid)

        candidate_summaries[cid] = {
            "candidate_id": cid,
            "evidence_tier": _extract_evidence_tier(rec_by_id[cid]),
            "admissible": is_adm,
            "qualification_status": qual["qualification_status"],
            "qualification": qual,
            "point_nondominated": pt_nd,
            "interval_certified_nondominated": strict_nd,
            "plausible_nondominated": plaus_nd,
            "certified_dominated_by": cert_dominated_by[cid],
            "unresolved_against": unresolved_against[cid],
            "point_dominated_by": point_dominated_by[cid],
        }

    return {
        "evidence_tier": single_tier,
        "evidence_tiers_present": named_tiers,
        "cross_tier_pooling_allowed": bool(allow_cross_tier_pooling),
        "objectives": obj_specs,
        "enforce_cost_provenance": bool(enforce_cost_provenance),
        "qualification_status": "QUALIFIED" if admissible_ids else "HOLD_NO_ADMISSIBLE_CANDIDATES",
        "n_candidates": len(ordered_ids),
        "n_admissible": len(admissible_ids),
        "n_inadmissible": len(inadmissible_ids),
        "admissible_candidates": admissible_ids,
        "inadmissible_candidates": inadmissible_ids,
        "point_nondominated_frontier": point_nondominated_frontier,
        "strictly_certified_frontier": strictly_certified_frontier,
        "plausible_nondominated_frontier": plausible_nondominated_frontier,
        "unresolved_pairs": unresolved_pairs,
        "candidates": candidate_summaries,
        "pairwise": pairwise,
    }


# ---------------------------------------------------------------------------
# 3. Amortized Deployment-vs-Adaptation Lifecycle Economics
# ---------------------------------------------------------------------------


def _is_cb23_record_dict(obj: Any) -> bool:
    return isinstance(obj, Mapping) and any(
        k in obj for k in ("deployment_cost_vector", "adaptation_cost_vector", "non_compensatory_gates")
    )


def _combine_lifecycle_measurement_class(dep_cls: str | None, adapt_cls: str | None) -> str | None:
    if dep_cls in MISSING_MEASUREMENT_CLASSES or adapt_cls in MISSING_MEASUREMENT_CLASSES:
        return "not_measured"
    if dep_cls == "simulated" or adapt_cls == "simulated":
        return "simulated"
    if dep_cls == "estimated" or adapt_cls == "estimated":
        return "estimated"
    if dep_cls == "zero_exact" and adapt_cls == "zero_exact":
        return "zero_exact"
    if dep_cls in MEASURED_OR_EXACT_CLASSES and adapt_cls in MEASURED_OR_EXACT_CLASSES:
        return "measured"
    if dep_cls is None and adapt_cls is None:
        return None
    return dep_cls or adapt_cls


def _wrap_metric_with_optional_ci(
    val_or_dict: Any,
    ci_95: Sequence[float] | None = None,
    measurement_class: str | None = None,
) -> Any:
    if isinstance(val_or_dict, Mapping):
        if ci_95 is None and measurement_class is None:
            return val_or_dict
        merged = dict(val_or_dict)
        if ci_95 is not None:
            merged["ci_95"] = list(ci_95)
        if measurement_class is not None:
            merged["measurement_class"] = measurement_class
        return merged
    if ci_95 is not None or measurement_class is not None:
        return {
            "value": val_or_dict,
            "ci_95": list(ci_95) if ci_95 is not None else None,
            "measurement_class": measurement_class,
        }
    return val_or_dict


def compute_lifecycle_cost(
    record_or_deploy: Mapping[str, Any] | float | int | Fraction | None = None,
    adaptation_or_horizon: Mapping[str, Any] | float | int | Fraction | None = None,
    query_horizon: int | float | Fraction | None = None,
    *,
    record: Mapping[str, Any] | None = None,
    deployment_gpu_seconds_per_query: Mapping[str, Any] | float | int | Fraction | None = None,
    adaptation_gpu_hours: Mapping[str, Any] | float | int | Fraction | None = None,
    deployment_ci_95: Sequence[float] | None = None,
    adaptation_ci_95: Sequence[float] | None = None,
    deployment_measurement_class: str | None = None,
    adaptation_measurement_class: str | None = None,
    eps: float = _EPS,
) -> dict[str, Any]:
    """Compute exact total lifecycle compute at query horizon Q: ``C_total(Q) = 3600 * C_adapt + Q * c_dep``.

    Propagates both exact `Fraction` values and `[lo, hi]` uncertainty intervals.
    Never coerces missing or `not_measured` deployment/adaptation costs to `0.0`.
    """
    src_record = record
    if src_record is None and _is_cb23_record_dict(record_or_deploy):
        src_record = record_or_deploy  # type: ignore[assignment]
        if query_horizon is None and adaptation_or_horizon is not None:
            query_horizon = adaptation_or_horizon  # type: ignore[assignment]

    if src_record is not None:
        dep_raw = (
            deployment_gpu_seconds_per_query
            if deployment_gpu_seconds_per_query is not None
            else _extract_record_metric_raw(src_record, "deployment_cost_vector.gpu_seconds_per_query")
        )
        adapt_raw = (
            adaptation_gpu_hours
            if adaptation_gpu_hours is not None
            else _extract_record_metric_raw(src_record, "adaptation_cost_vector.adaptation_gpu_hours")
        )
    else:
        dep_raw = (
            deployment_gpu_seconds_per_query
            if deployment_gpu_seconds_per_query is not None
            else record_or_deploy
        )
        adapt_raw = adaptation_gpu_hours if adaptation_gpu_hours is not None else adaptation_or_horizon

    if query_horizon is None:
        raise ValueError("query_horizon (Q) is required for compute_lifecycle_cost")
    q_frac = _as_exact_fraction(query_horizon)
    q_float = _as_finite_float(query_horizon)
    if q_frac is None or q_float is None or q_frac < 0:
        raise ValueError(f"query_horizon must be a finite non-negative number, got {query_horizon!r}")

    dep_wrapped = _wrap_metric_with_optional_ci(dep_raw, deployment_ci_95, deployment_measurement_class)
    adapt_wrapped = _wrap_metric_with_optional_ci(adapt_raw, adaptation_ci_95, adaptation_measurement_class)

    p_dep = _parse_typed_metric(dep_wrapped, is_cost_axis=True, eps=eps)
    p_adapt = _parse_typed_metric(adapt_wrapped, is_cost_axis=True, eps=eps)

    if p_dep["missing"] or p_adapt["missing"]:
        missing_parts: list[str] = []
        if p_dep["missing"]:
            missing_parts.append(f"deployment_gpu_seconds_per_query:{p_dep['reason']}")
        if p_adapt["missing"]:
            missing_parts.append(f"adaptation_gpu_hours:{p_adapt['reason']}")
        return {
            "valid": False,
            "query_horizon": q_float,
            "query_horizon_exact": q_frac,
            "value": None,
            "ci_95": None,
            "unit": "gpu_seconds",
            "measurement_class": "not_measured",
            "total_gpu_seconds": None,
            "total_gpu_seconds_ci_95": None,
            "total_gpu_seconds_exact": None,
            "total_gpu_seconds_ci_exact": None,
            "adaptation_gpu_seconds": None,
            "deployment_gpu_seconds": None,
            "amortized_gpu_seconds_per_query": None,
            "amortized_gpu_seconds_per_query_ci_95": None,
            "deployment_measurement_class": p_dep["measurement_class"],
            "adaptation_measurement_class": p_adapt["measurement_class"],
            "reason": ";".join(missing_parts),
        }

    sec_per_hr = Fraction(SECONDS_PER_HOUR, 1)
    adapt_s_exact = sec_per_hr * p_adapt["exact_value"]
    adapt_s_lo_exact = sec_per_hr * p_adapt["exact_lo"]
    adapt_s_hi_exact = sec_per_hr * p_adapt["exact_hi"]

    deploy_s_exact = q_frac * p_dep["exact_value"]
    deploy_s_lo_exact = q_frac * p_dep["exact_lo"]
    deploy_s_hi_exact = q_frac * p_dep["exact_hi"]

    total_exact = adapt_s_exact + deploy_s_exact
    total_lo_exact = adapt_s_lo_exact + deploy_s_lo_exact
    total_hi_exact = adapt_s_hi_exact + deploy_s_hi_exact

    total_f = float(total_exact)
    total_lo_f = float(total_lo_exact)
    total_hi_f = float(total_hi_exact)

    if q_frac > 0:
        amort_exact: Fraction | None = total_exact / q_frac
        amort_f: float | None = float(amort_exact)
        amort_ci: list[float] | None = [float(total_lo_exact / q_frac), float(total_hi_exact / q_frac)]
    else:
        amort_exact = None
        amort_f = None
        amort_ci = None

    combined_cls = _combine_lifecycle_measurement_class(
        p_dep["measurement_class"], p_adapt["measurement_class"]
    )

    return {
        "valid": True,
        "query_horizon": q_float,
        "query_horizon_exact": q_frac,
        "value": total_f,
        "ci_95": [total_lo_f, total_hi_f],
        "unit": "gpu_seconds",
        "measurement_class": combined_cls,
        "total_gpu_seconds": total_f,
        "total_gpu_seconds_ci_95": [total_lo_f, total_hi_f],
        "total_gpu_seconds_exact": total_exact,
        "total_gpu_seconds_ci_exact": (total_lo_exact, total_hi_exact),
        "adaptation_gpu_seconds": float(adapt_s_exact),
        "adaptation_gpu_seconds_ci_95": [float(adapt_s_lo_exact), float(adapt_s_hi_exact)],
        "deployment_gpu_seconds": float(deploy_s_exact),
        "deployment_gpu_seconds_ci_95": [float(deploy_s_lo_exact), float(deploy_s_hi_exact)],
        "amortized_gpu_seconds_per_query": amort_f,
        "amortized_gpu_seconds_per_query_exact": amort_exact,
        "amortized_gpu_seconds_per_query_ci_95": amort_ci,
        "deployment_measurement_class": p_dep["measurement_class"],
        "adaptation_measurement_class": p_adapt["measurement_class"],
        "reason": None,
    }


def _extract_deploy_adapt_pair(
    spec: Mapping[str, Any],
    *,
    eps: float = _EPS,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Accept either a CB23 5D record or a compact cost dict with deploy/adapt entries."""
    if _is_cb23_record_dict(spec):
        dep_raw = _extract_record_metric_raw(spec, "deployment_cost_vector.gpu_seconds_per_query")
        adapt_raw = _extract_record_metric_raw(spec, "adaptation_cost_vector.adaptation_gpu_hours")
    else:
        dep_raw = None
        for k in (
            "gpu_seconds_per_query",
            "per_query_compute_gpu_sec",
            "deployment_gpu_seconds_per_query",
            "deploy_gpu_seconds_per_query",
            "c_dep",
        ):
            if k in spec:
                dep_raw = spec[k]
                break
        adapt_raw = None
        for k in ("adaptation_gpu_hours", "total_adaptation_gpu_hours", "training_gpu_hours", "C_adapt", "c_adapt"):
            if k in spec:
                adapt_raw = spec[k]
                break
    return (
        _parse_typed_metric(dep_raw, is_cost_axis=True, eps=eps),
        _parse_typed_metric(adapt_raw, is_cost_axis=True, eps=eps),
    )


def compute_adaptation_breakeven(
    base: Mapping[str, Any],
    cand: Mapping[str, Any],
    *,
    enforce_cost_provenance: bool = False,
    eps: float = _EPS,
) -> dict[str, Any]:
    """Compute exact break-even query volume Q* (both `Fraction` and float + uncertainty interval).

    Formula:
        ``Q* = 3600 * (C_adapt(cand) - C_adapt(base)) / (c_dep(base) - c_dep(cand))``

    Statuses:
      - `"BREAKEVEN_FINITE"`: `cand` has higher adaptation cost and strictly lower per-query
        deployment cost, breaking even at exact finite `Q* > 0`.
      - `"IMMEDIATE_WIN_LOWER_ADAPT_AND_DEPLOY"`: `cand` has `<=` adaptation cost AND `<=`
        deployment cost (`Q* = 0`).
      - `"NEVER_BREAKS_EVEN_HIGHER_DEPLOY"`: `cand` does not reduce per-query deployment cost
        (`c_dep(cand) >= c_dep(base)`), so it cannot amortize upfront adaptation cost over Q.
      - `"MISSING_COST_DATA"`: required deployment or adaptation cost is missing / `not_measured`.
      - `"PROVENANCE_MISMATCH"`: only returned when `enforce_cost_provenance=True` and cost
        provenance classes are incompatible.
    """
    b_dep, b_adapt = _extract_deploy_adapt_pair(base, eps=eps)
    c_dep, c_adapt = _extract_deploy_adapt_pair(cand, eps=eps)

    dep_prov_ok, dep_prov_reason = _cost_provenance_compatible(
        b_dep["measurement_class"], c_dep["measurement_class"]
    )
    adapt_prov_ok, adapt_prov_reason = _cost_provenance_compatible(
        b_adapt["measurement_class"], c_adapt["measurement_class"]
    )
    prov_warnings = [r for r in (dep_prov_reason, adapt_prov_reason) if r is not None]

    if b_dep["missing"] or b_adapt["missing"] or c_dep["missing"] or c_adapt["missing"]:
        return {
            "status": "MISSING_COST_DATA",
            "breakeven_queries": None,
            "breakeven_queries_exact": None,
            "breakeven_queries_ci_95": None,
            "breakeven_queries_ci_exact": None,
            "upper_bound_infinite": False,
            "delta_adaptation_gpu_seconds_exact": None,
            "per_query_savings_gpu_seconds_exact": None,
            "provenance_compatible": dep_prov_ok and adapt_prov_ok,
            "provenance_warnings": prov_warnings,
        }

    if enforce_cost_provenance and not (dep_prov_ok and adapt_prov_ok):
        return {
            "status": "PROVENANCE_MISMATCH",
            "breakeven_queries": None,
            "breakeven_queries_exact": None,
            "breakeven_queries_ci_95": None,
            "breakeven_queries_ci_exact": None,
            "upper_bound_infinite": False,
            "delta_adaptation_gpu_seconds_exact": None,
            "per_query_savings_gpu_seconds_exact": None,
            "provenance_compatible": False,
            "provenance_warnings": prov_warnings,
        }

    sec_per_hr = Fraction(SECONDS_PER_HOUR, 1)
    delta_adapt_s = sec_per_hr * (c_adapt["exact_value"] - b_adapt["exact_value"])
    delta_dep_save = b_dep["exact_value"] - c_dep["exact_value"]

    # Interval bounds on numerator (cand - base adaptation) and denominator (base - cand deploy)
    delta_adapt_lo = sec_per_hr * (c_adapt["exact_lo"] - b_adapt["exact_hi"])
    delta_adapt_hi = sec_per_hr * (c_adapt["exact_hi"] - b_adapt["exact_lo"])
    delta_dep_save_lo = b_dep["exact_lo"] - c_dep["exact_hi"]
    delta_dep_save_hi = b_dep["exact_hi"] - c_dep["exact_lo"]

    zero = Fraction(0, 1)

    if delta_adapt_s <= 0 and delta_dep_save >= 0:
        exact_tie = delta_adapt_s == 0 and delta_dep_save == 0
        ci_lo_exact = zero
        if delta_adapt_hi <= 0:
            ci_hi_exact: Fraction | None = zero
            ci_hi_float = 0.0
            upper_inf = False
        elif delta_dep_save_lo > 0:
            ci_hi_exact = delta_adapt_hi / delta_dep_save_lo
            ci_hi_float = float(ci_hi_exact)
            upper_inf = False
        else:
            ci_hi_exact = None
            ci_hi_float = math.inf
            upper_inf = True
        return {
            "status": "IMMEDIATE_WIN_LOWER_ADAPT_AND_DEPLOY",
            "breakeven_queries": 0.0,
            "breakeven_queries_exact": zero,
            "breakeven_queries_ci_95": [0.0, ci_hi_float],
            "breakeven_queries_ci_exact": (ci_lo_exact, ci_hi_exact),
            "upper_bound_infinite": upper_inf,
            "exact_tie_at_all_horizons": exact_tie,
            "delta_adaptation_gpu_seconds_exact": delta_adapt_s,
            "per_query_savings_gpu_seconds_exact": delta_dep_save,
            "provenance_compatible": dep_prov_ok and adapt_prov_ok,
            "provenance_warnings": prov_warnings,
        }

    if delta_dep_save <= 0:
        cand_cheaper_initially = delta_adapt_s < 0
        loses_above_exact: Fraction | None = None
        if cand_cheaper_initially and delta_dep_save < 0:
            loses_above_exact = (-delta_adapt_s) / (-delta_dep_save)
        return {
            "status": "NEVER_BREAKS_EVEN_HIGHER_DEPLOY",
            "breakeven_queries": None,
            "breakeven_queries_exact": None,
            "breakeven_queries_ci_95": None,
            "breakeven_queries_ci_exact": None,
            "upper_bound_infinite": True,
            "cand_cheaper_initially": cand_cheaper_initially,
            "cand_loses_above_queries_exact": loses_above_exact,
            "cand_loses_above_queries": None if loses_above_exact is None else float(loses_above_exact),
            "delta_adaptation_gpu_seconds_exact": delta_adapt_s,
            "per_query_savings_gpu_seconds_exact": delta_dep_save,
            "provenance_compatible": dep_prov_ok and adapt_prov_ok,
            "provenance_warnings": prov_warnings,
        }

    # Classic trade-off: delta_adapt_s > 0 and delta_dep_save > 0
    q_star_exact = delta_adapt_s / delta_dep_save
    q_lo_exact = max(zero, delta_adapt_lo) / delta_dep_save_hi
    if delta_dep_save_lo > 0:
        q_hi_exact: Fraction | None = max(zero, delta_adapt_hi) / delta_dep_save_lo
        q_hi_float = float(q_hi_exact)
        upper_inf = False
    else:
        q_hi_exact = None
        q_hi_float = math.inf
        upper_inf = True

    return {
        "status": "BREAKEVEN_FINITE",
        "breakeven_queries": float(q_star_exact),
        "breakeven_queries_exact": q_star_exact,
        "breakeven_queries_ci_95": [float(q_lo_exact), q_hi_float],
        "breakeven_queries_ci_exact": (q_lo_exact, q_hi_exact),
        "upper_bound_infinite": upper_inf,
        "delta_adaptation_gpu_seconds_exact": delta_adapt_s,
        "per_query_savings_gpu_seconds_exact": delta_dep_save,
        "provenance_compatible": dep_prov_ok and adapt_prov_ok,
        "provenance_warnings": prov_warnings,
    }


# ---------------------------------------------------------------------------
# 4. Resource-Specific Budget Slices
# ---------------------------------------------------------------------------


def _evaluate_budget_predicate(
    record: Mapping[str, Any],
    slice_spec: Mapping[str, Any],
    *,
    conservative_budget_upper_bound: bool = False,
    eps: float = _EPS,
) -> dict[str, Any]:
    """Evaluate a single resource budget predicate fail-closed on missing metrics."""
    kind = str(slice_spec["predicate_kind"])

    if kind in ("metric_le", "metric_eq"):
        path = str(slice_spec["metric_path"])
        limit = float(slice_spec["threshold"])
        parsed = _parse_typed_metric(_extract_record_metric_raw(record, path), is_cost_axis=True, eps=eps)
        if parsed["missing"]:
            return {
                "eligible": False,
                "excluded_reason": "MISSING_BUDGET_METRIC",
                "missing_metrics": [path],
                "observed_value": None,
                "limit": limit,
            }
        check_val = float(parsed["hi"]) if conservative_budget_upper_bound else float(parsed["value"])
        ok = check_val <= limit + eps if kind == "metric_le" else abs(check_val - limit) <= eps
        return {
            "eligible": ok,
            "excluded_reason": None if ok else "EXCEEDS_BUDGET",
            "missing_metrics": [],
            "observed_value": parsed["value"],
            "observed_upper_bound": parsed["hi"],
            "upper_bound_exceeds_budget": bool(float(parsed["hi"]) > limit + eps),
            "limit": limit,
        }

    if kind == "zero_vram_or_accelerator":
        path = str(slice_spec.get("metric_path", "deployment_cost_vector.peak_hbm_bytes"))
        raw_acc = slice_spec.get("allowed_accelerators", ALLOWED_ZERO_VRAM_ACCELERATORS)
        allowed_acc = frozenset(str(a).lower() for a in raw_acc)
        acc = _extract_accelerator_class(record)
        parsed = _parse_typed_metric(_extract_record_metric_raw(record, path), is_cost_axis=True, eps=eps)

        if acc is not None and acc in allowed_acc:
            return {
                "eligible": True,
                "excluded_reason": None,
                "missing_metrics": [],
                "observed_value": parsed["value"],
                "accelerator_class": acc,
                "limit": 0,
            }
        if parsed["missing"]:
            return {
                "eligible": False,
                "excluded_reason": "MISSING_BUDGET_METRIC",
                "missing_metrics": [path],
                "observed_value": None,
                "accelerator_class": acc,
                "limit": 0,
            }
        check_val = float(parsed["hi"]) if conservative_budget_upper_bound else float(parsed["value"])
        ok = abs(check_val) <= eps
        return {
            "eligible": ok,
            "excluded_reason": None if ok else "EXCEEDS_BUDGET",
            "missing_metrics": [],
            "observed_value": parsed["value"],
            "accelerator_class": acc,
            "limit": 0,
        }

    if kind == "lifecycle_horizon":
        q_val = slice_spec["query_horizon"]
        lc = compute_lifecycle_cost(record=record, query_horizon=q_val, eps=eps)
        if not lc["valid"]:
            return {
                "eligible": False,
                "excluded_reason": "MISSING_BUDGET_METRIC",
                "missing_metrics": [
                    "deployment_cost_vector.gpu_seconds_per_query",
                    "adaptation_cost_vector.adaptation_gpu_hours",
                ],
                "observed_value": None,
                "query_horizon": q_val,
                "lifecycle_cost": lc,
            }
        return {
            "eligible": True,
            "excluded_reason": None,
            "missing_metrics": [],
            "observed_value": lc["total_gpu_seconds"],
            "query_horizon": q_val,
            "lifecycle_cost": lc,
        }

    raise ValueError(f"Unsupported budget slice predicate_kind: {kind!r}")


def evaluate_resource_budget_slices(
    records: Sequence[Mapping[str, Any]],
    *,
    slices: Mapping[str, Mapping[str, Any]] | None = None,
    slice_objectives_override: Mapping[str, Sequence[str | Mapping[str, Any] | Sequence[Any]]] | None = None,
    paired_diff_cis_by_pair: Mapping[tuple[str, str] | str, Mapping[str, Sequence[float]]] | None = None,
    enforce_cost_provenance: bool = True,
    allow_cross_tier_pooling: bool = False,
    conservative_budget_upper_bound: bool = False,
    delta_max: float | None = None,
    min_utility_floor: float | None = None,
    require_complete_cost: bool = True,
    eps: float = _EPS,
) -> dict[str, Any]:
    """Evaluate all declared resource budget slices within a single evidence tier.

    For each slice:
      - Filters to budget-eligible candidates (fail-closed: missing required metric is
        tagged `excluded_reason="MISSING_BUDGET_METRIC"`).
      - Separates non-compensatory admissible vs inadmissible candidates.
      - Runs `compute_interval_pareto_frontier` over the slice's declared objectives.
      - Returns slice winners, excluded-by-budget, excluded-by-non-compensatory-gate,
        and unresolved pairs.
    """
    single_tier, named_tiers = _enforce_single_evidence_tier(
        records, allow_cross_tier_pooling=allow_cross_tier_pooling
    )

    active_slices = DEFAULT_RESOURCE_BUDGET_SLICES if slices is None else slices
    overrides = slice_objectives_override or {}
    slice_reports: dict[str, dict[str, Any]] = {}

    for slice_name, slice_spec in active_slices.items():
        eligible_records: list[Mapping[str, Any]] = []
        eligible_ids: list[str] = []
        excluded_by_budget: list[dict[str, Any]] = []
        lifecycle_by_candidate: dict[str, dict[str, Any]] = {}

        for idx, rec in enumerate(records):
            cid = _extract_candidate_id(rec, fallback_index=idx)
            pred = _evaluate_budget_predicate(
                rec,
                slice_spec,
                conservative_budget_upper_bound=conservative_budget_upper_bound,
                eps=eps,
            )
            if pred["eligible"]:
                eligible_records.append(rec)
                eligible_ids.append(cid)
                if "lifecycle_cost" in pred:
                    lifecycle_by_candidate[cid] = pred["lifecycle_cost"]
            else:
                excluded_by_budget.append(
                    {
                        "candidate_id": cid,
                        "excluded_reason": pred["excluded_reason"],
                        "missing_metrics": pred["missing_metrics"],
                        "observed_value": pred.get("observed_value"),
                        "limit": pred.get("limit"),
                    }
                )

        slice_objs = overrides.get(slice_name, slice_spec.get("objectives", DEFAULT_5D_OBJECTIVES))
        frontier = compute_interval_pareto_frontier(
            eligible_records,
            objectives=slice_objs,
            paired_diff_cis_by_pair=paired_diff_cis_by_pair,
            enforce_cost_provenance=enforce_cost_provenance,
            allow_cross_tier_pooling=allow_cross_tier_pooling,
            delta_max=delta_max,
            min_utility_floor=min_utility_floor,
            require_complete_cost=require_complete_cost,
            eps=eps,
        )

        excluded_by_gate = [
            {
                "candidate_id": cid,
                "qualification_status": frontier["candidates"][cid]["qualification_status"],
                "failed_hard_gates": frontier["candidates"][cid]["qualification"]["failed_hard_gates"],
                "cost_complete": frontier["candidates"][cid]["qualification"]["cost_complete"],
                "aggregate_masked_regression": frontier["candidates"][cid]["qualification"][
                    "aggregate_masked_regression"
                ],
                "aggregate_masked_gate_violation": frontier["candidates"][cid]["qualification"][
                    "aggregate_masked_gate_violation"
                ],
            }
            for cid in frontier["inadmissible_candidates"]
        ]

        report_entry: dict[str, Any] = {
            "slice_id": slice_name,
            "description": slice_spec.get("description", ""),
            "predicate_kind": slice_spec["predicate_kind"],
            "n_total_candidates": len(records),
            "n_budget_eligible": len(eligible_ids),
            "n_admissible_eligible": frontier["n_admissible"],
            "budget_eligible_candidates": eligible_ids,
            "admissible_candidates": frontier["admissible_candidates"],
            "strictly_certified_winners": frontier["strictly_certified_frontier"],
            "plausible_nondominated_winners": frontier["plausible_nondominated_frontier"],
            "point_nondominated_winners": frontier["point_nondominated_frontier"],
            "excluded_by_budget": excluded_by_budget,
            "excluded_by_non_compensatory_gate": excluded_by_gate,
            "unresolved_pairs": frontier["unresolved_pairs"],
            "frontier": frontier,
        }
        if lifecycle_by_candidate:
            report_entry["lifecycle_costs"] = lifecycle_by_candidate
        slice_reports[slice_name] = report_entry

    return {
        "evidence_tier": single_tier,
        "evidence_tiers_present": named_tiers,
        "n_candidates": len(records),
        "n_slices": len(slice_reports),
        "slice_names": list(slice_reports.keys()),
        "slices": slice_reports,
    }


# ---------------------------------------------------------------------------
# 5. Exact Rational Counterexample Witnesses
# ---------------------------------------------------------------------------


def exact_compression_masked_regression_witness() -> dict[str, Any]:
    """Exact `Fraction` witness for compression-masked slice regression.

    Proves:
      - Baseline: 4 slices all at `22/25` (`0.88`), mean = `22/25`, persistent MDL = 16 GB.
      - Candidate: `4x` better compression (persistent MDL = 4 GB) and strictly higher
        aggregate mean `9/10 > 22/25` (`(1 + 24/25 + 24/25 + 17/25) / 4 = 9/10`), yet
        worst slice drops from `22/25` to `17/25` (`delta = -1/5 < -1/20 = -delta_max`).
      - Naive aggregate Pareto strictly promotes Candidate over Baseline.
      - CB23 non-compensatory qualification rejects Candidate fail-closed (`HOLD_NON_COMPENSATORY_FAIL`)
        and keeps Baseline as the sole certified frontier winner.
    """
    baseline_slices = {
        "center": Fraction(22, 25),
        "west": Fraction(22, 25),
        "south": Fraction(22, 25),
        "north": Fraction(22, 25),
    }
    candidate_slices = {
        "center": Fraction(25, 25),
        "west": Fraction(24, 25),
        "south": Fraction(24, 25),
        "north": Fraction(17, 25),
    }
    delta_max_q = Fraction(1, 20)

    baseline_mean = sum(baseline_slices.values(), Fraction(0, 1)) / Fraction(4, 1)
    candidate_mean = sum(candidate_slices.values(), Fraction(0, 1)) / Fraction(4, 1)
    mean_gain = candidate_mean - baseline_mean

    slice_deltas = {k: candidate_slices[k] - baseline_slices[k] for k in baseline_slices}
    worst_slice_name = min(slice_deltas, key=lambda k: slice_deltas[k])
    worst_slice_delta = slice_deltas[worst_slice_name]

    base_mdl = Fraction(16_000_000_000, 1)
    cand_mdl = Fraction(4_000_000_000, 1)
    compression_ratio = base_mdl / cand_mdl

    # Verify exact rational assertions
    agg_strictly_higher = candidate_mean > baseline_mean
    compression_4x = compression_ratio == Fraction(4, 1)
    slice_floor_violated = worst_slice_delta < -delta_max_q

    # Build CB23 records (deliberately setting raw gate correctness=True on candidate to prove
    # qualify_non_compensatory independently catches the worst_slice_delta < -delta_max violation!)
    baseline_rec = _make_witness_record(
        candidate_id="baseline_uncompressed",
        evidence_tier="CB23_WITNESS",
        utility=baseline_mean,
        semantic_fidelity=Fraction(22, 25),
        ood_transfer=Fraction(22, 25),
        deploy_gpu_s=Fraction(4, 100),
        adapt_gpu_h=Fraction(0, 1),
        gates={g: True for g in HARD_GATES},
        persistent_mdl_bytes=int(base_mdl),
        peak_hbm_bytes=16 * GIB,
        worst_slice_delta=0.0,
        delta_max=float(delta_max_q),
        anchor_utility=float(baseline_mean),
    )
    candidate_rec = _make_witness_record(
        candidate_id="candidate_4x_compressed_masked",
        evidence_tier="CB23_WITNESS",
        utility=candidate_mean,
        semantic_fidelity=Fraction(9, 10),
        ood_transfer=Fraction(9, 10),
        deploy_gpu_s=Fraction(1, 100),
        adapt_gpu_h=Fraction(0, 1),
        gates={g: True for g in HARD_GATES},
        persistent_mdl_bytes=int(cand_mdl),
        peak_hbm_bytes=4 * GIB,
        worst_slice_delta=float(worst_slice_delta),
        delta_max=float(delta_max_q),
        aggregate_masked_regression=False,  # Independently detected by qualify_non_compensatory!
        anchor_utility=float(baseline_mean),
    )

    # Naive aggregate Pareto (ignoring slice floor): candidate strictly beats baseline on utility & MDL
    naive_aggregate_pareto_promotes = (
        candidate_mean > baseline_mean
        and cand_mdl < base_mdl
        and Fraction(1, 100) < Fraction(4, 100)
    )

    # CB23 fail-closed qualification + frontier
    base_qual = qualify_non_compensatory(baseline_rec)
    cand_qual = qualify_non_compensatory(candidate_rec)
    pw = compare_candidates_interval_pareto(candidate_rec, baseline_rec)
    frontier = compute_interval_pareto_frontier(
        [baseline_rec, candidate_rec],
        objectives=(
            "verified_retained_utility",
            "semantic_fidelity",
            "out_of_domain_transfer",
            "deployment_cost_vector.persistent_mdl_bytes",
            "adaptation_cost_vector.adaptation_gpu_hours",
        ),
    )

    verified = bool(
        baseline_mean == Fraction(22, 25)
        and candidate_mean == Fraction(9, 10)
        and agg_strictly_higher
        and compression_4x
        and worst_slice_delta == Fraction(-1, 5)
        and slice_floor_violated
        and naive_aggregate_pareto_promotes
        and base_qual["admissible"] is True
        and cand_qual["admissible"] is False
        and cand_qual["qualification_status"] == "HOLD_NON_COMPENSATORY_FAIL"
        and cand_qual["failed_hard_gates"] == ["correctness"]
        and cand_qual["aggregate_masked_regression"] is True
        and cand_qual["aggregate_masked_gate_violation"] is True
        and pw["relation"] == "INADMISSIBLE_CANDIDATE"
        and frontier["strictly_certified_frontier"] == ["baseline_uncompressed"]
        and frontier["inadmissible_candidates"] == ["candidate_4x_compressed_masked"]
    )
    if not verified:  # pragma: no cover
        raise AssertionError("Compression-masked regression witness verification failed")

    return {
        "witness_name": "cb23_compression_masked_regression_witness",
        "baseline_slices_exact": baseline_slices,
        "candidate_slices_exact": candidate_slices,
        "baseline_mean_exact": baseline_mean,
        "candidate_mean_exact": candidate_mean,
        "mean_gain_exact": mean_gain,
        "worst_slice_name": worst_slice_name,
        "worst_slice_delta_exact": worst_slice_delta,
        "delta_max_exact": delta_max_q,
        "compression_ratio_exact": compression_ratio,
        "naive_aggregate_pareto_promotes_candidate": naive_aggregate_pareto_promotes,
        "cb23_candidate_qualification": cand_qual,
        "cb23_pairwise_relation": pw["relation"],
        "cb23_frontier_winners": frontier["strictly_certified_frontier"],
        "verified": verified,
    }


def exact_deployment_vs_adaptation_witness() -> dict[str, Any]:
    """Exact `Fraction` witness for 4D-projection mirage vs 5D deployment-adaptation economics.

    Proves:
      - Baseline: `c_dep = 3/250` GPU-s/query, `C_adapt = 0` GPU-hours.
      - Candidate: `3x` cheaper deployment (`c_dep = 1/250` GPU-s/query) but `120` GPU-hours
        upfront adaptation (`432,000` GPU-seconds).
      - Exact rational break-even: `Q* = 3600 * 120 / (3/250 - 1/250) = 54,000,000` queries.
      - In 4D deployment-only projection, Candidate `CERTIFIED_DOMINATES` Baseline.
      - In full 5D, Candidate `CANNOT_DOMINATE` Baseline (strictly worse on adaptation cost).
      - For EVERY `Q < 54,000,000`, `C_total(cand, Q) - C_total(base, Q) = (54,000,000 - Q) / 125 > 0`,
        so Candidate strictly loses total lifecycle compute!
    """
    base_dep = Fraction(3, 250)
    cand_dep = Fraction(1, 250)
    base_adapt = Fraction(0, 1)
    cand_adapt = Fraction(120, 1)
    speedup_ratio = base_dep / cand_dep
    expected_q_star = Fraction(54_000_000, 1)

    baseline_rec = _make_witness_record(
        candidate_id="base_zero_adapt",
        evidence_tier="CB23_WITNESS",
        utility=Fraction(9, 10),
        semantic_fidelity=Fraction(9, 10),
        ood_transfer=Fraction(9, 10),
        deploy_gpu_s=base_dep,
        adapt_gpu_h=base_adapt,
        gates={g: True for g in HARD_GATES},
        adapt_measurement_class="zero_exact",
    )
    candidate_rec = _make_witness_record(
        candidate_id="cand_120gpuh_3x_faster_deploy",
        evidence_tier="CB23_WITNESS",
        utility=Fraction(9, 10),
        semantic_fidelity=Fraction(9, 10),
        ood_transfer=Fraction(9, 10),
        deploy_gpu_s=cand_dep,
        adapt_gpu_h=cand_adapt,
        gates={g: True for g in HARD_GATES},
        adapt_measurement_class="measured",
    )

    breakeven = compute_adaptation_breakeven(baseline_rec, candidate_rec)

    # 4D projection omitting adaptation_cost_vector
    objectives_4d = (
        "verified_retained_utility",
        "semantic_fidelity",
        "out_of_domain_transfer",
        "deployment_cost_vector.gpu_seconds_per_query",
    )
    pw_4d = compare_candidates_interval_pareto(candidate_rec, baseline_rec, objectives=objectives_4d)
    pw_5d_cand_vs_base = compare_candidates_interval_pareto(
        candidate_rec, baseline_rec, objectives=DEFAULT_5D_OBJECTIVES
    )
    pw_5d_base_vs_cand = compare_candidates_interval_pareto(
        baseline_rec, candidate_rec, objectives=DEFAULT_5D_OBJECTIVES
    )
    frontier_5d = compute_interval_pareto_frontier(
        [baseline_rec, candidate_rec], objectives=DEFAULT_5D_OBJECTIVES
    )

    # Exact lifecycle comparisons across key query horizons
    horizon_checks: dict[int, dict[str, Any]] = {}
    for q_val in (10_000, 53_999_999, 54_000_000, 54_000_001, 100_000_000):
        lc_base = compute_lifecycle_cost(record=baseline_rec, query_horizon=q_val)
        lc_cand = compute_lifecycle_cost(record=candidate_rec, query_horizon=q_val)
        diff_cand_minus_base = lc_cand["total_gpu_seconds_exact"] - lc_base["total_gpu_seconds_exact"]
        formula_check = (expected_q_star - Fraction(q_val, 1)) * Fraction(1, 125)
        assert diff_cand_minus_base == formula_check
        horizon_checks[q_val] = {
            "base_total_gpu_seconds_exact": lc_base["total_gpu_seconds_exact"],
            "cand_total_gpu_seconds_exact": lc_cand["total_gpu_seconds_exact"],
            "cand_minus_base_exact": diff_cand_minus_base,
            "cand_loses_lifecycle_cost": diff_cand_minus_base > 0,
            "exact_tie": diff_cand_minus_base == 0,
            "cand_wins_lifecycle_cost": diff_cand_minus_base < 0,
        }

    # Verify via horizon resource budget slices (short_horizon_q10k vs long_horizon_q100m)
    horizon_slices = evaluate_resource_budget_slices(
        [baseline_rec, candidate_rec],
        slices={
            "short_horizon_q10k": DEFAULT_RESOURCE_BUDGET_SLICES["short_horizon_q10k"],
            "long_horizon_q100m": DEFAULT_RESOURCE_BUDGET_SLICES["long_horizon_q100m"],
        },
    )
    short_winners = horizon_slices["slices"]["short_horizon_q10k"]["strictly_certified_winners"]
    long_winners = horizon_slices["slices"]["long_horizon_q100m"]["strictly_certified_winners"]

    verified = bool(
        speedup_ratio == Fraction(3, 1)
        and breakeven["status"] == "BREAKEVEN_FINITE"
        and breakeven["breakeven_queries_exact"] == expected_q_star
        and breakeven["breakeven_queries"] == 54_000_000.0
        and pw_4d["relation"] == "CERTIFIED_DOMINATES"
        and pw_5d_cand_vs_base["relation"] == "CANNOT_DOMINATE"
        and pw_5d_base_vs_cand["relation"] == "CANNOT_DOMINATE"
        and set(frontier_5d["strictly_certified_frontier"]) == {
            "base_zero_adapt",
            "cand_120gpuh_3x_faster_deploy",
        }
        and horizon_checks[10_000]["cand_loses_lifecycle_cost"] is True
        and horizon_checks[53_999_999]["cand_loses_lifecycle_cost"] is True
        and horizon_checks[54_000_000]["exact_tie"] is True
        and horizon_checks[54_000_001]["cand_wins_lifecycle_cost"] is True
        and horizon_checks[100_000_000]["cand_wins_lifecycle_cost"] is True
        and short_winners == ["base_zero_adapt"]
        and long_winners == ["cand_120gpuh_3x_faster_deploy"]
    )
    if not verified:  # pragma: no cover
        raise AssertionError("Deployment-vs-adaptation witness verification failed")

    return {
        "witness_name": "cb23_deployment_vs_adaptation_witness",
        "base_deploy_gpu_s_exact": base_dep,
        "cand_deploy_gpu_s_exact": cand_dep,
        "deployment_speedup_ratio_exact": speedup_ratio,
        "base_adapt_gpu_h_exact": base_adapt,
        "cand_adapt_gpu_h_exact": cand_adapt,
        "breakeven_queries_exact": breakeven["breakeven_queries_exact"],
        "breakeven_queries": breakeven["breakeven_queries"],
        "breakeven_status": breakeven["status"],
        "dominates_in_4d_deployment_projection": pw_4d["relation"] == "CERTIFIED_DOMINATES",
        "relation_in_4d_projection": pw_4d["relation"],
        "relation_in_full_5d": pw_5d_cand_vs_base["relation"],
        "full_5d_strictly_certified_frontier": frontier_5d["strictly_certified_frontier"],
        "algebraic_lifecycle_gap": {
            "formula": "C_total(cand, Q) - C_total(base, Q) = (54_000_000 - Q) / 125",
            "slope_exact": Fraction(-1, 125),
            "intercept_gpu_seconds_exact": Fraction(432_000, 1),
            "root_queries_exact": expected_q_star,
            "cand_loses_for_every_q_below_breakeven": True,
        },
        "horizon_checks": horizon_checks,
        "short_horizon_q10k_winners": short_winners,
        "long_horizon_q100m_winners": long_winners,
        "verified": verified,
    }
