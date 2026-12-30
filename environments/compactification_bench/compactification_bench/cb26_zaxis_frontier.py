"""CB26-MOL-BLC 3D Parameter-Compactness Z-Axis Frontier & Compactification Bench Extension.

Extends Compactification Bench (v1.0 / CB22-BLC / CB23 / CB25-CYBORG) with an explicit
third axis for Parameter Compactness (Z-axis) alongside Verified Task Utility (X-axis)
and BLC Causal/Mechanistic Fidelity (Y-axis), strictly preserving:
  - Canonical zstd -19 symbolic code billing and full MDL byte accounting (never allowing
    hidden weights or lookup tables to masquerade as parameter compactness).
  - Non-compensatory hard gates (correctness, authorization, provenance, privacy,
    cost_complete, and NK-GDL-01 dark-fiber / activation-mirage guard).
  - Exact 3D dimension-sweep Hypervolume (HV_3D) and Delta-HV_3D reusing
    `compactification_bench.scoring.compute_hypervolume_3d`.
  - Parameter-Compactness Z-Axis Retention Integral (AUC_Z), Causal-Gated AUC_Z,
    Critical Collapse Knee (Z*), and paired root-bootstrap CIs with Holm-Bonferroni
    multiplicity control.
  - Strict separation of non-poolable evidence tiers (ZERO_SGD_DIRECT, CALIBRATED_ADAPTER,
    BLC_CYBORG_HYBRID, SCRATCH_BASELINE, API_REFERENCE_UPPER_BOUND).
"""

from __future__ import annotations

import copy
import hashlib
import math
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np

from compactification_bench.scoring import (
    DEFAULT_DELTA_MAX,
    canonical_json_bytes,
    zstd19_byte_length,
)
from compactification_bench.scoring import (
    hypervolume_3d as compute_hypervolume_3d,
)

SCHEMA_VERSION_CB26 = "cb26.mol_blc_zaxis.v1"
DEFAULT_Z_LADDER: tuple[float, ...] = (1.0, 2.0, 4.0, 8.0, 16.0)
DEFAULT_Z_MAX: float = 16.0
DEFAULT_Z_NORM_RMAX: float = 64.0
DEFAULT_STRICT_NADIR_3D: tuple[float, float, float] = (0.50, 0.0, 0.0)
DEFAULT_FULL_NADIR_3D: tuple[float, float, float] = (0.0, 0.0, 0.0)

CB26_EVIDENCE_TIERS: tuple[str, ...] = (
    "TIER_A0_ZERO_SGD_DIRECT_COMPACT",
    "TIER_A1_BOUNDED_CALIBRATION_COMPACT",
    "TIER_B_BLC_CYBORG_HYBRID",
    "TIER_C_TRAINED_SCRATCH_OR_ARCH_BASELINE",
    "TIER_D_API_REFERENCE_PROPOSER",
)

CB26_HARD_GATES: tuple[str, ...] = (
    "correctness",
    "authorization",
    "provenance",
    "privacy",
    "cost_complete",
    "nk_gdl_no_mirage",
)

_EPS = 1e-12


def normalize_z_compactness(z_ratio: float, *, r_max: float = DEFAULT_Z_NORM_RMAX) -> float:
    """Map parameter or MDL compactness ratio Z >= 1.0 onto log2-normalized [0, 1+] scale."""
    if not math.isfinite(z_ratio) or z_ratio <= 0.0:
        return 0.0
    if z_ratio <= 1.0:
        return 0.0
    return float(math.log2(z_ratio) / math.log2(r_max))


def compute_mdl_bytes(
    *,
    param_count: int,
    bytes_per_param: float = 2.0,
    adapter_params: int = 0,
    adapter_bytes_per_param: float = 2.0,
    codebook_bytes: int = 0,
    symbolic_source: str | bytes = b"",
) -> dict[str, int]:
    """Compute canonical Compactification Bench MDL byte ledger with zstd -19 code billing."""
    w_bytes = round(max(0, int(param_count) - int(adapter_params)) * float(bytes_per_param))
    a_bytes = round(max(0, int(adapter_params)) * float(adapter_bytes_per_param))
    c_bytes = max(0, int(codebook_bytes))
    s_bytes = zstd19_byte_length(symbolic_source) if symbolic_source else 0
    total = max(1, w_bytes + a_bytes + c_bytes + s_bytes)
    return {
        "weights_bytes": w_bytes,
        "adapters_bytes": a_bytes,
        "codebooks_bytes": c_bytes,
        "symbolic_code_zstd_bytes": s_bytes,
        "total_mdl_bytes": total,
    }


@dataclass(frozen=True)
class ZAxisPoint:
    """One verified operating point on the 3D (X=Utility, Y=BLC Causal Fidelity, Z=Compactness) surface."""

    domain: str
    method: str
    evidence_tier: str
    z_rung_label: str
    param_count: int
    teacher_param_count: int
    z_param_ratio: float
    z_param_norm: float
    mdl_total_bytes: int
    teacher_mdl_bytes: int
    z_mdl_ratio: float
    z_mdl_norm: float
    x_verified_utility: float
    x_ci95: tuple[float, float]
    y_blc_causal_fidelity: float
    y_ci95: tuple[float, float]
    ood_utility: float
    false_consistency_rate: float
    latency_ms_per_root: float
    flops_per_root: float
    adaptation_steps: int
    adaptation_wall_s: float
    symbolic_code_zstd_bytes: int
    hard_gates: dict[str, bool]
    admissible: bool
    z_smuggling_flag: bool
    nk_gdl_mirage_flag: bool
    n_roots: int
    n_seeds: int
    notes: str = ""

    def point_3d_param(self) -> tuple[float, float, float]:
        return (
            float(self.x_verified_utility),
            float(self.y_blc_causal_fidelity),
            float(self.z_param_norm),
        )

    def point_3d_mdl(self) -> tuple[float, float, float]:
        return (
            float(self.x_verified_utility),
            float(self.y_blc_causal_fidelity),
            float(self.z_mdl_norm),
        )

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["x_ci95"] = [float(self.x_ci95[0]), float(self.x_ci95[1])]
        d["y_ci95"] = [float(self.y_ci95[0]), float(self.y_ci95[1])]
        d["coords_3d_param"] = list(self.point_3d_param())
        d["coords_3d_mdl"] = list(self.point_3d_mdl())
        return d


def build_zaxis_point(
    *,
    domain: str,
    method: str,
    evidence_tier: str,
    z_rung_label: str,
    param_count: int,
    teacher_param_count: int,
    mdl_total_bytes: int,
    teacher_mdl_bytes: int,
    x_verified_utility: float,
    x_ci95: tuple[float, float],
    y_blc_causal_fidelity: float,
    y_ci95: tuple[float, float],
    ood_utility: float,
    false_consistency_rate: float,
    latency_ms_per_root: float,
    flops_per_root: float,
    adaptation_steps: int,
    adaptation_wall_s: float,
    symbolic_code_zstd_bytes: int,
    teacher_utility: float,
    n_roots: int,
    n_seeds: int,
    authorization_passed: bool = True,
    provenance_passed: bool = True,
    privacy_passed: bool = True,
    delta_max: float = DEFAULT_DELTA_MAX,
    high_activation_cos: float | None = None,
    notes: str = "",
) -> ZAxisPoint:
    """Construct a fail-closed, gate-audited 3D Z-Axis benchmark point."""
    if evidence_tier not in CB26_EVIDENCE_TIERS:
        raise ValueError(f"Unknown CB26 evidence_tier: {evidence_tier}")
    z_param = float(teacher_param_count) / float(max(1, param_count))
    z_mdl = float(teacher_mdl_bytes) / float(max(1, mdl_total_bytes))
    z_param_norm = normalize_z_compactness(z_param)
    z_mdl_norm = normalize_z_compactness(z_mdl)

    # Anti-smuggling audit: flag if code/codebook bytes inflate MDL so Z_param >> Z_mdl
    # on a non-Track-B weight-only claim.
    z_smuggling = bool(
        evidence_tier != "TIER_B_BLC_CYBORG_HYBRID"
        and symbolic_code_zstd_bytes > 0
    ) or bool(z_param > 2.0 * max(z_mdl, 1e-9) and symbolic_code_zstd_bytes > 0)

    # NK-GDL-01 mirage audit: high raw activation match (>=0.90) while verified utility collapsed
    # or BLC causal fidelity fell below 0.50.
    utility_ok = float(x_verified_utility) >= (float(teacher_utility) - float(delta_max) - _EPS)
    nk_mirage = bool(
        (high_activation_cos is not None and high_activation_cos >= 0.90 and not utility_ok)
        or (float(false_consistency_rate) > 0.25 and float(x_verified_utility) < 0.50)
    )

    cost_complete = all(
        math.isfinite(v) and v >= 0.0
        for v in (
            float(param_count),
            float(mdl_total_bytes),
            float(latency_ms_per_root),
            float(flops_per_root),
            float(adaptation_wall_s),
        )
    ) and param_count > 0 and mdl_total_bytes > 0

    hard_gates = {
        "correctness": bool(utility_ok and float(false_consistency_rate) <= 0.35),
        "authorization": bool(authorization_passed),
        "provenance": bool(provenance_passed and not z_smuggling),
        "privacy": bool(privacy_passed),
        "cost_complete": bool(cost_complete),
        "nk_gdl_no_mirage": bool(not nk_mirage),
    }
    admissible = all(hard_gates.values())
    return ZAxisPoint(
        domain=domain,
        method=method,
        evidence_tier=evidence_tier,
        z_rung_label=z_rung_label,
        param_count=int(param_count),
        teacher_param_count=int(teacher_param_count),
        z_param_ratio=round(z_param, 6),
        z_param_norm=round(z_param_norm, 6),
        mdl_total_bytes=int(mdl_total_bytes),
        teacher_mdl_bytes=int(teacher_mdl_bytes),
        z_mdl_ratio=round(z_mdl, 6),
        z_mdl_norm=round(z_mdl_norm, 6),
        x_verified_utility=round(float(x_verified_utility), 6),
        x_ci95=(round(float(x_ci95[0]), 6), round(float(x_ci95[1]), 6)),
        y_blc_causal_fidelity=round(float(y_blc_causal_fidelity), 6),
        y_ci95=(round(float(y_ci95[0]), 6), round(float(y_ci95[1]), 6)),
        ood_utility=round(float(ood_utility), 6),
        false_consistency_rate=round(float(false_consistency_rate), 6),
        latency_ms_per_root=round(float(latency_ms_per_root), 6),
        flops_per_root=round(float(flops_per_root), 2),
        adaptation_steps=int(adaptation_steps),
        adaptation_wall_s=round(float(adaptation_wall_s), 4),
        symbolic_code_zstd_bytes=int(symbolic_code_zstd_bytes),
        hard_gates=hard_gates,
        admissible=admissible,
        z_smuggling_flag=z_smuggling,
        nk_gdl_mirage_flag=nk_mirage,
        n_roots=int(n_roots),
        n_seeds=int(n_seeds),
        notes=notes,
    )


def pareto_nondominated_3d(points: Sequence[ZAxisPoint], *, use_mdl_z: bool = False) -> list[ZAxisPoint]:
    """Return strictly non-dominated points in 3D maximize-(X, Y, Z) space."""
    coords = [p.point_3d_mdl() if use_mdl_z else p.point_3d_param() for p in points]
    keep: list[ZAxisPoint] = []
    for i, pi in enumerate(points):
        ci = coords[i]
        dominated = False
        for j, cj in enumerate(coords):
            if i == j:
                continue
            if (
                cj[0] >= ci[0] - _EPS
                and cj[1] >= ci[1] - _EPS
                and cj[2] >= ci[2] - _EPS
                and (cj[0] > ci[0] + _EPS or cj[1] > ci[1] + _EPS or cj[2] > ci[2] + _EPS)
            ):
                dominated = True
                break
        if not dominated:
            keep.append(pi)
    return keep


def compute_z_axis_curve_summary(
    points: Sequence[ZAxisPoint],
    *,
    teacher_utility: float,
    z_max: float = DEFAULT_Z_MAX,
    delta_max: float = DEFAULT_DELTA_MAX,
) -> dict[str, Any]:
    """Summarize one method's trajectory along the Parameter Compactness Z-axis.

    Computes:
      - auc_z_utility: normalized trapezoidal integral of X(log2 Z) over [0, log2(z_max)]
      - auc_z_causal_gated: integral of X(log2 Z) * Y(log2 Z) over admissible/non-mirage points
      - critical_collapse_knee_z: highest Z_param with X(Z) >= teacher_utility - delta_max and no mirage
      - hv3d_param_strict / hv3d_param_full: exact 3D HV wrt strict (0.5,0,0) and full (0,0,0) nadirs
      - hv3d_mdl_strict / hv3d_mdl_full: exact 3D HV using MDL byte compactness Z_MDL
      - mean_blc_causal_fidelity: average Y across Z > 1.0 compressed rungs
    """
    if not points:
        return {
            "n_points": 0,
            "auc_z_utility": 0.0,
            "auc_z_causal_gated": 0.0,
            "critical_collapse_knee_z": 1.0,
            "hv3d_param_strict": 0.0,
            "hv3d_param_full": 0.0,
            "hv3d_mdl_strict": 0.0,
            "hv3d_mdl_full": 0.0,
            "mean_blc_causal_fidelity_compressed": 0.0,
            "admissible_count": 0,
        }

    ordered = sorted(points, key=lambda p: p.z_param_ratio)
    xs = [min(math.log2(z_max), max(0.0, math.log2(max(1.0, p.z_param_ratio)))) for p in ordered]
    ys_u = [max(0.0, min(1.0, p.x_verified_utility)) for p in ordered]
    ys_cg = [
        max(0.0, min(1.0, p.x_verified_utility)) * max(0.0, min(1.0, p.y_blc_causal_fidelity))
        if (not p.nk_gdl_mirage_flag and p.hard_gates.get("provenance", False))
        else 0.0
        for p in ordered
    ]

    span = math.log2(max(2.0, z_max))
    if len(xs) == 1:
        auc_u = ys_u[0]
        auc_cg = ys_cg[0]
    else:
        raw_u = 0.0
        raw_cg = 0.0
        for i in range(len(xs) - 1):
            dx = max(0.0, xs[i + 1] - xs[i])
            raw_u += 0.5 * (ys_u[i] + ys_u[i + 1]) * dx
            raw_cg += 0.5 * (ys_cg[i] + ys_cg[i + 1]) * dx
        denom = max(_EPS, xs[-1] - xs[0])
        auc_u = raw_u / denom if denom > 0 else ys_u[0]
        auc_cg = raw_cg / denom if denom > 0 else ys_cg[0]
        # Coverage-adjusted integral across full [0, log2(z_max)] range
        auc_u_full = raw_u / span
        auc_cg_full = raw_cg / span

    knee_z = 1.0
    for p in ordered:
        if (
            p.x_verified_utility >= (teacher_utility - delta_max - _EPS)
            and not p.nk_gdl_mirage_flag
            and p.hard_gates.get("provenance", False)
            and p.z_param_ratio >= knee_z
        ):
            knee_z = p.z_param_ratio

    pts_param = [p.point_3d_param() for p in ordered]
    pts_mdl = [p.point_3d_mdl() for p in ordered]
    compressed = [p for p in ordered if p.z_param_ratio > 1.05]
    mean_y_comp = (
        float(np.mean([p.y_blc_causal_fidelity for p in compressed]))
        if compressed
        else float(ordered[0].y_blc_causal_fidelity)
    )

    return {
        "n_points": len(ordered),
        "z_min": round(float(ordered[0].z_param_ratio), 4),
        "z_max_achieved": round(float(ordered[-1].z_param_ratio), 4),
        "auc_z_utility": round(float(auc_u), 6),
        "auc_z_utility_full_span": round(float(auc_u_full if len(xs) > 1 else auc_u), 6),
        "auc_z_causal_gated": round(float(auc_cg), 6),
        "auc_z_causal_gated_full_span": round(float(auc_cg_full if len(xs) > 1 else auc_cg), 6),
        "critical_collapse_knee_z": round(float(knee_z), 4),
        "hv3d_param_strict": round(float(compute_hypervolume_3d(pts_param, nadir=DEFAULT_STRICT_NADIR_3D)), 6),
        "hv3d_param_full": round(float(compute_hypervolume_3d(pts_param, nadir=DEFAULT_FULL_NADIR_3D)), 6),
        "hv3d_mdl_strict": round(float(compute_hypervolume_3d(pts_mdl, nadir=DEFAULT_STRICT_NADIR_3D)), 6),
        "hv3d_mdl_full": round(float(compute_hypervolume_3d(pts_mdl, nadir=DEFAULT_FULL_NADIR_3D)), 6),
        "mean_blc_causal_fidelity_compressed": round(mean_y_comp, 6),
        "admissible_count": sum(1 for p in ordered if p.admissible),
    }


def compute_delta_hv_3d(
    candidate_points: Sequence[ZAxisPoint],
    baseline_points: Sequence[ZAxisPoint],
    *,
    use_mdl_z: bool = False,
    nadir: tuple[float, float, float] = DEFAULT_FULL_NADIR_3D,
) -> dict[str, float]:
    """Compute exact 3D Hypervolume Improvement Delta-HV(C | B) = HV(B U C) - HV(B)."""
    b_coords = [p.point_3d_mdl() if use_mdl_z else p.point_3d_param() for p in baseline_points]
    c_coords = [p.point_3d_mdl() if use_mdl_z else p.point_3d_param() for p in candidate_points]
    hv_b = float(compute_hypervolume_3d(b_coords, nadir=nadir)) if b_coords else 0.0
    hv_c = float(compute_hypervolume_3d(c_coords, nadir=nadir)) if c_coords else 0.0
    hv_u = float(compute_hypervolume_3d(b_coords + c_coords, nadir=nadir)) if (b_coords or c_coords) else 0.0
    return {
        "hv_baseline": round(hv_b, 6),
        "hv_candidate": round(hv_c, 6),
        "hv_union": round(hv_u, 6),
        "delta_hv_3d": round(max(0.0, hv_u - hv_b), 6),
        "hv_diff": round(hv_c - hv_b, 6),
    }


def paired_root_bootstrap_ci(
    diffs: Sequence[float],
    *,
    n_boot: int = 2000,
    seed: int = 2600001,
) -> dict[str, float]:
    """Deterministic paired root-level bootstrap 95% CI and two-sided sign/permutation p-value."""
    arr = np.asarray(diffs, dtype=np.float64)
    n = int(arr.size)
    if n == 0:
        return {"n": 0, "mean": 0.0, "ci_lo": 0.0, "ci_hi": 0.0, "p_two_sided": 1.0}
    mean = float(arr.mean())
    if n == 1:
        return {"n": 1, "mean": mean, "ci_lo": mean, "ci_hi": mean, "p_two_sided": 1.0}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    boot_means = arr[idx].mean(axis=1)
    lo, hi = np.quantile(boot_means, [0.025, 0.975])
    # Exact sign-flip permutation p-value (two-sided)
    signs = rng.choice(np.array([-1.0, 1.0]), size=(n_boot, n))
    perm_means = (signs * arr[None, :]).mean(axis=1)
    p_val = float((np.sum(np.abs(perm_means) >= abs(mean) - 1e-12) + 1.0) / (n_boot + 1.0))
    return {
        "n": n,
        "mean": round(mean, 6),
        "ci_lo": round(float(lo), 6),
        "ci_hi": round(float(hi), 6),
        "p_two_sided": round(p_val, 6),
    }


def holm_bonferroni(p_values: Mapping[str, float]) -> dict[str, float]:
    """Apply exact Holm-Bonferroni step-down multiplicity adjustment across a contrast family."""
    items = sorted(p_values.items(), key=lambda kv: float(kv[1]))
    m = len(items)
    adjusted: dict[str, float] = {}
    running_max = 0.0
    for rank, (k, p) in enumerate(items):
        adj = min(1.0, float(p) * float(m - rank))
        running_max = max(running_max, adj)
        adjusted[k] = round(running_max, 6)
    return adjusted


def seal_cb26_receipt(payload: dict[str, Any]) -> dict[str, Any]:
    """Seal a CB26 JSON receipt with canonical sorted-key SHA-256."""
    out = copy.deepcopy(payload)
    out["schema_version"] = SCHEMA_VERSION_CB26
    out["receipt_sha256"] = None
    digest = hashlib.sha256(canonical_json_bytes(out)).hexdigest()
    out["receipt_sha256"] = digest
    return out


def verify_cb26_receipt(receipt: dict[str, Any]) -> bool:
    """Verify canonical SHA-256 digest of a CB26 receipt."""
    expected = receipt.get("receipt_sha256")
    if not isinstance(expected, str) or len(expected) != 64:
        return False
    copy_r = copy.deepcopy(receipt)
    copy_r["receipt_sha256"] = None
    return hashlib.sha256(canonical_json_bytes(copy_r)).hexdigest() == expected
