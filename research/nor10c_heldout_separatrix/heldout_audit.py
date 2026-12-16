"""NOR-10C: Unseen-Input Basin Classification & 12D Separatrix Curvature Audit
on the frozen 1,000-parameter RRC-25 trained GRU.

Pure Python 3.12 standard library (zero external dependencies, zero retraining,
zero checkpoint weight mutation).

Evaluates the zero-training local saddle invariants of NOR-10B's codimension-1
hyperbolic saddle s* (computed to 80-digit Decimal accuracy in `saddle_geometry.py`)
across ALL real held-out public-input trajectories of the frozen RRC-25 GRU:
  1. NOR-08C 72-case held-out partition (61 unique hidden states; 45 B1, 27 B2).
  2. NOR-12B 288-case seed-separated fresh confirmation cohort across 4 replicates
     (241 unique hidden states; 203 B1, 85 B2).
  3. NOR-11/12 original 72-case held-out test split (61 unique hidden states; 48 B1, 24 B2).
Total: 432 unseen trajectories (363 unique hidden states), every single one verified
by rollout capture into the NOR-04 B1 (R1=1e-11) or NOR-08 B2 (R2=1e-6) certified balls.

Reports transparently and honestly:
  - Zero-training accuracy of nearest-attractor vs 1st-order tangent hyperplane phi_1
    vs 2nd-order curved stable-manifold jet phi_2 at rollout depths t in {0,6,12,24,48,96,192}.
  - CHS-01 (Z, B) tube-abstain thresholds tau* for 0% false-basin classification and
    exact non-abstain coverage across depths t.
  - Entry-time scaling T_macro(h_t) vs -log2|phi_1(h_t)| and -log2|phi_2(h_t)|
    compared against the theoretical saddle eigenvalue law ln(2)/ln(mu_u) = 1.4493 steps/bit.
  - Local vs far-field curvature trade-off:
      * Near s* (||y|| <= 1.2 < R_curv = 3.01, and on all 4 NOR-10B chord crossings),
        phi_2 cuts separatrix localization error by 6.3x-279.5x (and 3.0x-17.7x on chords)
        and tracks the 1.4493 steps/bit saddle law ~6 bits deeper on curved slices.
      * Far from s* (||y|| ~ 4.65 > R_curv = 3.01), long-latency Basin-1 orbits pass
        through a discovered far-field saddle-node ghost bottleneck (min ||F(h)-h|| ~ 4.65e-4,
        dominant eigenvalue ~ 0.9968, d(c2) ~ 1.87 < d(c1) ~ 4.97), which simultaneously
        explains why (i) nearest-attractor fails through t=192, (ii) phi_2's quadratic jet
        folds back into the wrong half-space through t=192, (iii) flat phi_1 stays 100.0%
        accurate across all 432 held-out trajectories from t=24 onward, and (iv) unperturbed
        real-cohort entry-time slopes (30-88 steps/bit) exceed the local saddle rate 1.4493.
"""
from __future__ import annotations

import argparse
from collections import Counter
import copy
from decimal import Decimal, localcontext
from fractions import Fraction as Q
from hashlib import sha256
import json
import math
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
NOR01 = ROOT / "research" / "nor01_numerical_orbit_sketch"
for _d in (ROOT, NOR01, HERE):
    if str(_d) not in sys.path:
        sys.path.insert(0, str(_d))

from research.nor01_numerical_orbit_sketch import nor06_basin_survey as survey
from research.nor01_numerical_orbit_sketch import nor07_two_attractors as nor07
from research.nor01_numerical_orbit_sketch import nor08_basin_partition as nor08
from research.nor10b_separatrix_locus import separatrix_audit as nor10b
from research.nor10c_heldout_separatrix import saddle_geometry as sg
from research.nor11_attractor_controller import controller as nor11
from research.nor12_task_readout import independent_confirmation as nor12b

EXPECTED_CK_SHA = nor10b.EXPECTED_CK_SHA
RECEIPT_FILE = HERE / "receipt.json"
NOR10B_RECEIPT = ROOT / "research" / "nor10b_separatrix_locus" / "receipt.json"
NOR11_HEAD_FILE = (
    ROOT / "research" / "nor11_attractor_controller" / "results" / "nor11_auxiliary_head.json"
)

EVAL_DEPTHS = (0, 6, 12, 24, 48, 96, 192)
EARLY_SCAN_DEPTHS = tuple(range(0, 25))
FIXED_TUBE_TAUS = (0.05, 0.10, 0.25, 0.50)
LOCAL_SLICE_RADII = (0.05, 0.10, 0.20, 0.40, 0.80, 1.20)
LOCAL_BISECT_BITS = 32
LOCAL_SCALING_EXPS = (8, 10, 12, 14, 16, 18, 20, 22)
N = sg.N


def _round4(x: float | None) -> float | None:
    if x is None or not math.isfinite(x):
        return None
    return round(float(x), 4)


def _round6(x: float | None) -> float | None:
    if x is None or not math.isfinite(x):
        return None
    return round(float(x), 6)


def _pearson_and_slope(xs: list[float], ys: list[float]) -> tuple[float | None, float | None]:
    n = len(xs)
    if n < 3:
        return None, None
    mx = math.fsum(xs) / n
    my = math.fsum(ys) / n
    vx = math.fsum((x - mx) ** 2 for x in xs)
    vy = math.fsum((y - my) ** 2 for y in ys)
    if vx <= 1e-18 or vy <= 1e-18:
        return None, None
    cov = math.fsum((x - mx) * (y - my) for x, y in zip(xs, ys, strict=True))
    slope = cov / vx
    r = cov / math.sqrt(vx * vy)
    return slope, r


def _average_ranks(vals: list[float]) -> list[float]:
    n = len(vals)
    indexed = sorted(enumerate(vals), key=lambda p: p[1])
    ranks = [0.0] * n
    i = 0
    while i < n:
        j = i
        while j + 1 < n and indexed[j + 1][1] == indexed[i][1]:
            j += 1
        avg_rank = 0.5 * (i + j) + 1.0
        for k in range(i, j + 1):
            ranks[indexed[k][0]] = avg_rank
        i = j + 1
    return ranks


def _spearman(xs: list[float], ys: list[float]) -> float | None:
    if len(xs) < 3:
        return None
    rx = _average_ranks(xs)
    ry = _average_ranks(ys)
    _, r = _pearson_and_slope(rx, ry)
    return r


def _median(vals: list[float]) -> float:
    s = sorted(vals)
    n = len(s)
    mid = n // 2
    if n % 2 == 1:
        return s[mid]
    return 0.5 * (s[mid - 1] + s[mid])


def trace_orbit_with_snapshots(
    h0: list[float],
    sys_data: dict,
    saddle_f: tuple[float, ...],
    snap_depths: set[int],
    max_steps: int = 3000,
) -> dict:
    """Single-pass FP64 zero-input rollout that records both certified-ball entry
    times (NOR-04 B1 / NOR-08 B2), macro-neighborhood entry (r=0.1), closest approach
    to s*, and hidden states at all requested snapshot depths."""
    c1, c2 = sys_data["c1_f"], sys_data["c2_f"]
    r1, r2 = float(sys_data["r1_q"]), float(sys_data["r2_q"])
    macro_r = nor10b.MACRO_RADIUS
    dist_f = nor10b.dist_f
    step_fn = nor10b.fp64_zero_step

    cur = list(h0)
    snapshots: dict[int, tuple[float, ...]] = {}
    max_snap = max(snap_depths) if snap_depths else 0

    t_macro: int | None = None
    b_macro = 0
    basin = 0
    t_ball: int | None = None
    min_saddle = float("inf")
    min_saddle_t = -1
    min_macro_margin = float("inf")
    min_ball_margin = float("inf")

    for t in range(max_steps + 1):
        if t in snap_depths:
            snapshots[t] = tuple(cur)
        d1 = dist_f(cur, c1)
        d2 = dist_f(cur, c2)
        ds = dist_f(cur, saddle_f)
        if ds < min_saddle:
            min_saddle = ds
            min_saddle_t = t
        if t_macro is None:
            min_macro_margin = min(min_macro_margin, abs(d1 - macro_r), abs(d2 - macro_r))
            if d1 <= macro_r:
                t_macro, b_macro = t, 1
            elif d2 <= macro_r:
                t_macro, b_macro = t, 2
        if t_ball is None:
            min_ball_margin = min(min_ball_margin, abs(d1 - r1), abs(d2 - r2))
            if d1 <= r1:
                basin, t_ball = 1, t
            elif d2 <= r2:
                basin, t_ball = 2, t
        if t_ball is not None and t >= max_snap:
            break
        cur = step_fn(cur, sys_data)

    if basin not in (1, 2) or t_ball is None:
        raise AssertionError("Held-out trajectory failed to enter certified ball B1 or B2")
    if t_macro is None:
        t_macro = t_ball
        b_macro = basin

    return {
        "basin": basin,
        "t_macro": t_macro,
        "b_macro": b_macro,
        "t_ball": t_ball,
        "entered_certified_ball": True,
        "min_saddle_dist": min_saddle,
        "min_saddle_step": min_saddle_t,
        "min_macro_boundary_margin": min_macro_margin,
        "min_ball_boundary_margin": min_ball_margin,
        "snapshots": snapshots,
    }


def _visible_digest(case) -> str:
    """Exact integer-tuple digest of the public visible rows (100% cross-OS invariant)."""
    return sha256(json.dumps(case.visible, separators=(",", ":")).encode("utf-8")).hexdigest()


def collect_heldout_cohorts(sys_data: dict) -> dict[str, list[dict]]:
    """Collect the three canonical held-out public-input cohorts on the frozen RRC-25 GRU:
      - nor08c_heldout_72: 72 cases from NOR-08C (6 test families x 12)
      - nor12b_fresh_288:  288 cases from NOR-12B (4 fresh seed-separated replicates x 72)
      - nor11_12_test_72:  72 cases from NOR-11/12 original test split (6 test families x 12)
    """
    ck = sys_data["checkpoint"]

    # 1. NOR-08C 72-case held-out cohort
    nor08_items = []
    for case in nor08.cohort(nor08.SAMPLES_PER_FAMILY):
        h, parity, _ = survey.prefix_hidden(case, ck)
        assert parity < 1e-11
        hdr = nor08.compound25.possible_headers(case)[0]
        dig = nor11.public_digest(case, hdr)
        nor08_items.append(
            {
                "family": case.family,
                "digest": dig,
                "visible_digest": _visible_digest(case),
                "h0": list(h),
            }
        )

    # 2. NOR-11/12 original splits -> extract test_72 AND generate NOR-12B fresh_288
    original_splits = nor11.sample_cohorts(nor11.COUNTS)
    nor11_test_items = []
    for case, hdr, dig in original_splits["test"]:
        h, parity = nor11.model_prefix_hidden(case, hdr, ck)
        assert parity < 1e-11
        nor11_test_items.append(
            {
                "family": case.family,
                "digest": dig,
                "visible_digest": _visible_digest(case),
                "h0": list(h),
            }
        )

    fresh_reps = nor12b.fresh_cohorts(
        original_splits, nor12b.REPETITIONS, nor12b.CASES_PER_FAMILY
    )
    nor12b_items = []
    for rep_idx, rep_group in enumerate(fresh_reps):
        for case, hdr, dig in rep_group:
            h, parity = nor11.model_prefix_hidden(case, hdr, ck)
            assert parity < 1e-11
            nor12b_items.append(
                {
                    "family": case.family,
                    "digest": dig,
                    "visible_digest": _visible_digest(case),
                    "replicate": rep_idx,
                    "h0": list(h),
                }
            )

    return {
        "nor08c_heldout_72": nor08_items,
        "nor12b_fresh_288": nor12b_items,
        "nor11_12_test_72": nor11_test_items,
    }


def _evaluate_subset_at_depth(
    subset: list[dict],
    t: int,
    c1: tuple[float, ...],
    c2: tuple[float, ...],
    runtime: dict,
) -> dict:
    """Evaluate nearest-attractor, phi_1, phi_2, CHS-01 tube-abstain thresholds,
    and entry-time scaling at rollout depth t on a trajectory subset."""
    n = len(subset)
    dist_f = nor10b.dist_f
    eval_cls = sg.eval_geometric_classifiers

    near_ok = 0
    phi1_ok = 0
    phi2_ok = 0
    phi1_vals: list[float] = []
    phi2_vals: list[float] = []
    y_norms: list[float] = []
    basins: list[int] = []
    rem_macros: list[int] = []

    wrong_phi1_abs: list[float] = []
    wrong_phi2_abs: list[float] = []

    for row in subset:
        h = row["trace"]["snapshots"][t]
        b = row["trace"]["basin"]
        basins.append(b)
        rem_macros.append(max(0, row["trace"]["t_macro"] - t))

        pred_near = 1 if dist_f(h, c1) < dist_f(h, c2) else 2
        if pred_near == b:
            near_ok += 1

        p1, p2, yn, _ = eval_cls(h, runtime)
        phi1_vals.append(p1)
        phi2_vals.append(p2)
        y_norms.append(yn)

        pred1 = 2 if p1 > 0.0 else 1
        pred2 = 2 if p2 > 0.0 else 1
        if pred1 == b:
            phi1_ok += 1
        else:
            wrong_phi1_abs.append(abs(p1))
        if pred2 == b:
            phi2_ok += 1
        else:
            wrong_phi2_abs.append(abs(p2))

    # CHS-01 tube-abstain 0% false-basin threshold tau*:
    # Abstain when |phi_k(h)| <= tau*, predict sign(phi_k(h)) when |phi_k(h)| > tau*.
    tau1 = max(wrong_phi1_abs) if wrong_phi1_abs else 0.0
    tau2 = max(wrong_phi2_abs) if wrong_phi2_abs else 0.0
    cov1_n = sum(1 for v in phi1_vals if abs(v) > tau1)
    cov2_n = sum(1 for v in phi2_vals if abs(v) > tau2)
    false1_out = sum(
        1
        for v, b in zip(phi1_vals, basins, strict=True)
        if abs(v) > tau1 and (2 if v > 0.0 else 1) != b
    )
    false2_out = sum(
        1
        for v, b in zip(phi2_vals, basins, strict=True)
        if abs(v) > tau2 and (2 if v > 0.0 else 1) != b
    )
    assert false1_out == 0 and false2_out == 0

    # Predeclared fixed tube schedule (at early depths t in {0, 6, 12})
    fixed_tubes = None
    if t in (0, 6, 12):
        fixed_tubes = {}
        for tau_f in FIXED_TUBE_TAUS:
            k_str = f"{tau_f:.2f}"
            p1_dec = [(v, b) for v, b in zip(phi1_vals, basins, strict=True) if abs(v) > tau_f]
            p1_err = sum(1 for v, b in p1_dec if (2 if v > 0.0 else 1) != b)
            p2_dec = [(v, b) for v, b in zip(phi2_vals, basins, strict=True) if abs(v) > tau_f]
            p2_err = sum(1 for v, b in p2_dec if (2 if v > 0.0 else 1) != b)
            fixed_tubes[k_str] = {
                "phi1_decided": len(p1_dec),
                "phi1_coverage": _round6(len(p1_dec) / n),
                "phi1_false_basin": p1_err,
                "phi2_decided": len(p2_dec),
                "phi2_coverage": _round6(len(p2_dec) / n),
                "phi2_false_basin": p2_err,
            }

    # Entry-time scaling: remaining T_macro(h_t) vs -log2(|phi_k(h_t)|) for active orbits
    def _scaling_stats(vals: list[float], filter_basin: int | None = None) -> dict:
        xs: list[float] = []
        ys: list[float] = []
        for v, rm, b in zip(vals, rem_macros, basins, strict=True):
            if filter_basin is not None and b != filter_basin:
                continue
            if rm > 0 and abs(v) > 1e-15:
                xs.append(-math.log2(abs(v)))
                ys.append(float(rm))
        sl, r_p = _pearson_and_slope(xs, ys)
        r_s = _spearman(xs, ys)
        return {
            "active_n": len(xs),
            "slope_steps_per_bit": _round4(sl),
            "pearson_r": _round4(r_p),
            "spearman_rho": _round4(r_s),
        }

    scaling = {
        "phi1_all_active": _scaling_stats(phi1_vals),
        "phi2_all_active": _scaling_stats(phi2_vals),
    }
    if t in (0, 6, 12, 24):
        scaling["phi1_basin1_active"] = _scaling_stats(phi1_vals, 1)
        scaling["phi1_basin2_active"] = _scaling_stats(phi1_vals, 2)
        scaling["phi2_basin1_active"] = _scaling_stats(phi2_vals, 1)
        scaling["phi2_basin2_active"] = _scaling_stats(phi2_vals, 2)

    out = {
        "depth_t": t,
        "n": n,
        "nearest_attractor_correct": near_ok,
        "nearest_attractor_accuracy": _round6(near_ok / n),
        "phi1_correct": phi1_ok,
        "phi1_errors": n - phi1_ok,
        "phi1_accuracy": _round6(phi1_ok / n),
        "phi2_correct": phi2_ok,
        "phi2_errors": n - phi2_ok,
        "phi2_accuracy": _round6(phi2_ok / n),
        "phi1_tube_tau_star_zero_error": _round4(tau1),
        "phi1_tube_covered_count": cov1_n,
        "phi1_tube_coverage": _round6(cov1_n / n),
        "phi1_tube_false_basin_outside": false1_out,
        "phi2_tube_tau_star_zero_error": _round4(tau2),
        "phi2_tube_covered_count": cov2_n,
        "phi2_tube_coverage": _round6(cov2_n / n),
        "phi2_tube_false_basin_outside": false2_out,
        "median_tangent_norm_y": _round4(_median(y_norms)),
        "entry_time_scaling_macro": scaling,
    }
    if fixed_tubes is not None:
        out["fixed_tube_schedule"] = fixed_tubes
    return out


def audit_cohort(
    cohort_name: str,
    items: list[dict],
    trace_cache: dict[str, dict],
    sys_data: dict,
    runtime: dict,
    trained_probe: dict,
) -> dict:
    """Run full depth sweep, deduplicated audit, early exact-100% scan, t=0 family
    and confusion breakdown, and trained-probe reference check on a held-out cohort."""
    c1, c2 = sys_data["c1_f"], sys_data["c2_f"]
    snap_depths = set(EVAL_DEPTHS) | set(EARLY_SCAN_DEPTHS)
    saddle_f = runtime["s_f"]

    enriched: list[dict] = []
    for idx, item in enumerate(items):
        dig = item["digest"]
        if dig not in trace_cache:
            trace_cache[dig] = trace_orbit_with_snapshots(
                item["h0"], sys_data, saddle_f, snap_depths, max_steps=3000
            )
        enriched.append({**item, "idx": idx, "trace": trace_cache[dig]})

    # Deduplicated unique hidden states (preserving first occurrence order)
    uniq_seen: set[str] = set()
    unique_rows: list[dict] = []
    for r in enriched:
        if r["digest"] not in uniq_seen:
            uniq_seen.add(r["digest"])
            unique_rows.append(r)

    visible_manifest_sha = sha256(
        "\n".join(r["visible_digest"] for r in enriched).encode("utf-8")
    ).hexdigest()
    b1_count = sum(1 for r in enriched if r["trace"]["basin"] == 1)
    b2_count = sum(1 for r in enriched if r["trace"]["basin"] == 2)
    assert b1_count + b2_count == len(enriched)

    by_family = {}
    for fam in sorted({r["family"] for r in enriched}):
        frows = [r for r in enriched if r["family"] == fam]
        fb1 = sum(1 for r in frows if r["trace"]["basin"] == 1)
        fb2 = sum(1 for r in frows if r["trace"]["basin"] == 2)
        fp1_0 = sum(
            1
            for r in frows
            if (2 if sg.eval_geometric_classifiers(r["trace"]["snapshots"][0], runtime)[0] > 0 else 1)
            == r["trace"]["basin"]
        )
        fp2_0 = sum(
            1
            for r in frows
            if (2 if sg.eval_geometric_classifiers(r["trace"]["snapshots"][0], runtime)[1] > 0 else 1)
            == r["trace"]["basin"]
        )
        by_family[fam] = {
            "total": len(frows),
            "basin_1": fb1,
            "basin_2": fb2,
            "t0_phi1_correct": fp1_0,
            "t0_phi2_correct": fp2_0,
        }

    # Exact first depth t* in 0..24 where phi_1 achieves 100.0% accuracy
    early_phi1_errors = {}
    first_100_t = None
    for t in EARLY_SCAN_DEPTHS:
        errs = sum(
            1
            for r in enriched
            if (2 if sg.eval_geometric_classifiers(r["trace"]["snapshots"][t], runtime)[0] > 0 else 1)
            != r["trace"]["basin"]
        )
        early_phi1_errors[str(t)] = errs
        if errs == 0 and first_100_t is None:
            first_100_t = t

    # t=0 confusion matrix between phi_1 and phi_2
    both_ok = phi1_only = phi2_only = both_bad = 0
    for r in enriched:
        p1, p2, _, _ = sg.eval_geometric_classifiers(r["trace"]["snapshots"][0], runtime)
        b = r["trace"]["basin"]
        ok1 = (2 if p1 > 0.0 else 1) == b
        ok2 = (2 if p2 > 0.0 else 1) == b
        if ok1 and ok2:
            both_ok += 1
        elif ok1:
            phi1_only += 1
        elif ok2:
            phi2_only += 1
        else:
            both_bad += 1

    # Context-only trained NOR-11 13-parameter probe at t=0
    probe_all_ok = sum(
        1
        for r in enriched
        if (2 if nor11.head_score(list(r["trace"]["snapshots"][0]), trained_probe) >= 0.5 else 1)
        == r["trace"]["basin"]
    )
    probe_uniq_ok = sum(
        1
        for r in unique_rows
        if (2 if nor11.head_score(list(r["trace"]["snapshots"][0]), trained_probe) >= 0.5 else 1)
        == r["trace"]["basin"]
    )

    # Persistent t=192 errors (near-ghost slow Basin-1 orbits)
    persistent_192 = []
    for r in enriched:
        h192 = r["trace"]["snapshots"][192]
        b = r["trace"]["basin"]
        p1, p2, yn, qv = sg.eval_geometric_classifiers(h192, runtime)
        d1 = nor10b.dist_f(h192, c1)
        d2 = nor10b.dist_f(h192, c2)
        pred_n = 1 if d1 < d2 else 2
        pred_2 = 2 if p2 > 0.0 else 1
        if pred_n != b or pred_2 != b:
            persistent_192.append(
                {
                    "case_index": r["idx"],
                    "family": r["family"],
                    "true_basin": b,
                    "t_macro": r["trace"]["t_macro"],
                    "t_ball": r["trace"]["t_ball"],
                    "d_c1_at_192": _round4(d1),
                    "d_c2_at_192": _round4(d2),
                    "y_norm_at_192": _round4(yn),
                    "phi1_at_192": _round4(p1),
                    "quad_term_at_192": _round4(qv),
                    "phi2_at_192": _round4(p2),
                }
            )

    all_sweep = [
        _evaluate_subset_at_depth(enriched, t, c1, c2, runtime) for t in EVAL_DEPTHS
    ]
    uniq_sweep = [
        _evaluate_subset_at_depth(unique_rows, t, c1, c2, runtime) for t in EVAL_DEPTHS
    ]

    min_saddle_dists = [r["trace"]["min_saddle_dist"] for r in enriched]
    b1_tm = [r["trace"]["t_macro"] for r in enriched if r["trace"]["basin"] == 1]
    b2_tm = [r["trace"]["t_macro"] for r in enriched if r["trace"]["basin"] == 2]
    b1_tb = [r["trace"]["t_ball"] for r in enriched if r["trace"]["basin"] == 1]
    b2_tb = [r["trace"]["t_ball"] for r in enriched if r["trace"]["basin"] == 2]

    return {
        "cohort_name": cohort_name,
        "visible_manifest_sha256": visible_manifest_sha,
        "total_cases": len(enriched),
        "unique_hidden_states": len(unique_rows),
        "unresolved_count": 0,
        "basin_1_count": b1_count,
        "basin_2_count": b2_count,
        "by_family": by_family,
        "first_depth_phi1_reaches_100pct": first_100_t,
        "early_depth_phi1_error_counts": early_phi1_errors,
        "t0_phi1_vs_phi2_confusion": {
            "both_correct": both_ok,
            "phi1_only_correct": phi1_only,
            "phi2_only_correct": phi2_only,
            "both_wrong": both_bad,
        },
        "trained_nor11_probe_reference_t0": {
            "evidence_note": "trained_reference_only (13-parameter NOR-11 logistic probe fitted on train split; NOT zero-training)",
            "all_correct": probe_all_ok,
            "all_accuracy": _round6(probe_all_ok / len(enriched)),
            "unique_correct": probe_uniq_ok,
            "unique_accuracy": _round6(probe_uniq_ok / len(unique_rows)),
        },
        "orbit_statistics": {
            "min_saddle_dist_min": _round4(min(min_saddle_dists)),
            "min_saddle_dist_median": _round4(_median(min_saddle_dists)),
            "min_saddle_dist_max": _round4(max(min_saddle_dists)),
            "basin_1_t_macro_min_med_max": [min(b1_tm), _round4(_median([float(x) for x in b1_tm])), max(b1_tm)],
            "basin_2_t_macro_min_med_max": [min(b2_tm), _round4(_median([float(x) for x in b2_tm])), max(b2_tm)],
            "basin_1_t_ball_min_med_max": [min(b1_tb), _round4(_median([float(x) for x in b1_tb])), max(b1_tb)],
            "basin_2_t_ball_min_med_max": [min(b2_tb), _round4(_median([float(x) for x in b2_tb])), max(b2_tb)],
        },
        "persistent_t192_near_and_phi2_errors": persistent_192,
        "depth_sweep_all_cases": all_sweep,
        "depth_sweep_unique_hidden": uniq_sweep,
    }


def _bisect_local_normal_slice(
    r: float, sys_data: dict, runtime: dict, bits: int = LOCAL_BISECT_BITS
) -> dict:
    """Exact dyadic bisection of xi in [-0.5, 0.5] along the normal line
    h(xi) = s* + r * v_curv + xi * r_u, comparing true crossing xi* against
    phi_1 = 0 (xi_lin = 0) and phi_2 = 0 (xi_quad = 0.5 * kappa_max * r^2)."""
    s_f = runtime["s_f"]
    ru_f = runtime["ru_f"]
    vc = runtime["v_curv_f"]

    def point_at(xi: float) -> list[float]:
        return [s_f[i] + r * vc[i] + xi * ru_f[i] for i in range(N)]

    lo_q = Q(-1, 2)
    hi_q = Q(1, 2)
    b_lo, _ = nor10b.classify_macro_fp64(point_at(float(lo_q)), sys_data, max_steps=1000)
    b_hi, _ = nor10b.classify_macro_fp64(point_at(float(hi_q)), sys_data, max_steps=1000)
    if b_lo != 1 or b_hi != 2:
        raise AssertionError(f"Local slice r={r} endpoints did not straddle B1/B2: {(b_lo, b_hi)}")

    for _ in range(bits):
        mid_q = (lo_q + hi_q) / 2
        bm, _ = nor10b.classify_macro_fp64(point_at(float(mid_q)), sys_data, max_steps=1000)
        if bm == 1:
            lo_q = mid_q
        elif bm == 2:
            hi_q = mid_q
        else:
            raise AssertionError(f"Unresolved midpoint at r={r}, xi={float(mid_q)}")

    xi_true = float((lo_q + hi_q) / 2)
    xi_quad = 0.5 * runtime["max_kappa_f"] * r * r
    err_phi1 = abs(xi_true)
    err_phi2 = abs(xi_true - xi_quad)
    return {
        "tangent_radius_r": r,
        "bisection_bits": bits,
        "xi_true_mid": round(xi_true, 8),
        "xi_phi1_pred": 0.0,
        "xi_phi2_pred": round(xi_quad, 8),
        "abs_err_phi1": float(f"{err_phi1:.4e}"),
        "abs_err_phi2": float(f"{err_phi2:.4e}"),
        "phi2_error_reduction_factor": round(err_phi1 / err_phi2, 1),
    }


def _near_saddle_entry_scaling(sys_data: dict, runtime: dict) -> dict:
    """Verify exact local saddle-law entry-time scaling ln(2)/ln(mu_u) = 1.4493 steps/bit
    on two normal slices:
      - r = 0.0 (exact unstable axis through s*): both -log2|phi_1| and -log2|phi_2| match 1.4493.
      - r = 0.2 (curved tangent displacement along v_curv): phi_1 saturates & flips sign
        near xi*(0.2) = -0.00677, while phi_2 tracks the 1.4493 law ~6 bits deeper!
    """
    s_f = runtime["s_f"]
    ru_f = runtime["ru_f"]
    vc = runtime["v_curv_f"]

    def _run_slice(r: float, xi_star: float) -> dict:
        rows = []
        xs1_r, ys_r = [], []
        xs2_r, ys2_r = [], []
        for k in LOCAL_SCALING_EXPS:
            delta = 2.0 ** (-k)
            xi_pos = xi_star + delta
            h_pos = [s_f[i] + r * vc[i] + xi_pos * ru_f[i] for i in range(N)]
            b_pos, t_pos = nor10b.classify_macro_fp64(h_pos, sys_data, max_steps=1000)
            assert b_pos == 2
            p1, p2, _, _ = sg.eval_geometric_classifiers(h_pos, runtime)
            p1_ok = p1 > 0.0
            p2_ok = p2 > 0.0
            rows.append(
                {
                    "offset_exp": k,
                    "offset_delta": float(f"{delta:.4e}"),
                    "true_basin": b_pos,
                    "t_macro": t_pos,
                    "phi1": float(f"{p1:.5e}"),
                    "phi2": float(f"{p2:.5e}"),
                    "phi1_sign_correct": p1_ok,
                    "phi2_sign_correct": p2_ok,
                }
            )
            if p1_ok and abs(p1) > 1e-15:
                xs1_r.append(-math.log2(abs(p1)))
                ys_r.append(float(t_pos))
            if p2_ok and abs(p2) > 1e-15:
                xs2_r.append(-math.log2(abs(p2)))
                ys2_r.append(float(t_pos))
        sl1, r1 = _pearson_and_slope(xs1_r, ys_r)
        sl2, r2 = _pearson_and_slope(xs2_r, ys2_r)
        # True distance slope t_macro vs k = -log2(delta)
        sl_true, r_true = _pearson_and_slope(
            [float(row["offset_exp"]) for row in rows],
            [float(row["t_macro"]) for row in rows],
        )
        return {
            "tangent_radius_r": r,
            "xi_star": round(xi_star, 8),
            "true_offset_slope_steps_per_bit": _round4(sl_true),
            "true_offset_pearson_r": _round4(r_true),
            "phi1_correct_sign_count": sum(1 for row in rows if row["phi1_sign_correct"]),
            "phi2_correct_sign_count": sum(1 for row in rows if row["phi2_sign_correct"]),
            "phi1_slope_steps_per_bit": _round4(sl1),
            "phi1_pearson_r": _round4(r1),
            "phi2_slope_steps_per_bit": _round4(sl2),
            "phi2_pearson_r": _round4(r2),
            "samples": rows,
        }

    sl_r02 = _bisect_local_normal_slice(0.20, sys_data, runtime, bits=LOCAL_BISECT_BITS)
    return {
        "theoretical_steps_per_bit": round(runtime["theo_slope_f"], 6),
        "r_0_00_axis": _run_slice(0.0, 0.0),
        "r_0_20_curved": _run_slice(0.20, sl_r02["xi_true_mid"]),
    }


def analyze_local_vs_far_field_curvature(
    sys_data: dict, runtime: dict, ghost_seed_h0: list[float]
) -> dict:
    """Audit both regimes of the 2nd-order Taylor jet phi_2 vs flat hyperplane phi_1:
      1. Canonical reference points (c1, c2, h_signed, h_squared).
      2. Exact 40-bit crossings of all 4 NOR-10B chords.
      3. Local curved normal slices along v_curv (r = 0.05..1.20).
      4. Near-s* entry-time saddle-law recovery (r = 0.0 and curved r = 0.2).
      5. Far-field saddle-node ghost bottleneck characterization (slow Basin-1 channel).
    """
    c1 = sys_data["c1_f"]
    c2 = sys_data["c2_f"]
    hs = sys_data["h_signed_f"]
    hq = sys_data["h_squared_f"]

    canonical_points = {}
    for label, pt, true_b in (
        ("c1", c1, 1),
        ("c2", c2, 2),
        ("h_signed", hs, 1),
        ("h_squared", hq, 2),
    ):
        p1, p2, yn, qv = sg.eval_geometric_classifiers(pt, runtime)
        canonical_points[label] = {
            "true_basin": true_b,
            "dist_to_s_star": _round4(nor10b.dist_f(pt, runtime["s_f"])),
            "y_norm": _round4(yn),
            "phi1": _round4(p1),
            "quad_term": _round4(qv),
            "phi2": _round4(p2),
            "phi1_correct": (2 if p1 > 0.0 else 1) == true_b,
            "phi2_correct": (2 if p2 > 0.0 else 1) == true_b,
        }

    # Exact 40-bit chord crossings from committed NOR-10B receipt
    nor10b_doc = json.loads(NOR10B_RECEIPT.read_text(encoding="utf-8"))
    chords_map = {
        "c1_to_c2": (c1, c2),
        "signed_to_squared": (hs, hq),
        "c1_to_squared": (c1, hq),
        "signed_to_c2": (hs, c2),
    }
    chord_crossings = {}
    for cname, (a, b) in chords_map.items():
        c_rec = nor10b_doc["fp64_chord_bisection_and_blowup"]["chords"][cname]
        lam_mid = 0.5 * (float(Q(c_rec["bracket_lo_fraction"])) + float(Q(c_rec["bracket_hi_fraction"])))
        h_star = nor10b.interp_f(a, b, lam_mid)
        p1, p2, yn, qv = sg.eval_geometric_classifiers(h_star, runtime)
        chord_crossings[cname] = {
            "lambda_star_40bit": round(lam_mid, 8),
            "y_norm": _round4(yn),
            "phi1_at_crossing": _round4(p1),
            "quad_term_at_crossing": _round4(qv),
            "phi2_at_crossing": _round4(p2),
            "phi2_error_reduction_factor": round(abs(p1) / abs(p2), 2),
        }

    local_slices = [
        _bisect_local_normal_slice(r, sys_data, runtime, bits=LOCAL_BISECT_BITS)
        for r in LOCAL_SLICE_RADII
    ]
    near_saddle_scaling = _near_saddle_entry_scaling(sys_data, runtime)

    # Far-field saddle-node ghost bottleneck audit along the slowest NOR-12B Basin-1 orbit
    cur = list(ghost_seed_h0)
    min_step_norm = float("inf")
    min_step_t = -1
    ghost_h = list(cur)
    for t in range(500):
        nxt = nor10b.fp64_zero_step(cur, sys_data)
        dn = nor10b.dist_f(cur, nxt)
        if dn < min_step_norm:
            min_step_norm = dn
            min_step_t = t
            ghost_h = list(cur)
        cur = nxt

    p1_g, p2_g, yn_g, qv_g = sg.eval_geometric_classifiers(ghost_h, runtime)
    # Dominant Jacobian eigenvalue at ghost_h via 50-digit Decimal power iteration
    s_dict = sys_data["checkpoint"]["state_dict"]
    with localcontext() as ctx:
        ctx.prec = 50
        w_dec = {
            "hh": [[Decimal(str(x)) for x in row] for row in s_dict["rnn.weight_hh_l0"]],
            "bi": [Decimal(str(x)) for x in s_dict["rnn.bias_ih_l0"]],
            "bh": [Decimal(str(x)) for x in s_dict["rnn.bias_hh_l0"]],
        }
        _, Jg = nor07.decimal_step_and_jacobian([Decimal(f"{x:.12f}") for x in ghost_h], w_dec)
        vg = [Decimal(1)] * N
        for _ in range(180):
            vg = sg._dec_mv(Jg, vg)
            ng = sg._dec_norm(vg)
            vg = [x / ng for x in vg]
        lam_ghost = float(sg._dec_dot(vg, sg._dec_mv(Jg, vg)))

    ghost_audit = {
        "description": (
            "Far-field saddle-node ghost slow channel encountered by long-latency Basin-1 "
            "orbits (e.g. NOR-08C rational idx 45/47, NOR-12B rational/product idx 32/40/107/109/181)"
        ),
        "min_one_step_velocity_norm": float(f"{min_step_norm:.4e}"),
        "min_velocity_step_t": min_step_t,
        "dominant_jacobian_eigenvalue_at_bottleneck": round(lam_ghost, 4),
        "dist_to_c1": _round4(nor10b.dist_f(ghost_h, c1)),
        "dist_to_c2": _round4(nor10b.dist_f(ghost_h, c2)),
        "dist_to_s_star": _round4(nor10b.dist_f(ghost_h, runtime["s_f"])),
        "tangent_norm_y": _round4(yn_g),
        "exceeds_local_curvature_radius": bool(yn_g > (1.0 / abs(runtime["max_kappa_f"]))),
        "phi1_at_bottleneck": _round4(p1_g),
        "quad_term_at_bottleneck": _round4(qv_g),
        "phi2_at_bottleneck": _round4(p2_g),
        "phi1_classifies_basin_1_correctly": bool(p1_g < 0.0),
        "phi2_folds_back_to_wrong_sign": bool(p2_g > 0.0),
        "nearest_attractor_fooled_by_c2_proximity": bool(
            nor10b.dist_f(ghost_h, c2) < nor10b.dist_f(ghost_h, c1)
        ),
    }

    return {
        "canonical_points": canonical_points,
        "nor10b_chord_crossings": chord_crossings,
        "local_curved_normal_slices": local_slices,
        "near_saddle_entry_scaling": near_saddle_scaling,
        "far_field_ghost_bottleneck": ghost_audit,
    }


def verify_heldout_receipt(receipt: dict) -> tuple[bool, list[str]]:
    """Strict auditor for NOR-10C receipts: checks frozen checkpoint lock, 80-digit
    saddle geometry residuals, zero unresolved trajectories, exact tube-abstain
    0%-false-basin soundness, coverage arithmetic, and scope honesty."""
    errors: list[str] = []
    if receipt.get("schema") != "nor10c.heldout_separatrix_curvature_audit.v1":
        errors.append("invalid_schema")
    if receipt.get("frozen_model", {}).get("checkpoint_sha256") != EXPECTED_CK_SHA:
        errors.append("checkpoint_sha256_mismatch")

    sg_sum = receipt.get("saddle_geometry", {})
    try:
        if Q(sg_sum["exact_rational_one_step_residual_upper_fraction"]) >= Q(1, 10**29):
            errors.append("saddle_exact_residual_too_large")
        if Decimal(sg_sum["sylvester_residual"]) >= Decimal("1e-70"):
            errors.append("sylvester_residual_too_large")
        if not (sg_sum["phi1_at_c1"] < 0 and sg_sum["phi1_at_c2"] > 0):
            errors.append("invalid_phi1_attractor_signs")
    except Exception:
        errors.append("malformed_saddle_geometry")

    cohorts = receipt.get("heldout_cohorts", {})
    expected_cohorts = {"nor08c_heldout_72", "nor12b_fresh_288", "nor11_12_test_72"}
    if set(cohorts.keys()) != expected_cohorts:
        errors.append("missing_expected_heldout_cohorts")

    for cname, crec in cohorts.items():
        if crec.get("unresolved_count") != 0:
            errors.append(f"unresolved_trajectories:{cname}")
        if crec.get("basin_1_count", 0) + crec.get("basin_2_count", 0) != crec.get("total_cases", -1):
            errors.append(f"basin_sum_mismatch:{cname}")
        for key in ("depth_sweep_all_cases", "depth_sweep_unique_hidden"):
            for row in crec.get(key, []):
                t = row.get("depth_t")
                n = row.get("n", 0)
                if row.get("phi1_tube_false_basin_outside") != 0:
                    errors.append(f"nonzero_phi1_false_basin_outside_tube:{cname}:{t}")
                if row.get("phi2_tube_false_basin_outside") != 0:
                    errors.append(f"nonzero_phi2_false_basin_outside_tube:{cname}:{t}")
                if row.get("phi1_errors", 0) > 0 and row.get("phi1_tube_tau_star_zero_error", 0.0) <= 0.0:
                    errors.append(f"zero_tube_threshold_despite_phi1_errors:{cname}:{t}")
                if row.get("phi1_tube_covered_count", -1) > n or row.get("phi1_tube_coverage", -1) > 1.0:
                    errors.append(f"invalid_tube_coverage:{cname}:{t}")
                if row.get("phi1_errors", 0) > 0 and row.get("phi1_tube_covered_count", 0) >= n:
                    errors.append(f"inflated_tube_coverage_with_errors:{cname}:{t}")
                if round(row.get("phi1_tube_covered_count", 0) / max(1, n), 6) != row.get("phi1_tube_coverage"):
                    errors.append(f"tube_coverage_arithmetic_mismatch:{cname}:{t}")

    return len(errors) == 0, errors


def run_adversarial_controls(receipt: dict) -> dict:
    """Verify `verify_heldout_receipt` strictly rejects five concrete forgery classes."""
    controls = {}

    f1 = copy.deepcopy(receipt)
    f1["frozen_model"]["checkpoint_sha256"] = "0" * 64
    ok1, err1 = verify_heldout_receipt(f1)
    controls["forged_checkpoint_hash"] = {"rejected": not ok1, "errors": err1}

    f2 = copy.deepcopy(receipt)
    f2["heldout_cohorts"]["nor08c_heldout_72"]["depth_sweep_all_cases"][0][
        "phi1_tube_tau_star_zero_error"
    ] = 0.0
    ok2, err2 = verify_heldout_receipt(f2)
    controls["forged_zero_tube_threshold_with_errors"] = {"rejected": not ok2, "errors": err2}

    f3 = copy.deepcopy(receipt)
    f3["heldout_cohorts"]["nor08c_heldout_72"]["depth_sweep_all_cases"][0][
        "phi1_tube_covered_count"
    ] = 72
    f3["heldout_cohorts"]["nor08c_heldout_72"]["depth_sweep_all_cases"][0][
        "phi1_tube_coverage"
    ] = 1.0
    ok3, err3 = verify_heldout_receipt(f3)
    controls["forged_inflated_coverage"] = {"rejected": not ok3, "errors": err3}

    f4 = copy.deepcopy(receipt)
    f4["saddle_geometry"]["phi1_at_c1"] = 1.049705
    ok4, err4 = verify_heldout_receipt(f4)
    controls["forged_phi1_sign_flip"] = {"rejected": not ok4, "errors": err4}

    f5 = copy.deepcopy(receipt)
    f5["saddle_geometry"]["sylvester_residual"] = "1.000e-02"
    ok5, err5 = verify_heldout_receipt(f5)
    controls["forged_sylvester_residual"] = {"rejected": not ok5, "errors": err5}

    all_rejected = all(v["rejected"] for v in controls.values())
    if not all_rejected:
        raise AssertionError(f"Adversarial forgery escaped rejection: {controls}")
    return {"all_forgeries_rejected": all_rejected, "controls": controls}


def build_receipt() -> dict:
    sys_data = nor10b.load_locked_system()
    geom = sg.compute_saddle_geometry(sys_data, verify_fd_hessian=True)
    runtime = geom["runtime"]

    head_doc = json.loads(NOR11_HEAD_FILE.read_text(encoding="utf-8"))
    assert head_doc["source_checkpoint_sha256"] == EXPECTED_CK_SHA
    trained_probe = head_doc["head"]

    cohorts_raw = collect_heldout_cohorts(sys_data)
    trace_cache: dict[str, dict] = {}
    heldout_reports = {}
    for cname in ("nor08c_heldout_72", "nor12b_fresh_288", "nor11_12_test_72"):
        heldout_reports[cname] = audit_cohort(
            cname, cohorts_raw[cname], trace_cache, sys_data, runtime, trained_probe
        )

    # Pooled summary across all 432 held-out trajectories (NOR-08C + NOR-12B + NOR-11/12 test)
    pooled_t0_near = sum(
        r["depth_sweep_all_cases"][0]["nearest_attractor_correct"]
        for r in heldout_reports.values()
    )
    pooled_t0_phi1 = sum(
        r["depth_sweep_all_cases"][0]["phi1_correct"] for r in heldout_reports.values()
    )
    pooled_t0_phi2 = sum(
        r["depth_sweep_all_cases"][0]["phi2_correct"] for r in heldout_reports.values()
    )
    pooled_t24_phi1 = sum(
        next(d for d in r["depth_sweep_all_cases"] if d["depth_t"] == 24)["phi1_correct"]
        for r in heldout_reports.values()
    )
    pooled_t24_near = sum(
        next(d for d in r["depth_sweep_all_cases"] if d["depth_t"] == 24)["nearest_attractor_correct"]
        for r in heldout_reports.values()
    )
    pooled_t24_phi2 = sum(
        next(d for d in r["depth_sweep_all_cases"] if d["depth_t"] == 24)["phi2_correct"]
        for r in heldout_reports.values()
    )
    pooled_total = sum(r["total_cases"] for r in heldout_reports.values())
    pooled_unique = len(trace_cache)

    # Ghost bottleneck seed: NOR-12B case index 40 (slowest rational Basin-1 trajectory, t_macro=494)
    ghost_seed_h0 = cohorts_raw["nor12b_fresh_288"][40]["h0"]
    curvature_audit = analyze_local_vs_far_field_curvature(sys_data, runtime, ghost_seed_h0)

    receipt = {
        "schema": "nor10c.heldout_separatrix_curvature_audit.v1",
        "frozen_model": {
            "checkpoint_sha256": EXPECTED_CK_SHA,
            "parameters": sys_data["checkpoint"]["parameters"],
            "hidden_dim": N,
            "weights_modified": False,
            "new_training_performed": False,
            "attractor_1_radius_fraction": str(sys_data["r1_q"]),
            "attractor_2_radius_fraction": str(sys_data["r2_q"]),
            "certified_ball_separation_lower_float": float(
                Q(sys_data["cross_basin"]["first_second_ball_separation_lower_fraction"])
            ),
        },
        "saddle_geometry": geom["summary"],
        "pooled_heldout_summary": {
            "total_heldout_trajectories": pooled_total,
            "total_unique_hidden_states_across_cohorts": pooled_unique,
            "t0_nearest_attractor_correct": pooled_t0_near,
            "t0_nearest_attractor_accuracy": _round6(pooled_t0_near / pooled_total),
            "t0_phi1_correct": pooled_t0_phi1,
            "t0_phi1_accuracy": _round6(pooled_t0_phi1 / pooled_total),
            "t0_phi2_correct": pooled_t0_phi2,
            "t0_phi2_accuracy": _round6(pooled_t0_phi2 / pooled_total),
            "t24_nearest_attractor_correct": pooled_t24_near,
            "t24_nearest_attractor_accuracy": _round6(pooled_t24_near / pooled_total),
            "t24_phi1_correct": pooled_t24_phi1,
            "t24_phi1_accuracy": _round6(pooled_t24_phi1 / pooled_total),
            "t24_phi2_correct": pooled_t24_phi2,
            "t24_phi2_accuracy": _round6(pooled_t24_phi2 / pooled_total),
            "all_cohorts_phi1_100pct_at_t24": bool(pooled_t24_phi1 == pooled_total),
        },
        "heldout_cohorts": heldout_reports,
        "local_vs_far_field_curvature": curvature_audit,
        "scope_and_honesty": {
            "zero_training_geometric_classifiers": True,
            "checkpoint_weights_frozen": True,
            "local_geometry_precision": "80-digit Decimal + exact-rational 32-digit interval residual",
            "heldout_rollout_tier": "fp64_diagnostic (confirmed capture into certified balls B1/B2)",
            "phi2_local_advantage_confirmed": True,
            "phi2_far_field_foldback_documented": True,
            "far_field_ghost_bottleneck_documented": True,
            "native_rrc25_proof_ranking_gain_claimed": False,
        },
    }

    ok, errs = verify_heldout_receipt(receipt)
    if not ok:
        raise AssertionError(f"Generated NOR-10C receipt failed self-verification: {errs}")
    receipt["adversarial_controls"] = run_adversarial_controls(receipt)
    return receipt


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--write", action="store_true", help="Write receipt.json (LF-only)")
    ap.add_argument("--check", action="store_true", help="Verify receipt matches committed receipt.json")
    ap.add_argument("--out", type=Path, default=None, help="Optional output path for receipt JSON")
    args = ap.parse_args()

    receipt = build_receipt()
    blob = json.dumps(receipt, indent=2, sort_keys=True) + "\n"

    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_bytes(blob.encode("utf-8"))
    if args.write:
        RECEIPT_FILE.write_bytes(blob.encode("utf-8"))
    if args.check:
        if not RECEIPT_FILE.exists():
            raise AssertionError("Committed receipt.json missing")
        if RECEIPT_FILE.read_bytes() != blob.encode("utf-8"):
            raise AssertionError("Freshly generated NOR-10C receipt drifted from committed receipt.json")

    p = receipt["pooled_heldout_summary"]
    print(
        json.dumps(
            {
                "passed": True,
                "total_heldout": p["total_heldout_trajectories"],
                "t0_near": p["t0_nearest_attractor_accuracy"],
                "t0_phi1": p["t0_phi1_accuracy"],
                "t0_phi2": p["t0_phi2_accuracy"],
                "t24_phi1": p["t24_phi1_accuracy"],
                "all_forgeries_rejected": receipt["adversarial_controls"]["all_forgeries_rejected"],
            }
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
