#!/usr/bin/env python3
"""Paired root-level statistics, 2x3 interaction decomposition, MAM-02 frontier, and SVG plots."""
from __future__ import annotations

import math
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np


def holm_bonferroni(p_values: dict[str, float]) -> dict[str, float]:
    items = sorted(p_values.items(), key=lambda kv: kv[1])
    m = len(items)
    adjusted: dict[str, float] = {}
    running_max = 0.0
    for idx, (k, p) in enumerate(items):
        adj = min(1.0, (m - idx) * p)
        running_max = max(running_max, adj)
        adjusted[k] = round(running_max, 6)
    return adjusted


def paired_root_bootstrap(
    scores_a: dict[str, float],
    scores_b: dict[str, float],
    *,
    n_boot: int = 5000,
    seed: int = 20261227,
) -> dict[str, Any]:
    """Paired cluster bootstrap for mean(B - A) clustered by root_id (preserving rewrite pairs!)."""
    roots = sorted(set(scores_a.keys()) & set(scores_b.keys()))
    if not roots:
        return {"n_roots": 0, "mean_a": None, "mean_b": None, "delta": None, "ci95": None, "p_signflip": 1.0}
    va = np.asarray([scores_a[r] for r in roots], dtype=np.float64)
    vb = np.asarray([scores_b[r] for r in roots], dtype=np.float64)
    diffs = vb - va
    obs = float(np.mean(diffs))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(roots), size=(n_boot, len(roots)))
    bmeans = np.mean(diffs[idx], axis=1)
    lo, hi = np.percentile(bmeans, [2.5, 97.5])
    # Paired two-sided sign-flip permutation p-value (Monte Carlo with +1 correction)
    signs = rng.choice([-1.0, 1.0], size=(n_boot, len(roots)))
    perm = np.mean(signs * diffs[None, :], axis=1)
    p_val = float((np.sum(np.abs(perm) >= abs(obs) - 1e-12) + 1) / (n_boot + 1))
    return {
        "n_roots": len(roots),
        "mean_a": round(float(np.mean(va)), 5),
        "mean_b": round(float(np.mean(vb)), 5),
        "delta_b_minus_a": round(obs, 5),
        "ci95": [round(float(lo), 5), round(float(hi), 5)],
        "p_signflip": round(p_val, 6),
    }


def mcnemar_exact(pairs: list[tuple[int, int]]) -> dict[str, Any]:
    """Exact binomial McNemar test on paired binary outcomes (orig, rewrite) or (modelA, modelB)."""
    n01 = sum(1 for a, b in pairs if a == 0 and b == 1)
    n10 = sum(1 for a, b in pairs if a == 1 and b == 0)
    n11 = sum(1 for a, b in pairs if a == 1 and b == 1)
    n00 = sum(1 for a, b in pairs if a == 0 and b == 0)
    n_disc = n01 + n10
    if n_disc == 0:
        p = 1.0
    else:
        k = min(n01, n10)
        cdf = sum(math.comb(n_disc, i) * (0.5 ** n_disc) for i in range(k + 1))
        p = min(1.0, 2.0 * cdf)
    return {
        "n_pairs": len(pairs),
        "both_correct": n11,
        "both_wrong": n00,
        "orig_only": n10,
        "rewrite_only": n01,
        "flip_rate": round(n_disc / max(1, len(pairs)), 5),
        "agreement_rate": round((n11 + n00) / max(1, len(pairs)), 5),
        "p_exact": round(p, 6),
    }


def aggregate_root_scores(records: list[dict[str, Any]], metric: str = "final_correct", *, split_filter: set[str] | None = None) -> dict[str, float]:
    buckets: dict[str, list[float]] = defaultdict(list)
    for r in records:
        if split_filter is not None and r.get("split_file") not in split_filter:
            continue
        buckets[r["root_id"]].append(float(r.get(metric, 0.0)))
    return {rid: sum(vs) / len(vs) for rid, vs in buckets.items()}


def decompose_recurrence_vs_selection(
    eval_by_arm_sel: dict[tuple[str, str], list[dict[str, Any]]],
    metric: str = "final_correct",
    split_filter: set[str] | None = None,
    *,
    n_boot: int = 5000,
    seed: int = 20261227,
) -> dict[str, Any]:
    """2x3 factorial decomposition separating unconfounded recurrence (Q2 vs Q1) from selection (A vs B vs C)."""
    sels = ("A_uniform", "B_greedy", "C_qubo_sa")
    out: dict[str, Any] = {"metric": metric, "confound_note": "Q2 vs Q1 is UNCONFOUNDED_MATCHED_30M_POST_TRAINING; Stock vs Q1/Q2 is CONFOUNDED."}
    p_map: dict[str, float] = {}
    contrasts: dict[str, Any] = {}

    # 1. Recurrence effect (Q2 - Q1) within each selector
    for s in sels:
        if ("30m_q1_ord", s) in eval_by_arm_sel and ("30m_q2_ord", s) in eval_by_arm_sel:
            a = aggregate_root_scores(eval_by_arm_sel[("30m_q1_ord", s)], metric, split_filter=split_filter)
            b = aggregate_root_scores(eval_by_arm_sel[("30m_q2_ord", s)], metric, split_filter=split_filter)
            res = paired_root_bootstrap(a, b, n_boot=n_boot, seed=seed)
            key = f"recurrence_Q2_minus_Q1__{s}"
            contrasts[key] = res
            p_map[key] = res["p_signflip"]

    # 2. Selection effect within each architecture (including Stock if present)
    for arm in ("stock_qwen08b", "30m_q1_ord", "30m_q2_ord"):
        for sa, sb in (("A_uniform", "C_qubo_sa"), ("B_greedy", "C_qubo_sa"), ("A_uniform", "B_greedy")):
            if (arm, sa) in eval_by_arm_sel and (arm, sb) in eval_by_arm_sel:
                a = aggregate_root_scores(eval_by_arm_sel[(arm, sa)], metric, split_filter=split_filter)
                b = aggregate_root_scores(eval_by_arm_sel[(arm, sb)], metric, split_filter=split_filter)
                res = paired_root_bootstrap(a, b, n_boot=n_boot, seed=seed + 7)
                key = f"selection_{sb}_minus_{sa}__{arm}"
                contrasts[key] = res
                p_map[key] = res["p_signflip"]

    # 3. Interaction: (Q2_C - Q2_A) - (Q1_C - Q1_A)
    needed = [("30m_q1_ord", "A_uniform"), ("30m_q1_ord", "C_qubo_sa"), ("30m_q2_ord", "A_uniform"), ("30m_q2_ord", "C_qubo_sa")]
    if all(k in eval_by_arm_sel for k in needed):
        q1a = aggregate_root_scores(eval_by_arm_sel[("30m_q1_ord", "A_uniform")], metric, split_filter=split_filter)
        q1c = aggregate_root_scores(eval_by_arm_sel[("30m_q1_ord", "C_qubo_sa")], metric, split_filter=split_filter)
        q2a = aggregate_root_scores(eval_by_arm_sel[("30m_q2_ord", "A_uniform")], metric, split_filter=split_filter)
        q2c = aggregate_root_scores(eval_by_arm_sel[("30m_q2_ord", "C_qubo_sa")], metric, split_filter=split_filter)
        roots = sorted(set(q1a) & set(q1c) & set(q2a) & set(q2c))
        d_q1 = {r: q1c[r] - q1a[r] for r in roots}
        d_q2 = {r: q2c[r] - q2a[r] for r in roots}
        res = paired_root_bootstrap(d_q1, d_q2, n_boot=n_boot, seed=seed + 13)
        contrasts["interaction_(Q2C-Q2A)_minus_(Q1C-Q1A)"] = res
        p_map["interaction_(Q2C-Q2A)_minus_(Q1C-Q1A)"] = res["p_signflip"]

    out["holm_adjusted_p"] = holm_bonferroni(p_map) if p_map else {}
    out["contrasts"] = contrasts
    return out


def mam02_frontier_check(
    candidates: list[dict[str, Any]],
    *,
    floors: dict[str, float] | None = None,
    budget_cost_max: float | None = None,
) -> dict[str, Any]:
    """Exact MAM-02 (EvalMath@dc5a0d28) Pareto dominance & hard-floor release checker.

    Each candidate dict must have:
      - name: str
      - utility: float (higher better, e.g., OOD exact + transition accuracy or OOD exact)
      - robustness: dict[str, float] (non-substitutable assurance coordinates, higher better)
      - cost: float (charged machine-seconds or hours, lower better)
      - hard_feasible: bool (data custody, verified oracle, matched budget, pre==post SHA)
    """
    floors = floors or {}
    # Evaluate floor gates without scalar compensation
    evaluated = []
    for c in candidates:
        rob = c.get("robustness", {})
        floor_checks = {}
        missing = []
        for fk, fval in floors.items():
            if fk not in rob or rob[fk] is None:
                floor_checks[fk] = "UNKNOWN"
                missing.append(fk)
            else:
                floor_checks[fk] = "PASS" if float(rob[fk]) >= float(fval) else "FAIL"
        budget_ok = True if budget_cost_max is None else (float(c["cost"]) <= float(budget_cost_max))
        hard_ok = bool(c.get("hard_feasible", False)) and budget_ok
        if missing:
            verdict = "UNKNOWN"
        elif hard_ok and all(v == "PASS" for v in floor_checks.values()):
            verdict = "ADMITTED"
        else:
            verdict = "HOLD"
        vec = [float(c["utility"]), -float(c["cost"])] + [float(rob[k]) for k in sorted(rob.keys()) if rob[k] is not None]
        evaluated.append({**c, "vec": vec, "floor_checks": floor_checks, "budget_ok": budget_ok, "verdict": verdict})

    # Pareto dominance among comparable candidates (same keys)
    dominated_by: dict[str, list[str]] = {e["name"]: [] for e in evaluated}
    for i, a in enumerate(evaluated):
        for j, b in enumerate(evaluated):
            if i == j or len(a["vec"]) != len(b["vec"]):
                continue
            if all(bv >= av - 1e-12 for av, bv in zip(a["vec"], b["vec"])) and any(bv > av + 1e-12 for av, bv in zip(a["vec"], b["vec"])):
                dominated_by[a["name"]].append(b["name"])

    pareto = [e["name"] for e in evaluated if not dominated_by[e["name"]]]
    admitted = [e for e in evaluated if e["verdict"] == "ADMITTED"]
    winner = max(admitted, key=lambda e: e["utility"])["name"] if admitted else "HOLD_NO_QUALIFIED_CANDIDATE"
    return {
        "schema": "EvalMath/MAM-02/v1",
        "floors": floors,
        "budget_cost_max": budget_cost_max,
        "pareto_frontier": pareto,
        "dominated_by": dominated_by,
        "selected_winner": winner,
        "candidates": [
            {k: v for k, v in e.items() if k != "vec"} for e in evaluated
        ],
    }


def render_degradation_svg(
    series: dict[str, list[tuple[str, float]]],
    title: str,
    ylabel: str,
    out_path: Path,
) -> None:
    """Zero-dependency SVG line chart for degradation curves across complexity bands/depths."""
    w, h = 760, 340
    pl, pr, pt, pb = 64, 170, 48, 66
    pw, ph = w - pl - pr, h - pt - pb
    all_x = []
    for pts in series.values():
        for xv, _ in pts:
            if xv not in all_x:
                all_x.append(xv)
    n_x = max(1, len(all_x))
    palette = ["#2563eb", "#dc2626", "#16a34a", "#9333ea", "#ea580c", "#0891b2", "#475569", "#ca8a04", "#db2777"]

    def _sx(idx: int) -> float:
        return pl + (pw * idx / max(1, n_x - 1)) if n_x > 1 else pl + pw / 2

    def _sy(val: float) -> float:
        return pt + ph * (1.0 - max(0.0, min(1.0, val)))

    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        f'<text x="{pl}" y="26" font-family="sans-serif" font-size="15" font-weight="bold" fill="#0f172a">{title}</text>',
    ]
    for g in (0.0, 0.25, 0.5, 0.75, 1.0):
        yy = _sy(g)
        lines.append(f'<line x1="{pl}" y1="{yy:.1f}" x2="{pl + pw}" y2="{yy:.1f}" stroke="#e2e8f0" stroke-width="1"/>')
        lines.append(f'<text x="{pl - 8}" y="{yy + 4:.1f}" text-anchor="end" font-family="sans-serif" font-size="11" fill="#475569">{g:.2f}</text>')
    for i, xl in enumerate(all_x):
        xx = _sx(i)
        lines.append(f'<text x="{xx:.1f}" y="{pt + ph + 20}" text-anchor="end" transform="rotate(-25 {xx:.1f} {pt + ph + 20})" font-family="sans-serif" font-size="10" fill="#334155">{xl}</text>')
    lines.append(f'<text x="16" y="{pt + ph / 2:.1f}" transform="rotate(-90 16 {pt + ph / 2:.1f})" text-anchor="middle" font-family="sans-serif" font-size="11" fill="#334155">{ylabel}</text>')
    lines.append(f'<rect x="{pl}" y="{pt}" width="{pw}" height="{ph}" fill="none" stroke="#94a3b8" stroke-width="1"/>')

    for si, (name, pts) in enumerate(series.items()):
        col = palette[si % len(palette)]
        pmap = dict(pts)
        coords = [(i, pmap[xl]) for i, xl in enumerate(all_x) if xl in pmap]
        if coords:
            path_d = " ".join(("M" if k == 0 else "L") + f" {_sx(i):.1f} {_sy(v):.1f}" for k, (i, v) in enumerate(coords))
            lines.append(f'<path d="{path_d}" fill="none" stroke="{col}" stroke-width="2"/>')
            for i, v in coords:
                lines.append(f'<circle cx="{_sx(i):.1f}" cy="{_sy(v):.1f}" r="3.5" fill="{col}"/>')
        ly = pt + 14 + si * 18
        lines.append(f'<rect x="{pl + pw + 14}" y="{ly - 8}" width="12" height="3" fill="{col}"/>')
        lines.append(f'<text x="{pl + pw + 32}" y="{ly}" font-family="sans-serif" font-size="10" fill="#0f172a">{name}</text>')

    lines.append("</svg>\n")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines), encoding="utf-8", newline="\n")
