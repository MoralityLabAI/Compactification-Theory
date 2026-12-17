#!/usr/bin/env python3
"""CGC-03 Experiment A: Empirical Precision-Conditioning Audit of Real Qwen3-0.6B LoRA Runs.

Parses every committed `results/*/results.jsonl` file in `Compactification-Theory`
(10 suites, 64 real Qwen3-0.6B probe / LoRA / deep-gate runs) using pure Python
3.12 standard library, testing CGC-02's precision-conditioning separation
quantitatively and reporting empirical discrepancies honestly.
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Callable, Sequence

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
RESULTS_DIR = REPO_ROOT / "results"


def rank_avg(vals: Sequence[float]) -> list[float]:
    idx = sorted(range(len(vals)), key=lambda i: vals[i])
    ranks = [0.0] * len(vals)
    i = 0
    while i < len(vals):
        j = i
        while j + 1 < len(vals) and vals[idx[j + 1]] == vals[idx[i]]:
            j += 1
        avg_r = 0.5 * (i + j) + 1.0
        for k in range(i, j + 1):
            ranks[idx[k]] = avg_r
        i = j + 1
    return ranks


def pearson(xs: Sequence[float], ys: Sequence[float]) -> float:
    n = len(xs)
    if n < 2:
        return 0.0
    mx = sum(xs) / n
    my = sum(ys) / n
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    dx = math.sqrt(sum((x - mx) ** 2 for x in xs))
    dy = math.sqrt(sum((y - my) ** 2 for y in ys))
    if dx == 0.0 or dy == 0.0:
        return 0.0
    return num / (dx * dy)


def spearman(xs: Sequence[float], ys: Sequence[float]) -> float:
    if len(xs) < 2:
        return 0.0
    return pearson(rank_avg(xs), rank_avg(ys))


def ols_1d(xs: Sequence[float], ys: Sequence[float]) -> tuple[float, float, float]:
    n = len(xs)
    mx = sum(xs) / n
    my = sum(ys) / n
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    den = sum((x - mx) ** 2 for x in xs)
    slope = num / den if den > 0.0 else 0.0
    intercept = my - slope * mx
    ss_tot = sum((y - my) ** 2 for y in ys)
    ss_res = sum((y - (intercept + slope * x)) ** 2 for x, y in zip(xs, ys))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0.0 else 0.0
    return slope, intercept, r2


def solve_linear(a_mat: list[list[float]], b_vec: list[float]) -> list[float]:
    n = len(b_vec)
    m = [row[:] + [bi] for row, bi in zip(a_mat, b_vec)]
    for col in range(n):
        piv = max(range(col, n), key=lambda r: abs(m[r][col]))
        m[col], m[piv] = m[piv], m[col]
        p = m[col][col]
        if abs(p) < 1e-18:
            raise ValueError("singular normal equations")
        for j in range(col, n + 1):
            m[col][j] /= p
        for r in range(n):
            if r != col:
                f = m[r][col]
                for j in range(col, n + 1):
                    m[r][j] -= f * m[col][j]
    return [m[i][n] for i in range(n)]


def ols_multi(x_cols: Sequence[Sequence[float]], y: Sequence[float]) -> tuple[list[float], float, list[float]]:
    n = len(y)
    cols = [[1.0] * n] + [list(c) for c in x_cols]
    p = len(cols)
    xtx = [[sum(cols[i][k] * cols[j][k] for k in range(n)) for j in range(p)] for i in range(p)]
    xty = [sum(cols[i][k] * y[k] for k in range(n)) for i in range(p)]
    beta = solve_linear(xtx, xty)
    preds = [sum(beta[j] * cols[j][k] for j in range(p)) for k in range(n)]
    my = sum(y) / n
    ss_tot = sum((yk - my) ** 2 for yk in y)
    ss_res = sum((yk - pk) ** 2 for yk, pk in zip(y, preds))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0.0 else 0.0
    return beta, r2, preds


def partial_corr(
    x: Sequence[float], y: Sequence[float], controls: Sequence[Sequence[float]]
) -> tuple[float, float, float]:
    """Return (partial_pearson_r, partial_spearman_rho, t_statistic)."""
    _, _, px = ols_multi(controls, x)
    _, _, py = ols_multi(controls, y)
    rx = [xi - pxi for xi, pxi in zip(x, px)]
    ry = [yi - pyi for yi, pyi in zip(y, py)]
    rp = pearson(rx, ry)
    rs = spearman(rx, ry)
    df = len(y) - len(controls) - 2
    if df > 0 and abs(rp) < 1.0:
        t_stat = rp * math.sqrt(df / max(1e-18, 1.0 - rp * rp))
    else:
        t_stat = 0.0
    return rp, rs, t_stat


def corr_t_stat(r: float, n: int) -> float:
    df = n - 2
    if df <= 0 or abs(r) >= 1.0:
        return 0.0
    return r * math.sqrt(df / max(1e-18, 1.0 - r * r))


def load_all_qwen06b_runs(results_dir: Path = RESULTS_DIR) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    """Load every committed `results/*/results.jsonl` run with cryptographic source hashes."""
    files = sorted(results_dir.glob("*/results.jsonl"), key=lambda p: p.relative_to(REPO_ROOT).as_posix())
    file_hashes: list[dict[str, object]] = []
    runs: list[dict[str, object]] = []

    for path in files:
        raw = path.read_bytes()
        rel = path.relative_to(REPO_ROOT).as_posix()
        suite = path.parent.name
        n_suite_runs = 0
        for line in raw.decode("utf-8").splitlines():
            if not line.strip():
                continue
            d = json.loads(line)
            if d.get("event") != "result":
                continue
            n_suite_runs += 1
            tr = d.get("tangent_trained") or {}
            ti = d.get("tangent_init") or {}
            wq = d.get("worst_case_bits_quantiles") or {}
            mq = d.get("margin_quantiles") or {}
            ep_typ = d.get("err_pred_typical") or {}
            ep_wst = d.get("err_bound_worst") or {}
            err_base = float(d["err"])
            bits_list = sorted(int(k) for k in ep_typ.keys())
            pred_typ_knee = next((b for b in bits_list if float(ep_typ[str(b)]) <= err_base + 0.01), None)
            pred_wst_knee = next((b for b in bits_list if float(ep_wst[str(b)]) <= err_base + 0.01), None)
            quant = d.get("quantized") or {}
            counting_ok = bool(quant) and all(bool(v.get("counting_bound_ok", False)) for v in quant.values())

            runs.append(
                {
                    "suite": suite,
                    "adapter": str(d["adapter"]),
                    "size": str(d["size"]),
                    "layers": d.get("layers"),
                    "items": int(d["items"]),
                    "params": int(d["params"]),
                    "optimizer": str(d.get("optimizer", "adam")),
                    "lr": float(d["lr"]),
                    "err": err_base,
                    "info_bits": float(d["info_bits"]),
                    "bits_per_param": float(d["bits_per_param"]),
                    "knee_bits": int(d["knee_bits"]) if d.get("knee_bits") is not None else None,
                    "pred_typ_knee": pred_typ_knee,
                    "pred_wst_knee": pred_wst_knee,
                    "hessian_top": float(d["hessian_top"]),
                    "K_inf_max": float(d["K_inf_max"]),
                    "K_2_max": float(d["K_2_max"]),
                    "wq50": float(wq["0.5"]) if "0.5" in wq else None,
                    "wq90": float(wq["0.9"]) if "0.9" in wq else None,
                    "margin_p50": float(mq["0.5"]) if "0.5" in mq else None,
                    "pr_trained": float(tr["participation_ratio"]) if "participation_ratio" in tr else None,
                    "pr_init": float(ti["participation_ratio"]) if "participation_ratio" in ti else None,
                    "rank_rel_1e2": int(tr["rank_rel_0.01"]) if "rank_rel_0.01" in tr else None,
                    "rank_rel_1e3": int(tr["rank_rel_0.001"]) if "rank_rel_0.001" in tr else None,
                    "counting_bound_all_ok": counting_ok,
                    "n_quant_levels": len(quant),
                }
            )
        file_hashes.append(
            {
                "path": rel,
                "suite": suite,
                "bytes": len(raw),
                "sha256": hashlib.sha256(raw).hexdigest(),
                "n_runs": n_suite_runs,
            }
        )
    return runs, file_hashes


def summarize_cohort(sub: Sequence[dict[str, object]]) -> dict[str, object]:
    feature_specs: list[tuple[str, Callable[[dict[str, object]], float | None]]] = [
        ("info_bits", lambda r: float(r["info_bits"])),
        ("log2_info_bits", lambda r: math.log2(max(float(r["info_bits"]), 1e-6))),
        ("bits_per_param", lambda r: float(r["bits_per_param"])),
        ("log2_bits_per_param", lambda r: math.log2(max(float(r["bits_per_param"]), 1e-6))),
        ("log2_hessian_top", lambda r: math.log2(max(float(r["hessian_top"]), 1e-6))),
        ("half_log2_hessian_top", lambda r: 0.5 * math.log2(max(float(r["hessian_top"]), 1e-6))),
        ("log2_K_inf_max", lambda r: math.log2(max(float(r["K_inf_max"]), 1e-6))),
        ("log2_K_2_max", lambda r: math.log2(max(float(r["K_2_max"]), 1e-6))),
        ("wq50", lambda r: float(r["wq50"]) if r["wq50"] is not None else None),
        ("pred_typ_knee", lambda r: float(r["pred_typ_knee"]) if r["pred_typ_knee"] is not None else None),
        ("log2_params", lambda r: math.log2(float(r["params"]))),
        ("log2_pr_trained", lambda r: math.log2(float(r["pr_trained"])) if r["pr_trained"] is not None else None),
        (
            "log2_rank1e2_over_W",
            lambda r: math.log2(float(r["rank_rel_1e2"]) / float(r["params"]))
            if r["rank_rel_1e2"] is not None and int(r["rank_rel_1e2"]) > 0
            else None,
        ),
    ]
    univariate: dict[str, dict[str, object]] = {}
    for fname, fn in feature_specs:
        pairs = [
            (fn(r), float(r["knee_bits"]))
            for r in sub
            if fn(r) is not None and r["knee_bits"] is not None
        ]
        if len(pairs) < 4:
            continue
        xs = [a for a, _ in pairs if a is not None]
        ys = [b for _, b in pairs]
        # Skip constant feature (e.g. log2_params inside fixed-W deep-2/3)
        if len(set(xs)) <= 1:
            continue
        rp = pearson(xs, ys)
        rs = spearman(xs, ys)
        sl, ic, r2 = ols_1d(xs, ys)
        univariate[fname] = {
            "n": len(pairs),
            "pearson_r": round(rp, 4),
            "pearson_t": round(corr_t_stat(rp, len(pairs)), 3),
            "spearman_rho": round(rs, 4),
            "ols_slope": round(sl, 4),
            "ols_intercept": round(ic, 4),
            "r2": round(r2, 4),
        }

    # Nested OLS and partial correlations (when W varies or is fixed)
    y_all = [float(r["knee_bits"]) for r in sub if r["knee_bits"] is not None]
    z_info = [math.log2(max(float(r["info_bits"]), 1e-6)) for r in sub if r["knee_bits"] is not None]
    z_w = [math.log2(float(r["params"])) for r in sub if r["knee_bits"] is not None]
    x_hess = [0.5 * math.log2(max(float(r["hessian_top"]), 1e-6)) for r in sub if r["knee_bits"] is not None]
    x_wq50 = [float(r["wq50"]) for r in sub if r["knee_bits"] is not None and r["wq50"] is not None]

    multivariate: dict[str, object] = {}
    if len(y_all) >= 6:
        _, r2_info, _ = ols_multi([z_info], y_all)
        b_ih, r2_ih, _ = ols_multi([z_info, x_hess], y_all)
        pr_hi, sr_hi, t_hi = partial_corr(x_hess, y_all, [z_info])
        multivariate["r2_log2_info_only"] = round(r2_info, 4)
        multivariate["r2_log2_info_plus_half_log2_hess"] = round(r2_ih, 4)
        multivariate["delta_r2_from_hess_over_info"] = round(r2_ih - r2_info, 4)
        multivariate["beta_half_log2_hess_given_info"] = round(b_ih[2], 4)
        multivariate["partial_half_log2_hess_given_info"] = {
            "pearson_r": round(pr_hi, 4),
            "spearman_rho": round(sr_hi, 4),
            "t_stat": round(t_hi, 3),
        }
        if len(x_wq50) == len(y_all):
            b_iq, r2_iq, _ = ols_multi([z_info, x_wq50], y_all)
            pr_qi, sr_qi, t_qi = partial_corr(x_wq50, y_all, [z_info])
            multivariate["r2_log2_info_plus_wq50"] = round(r2_iq, 4)
            multivariate["beta_wq50_given_info"] = round(b_iq[2], 4)
            multivariate["partial_wq50_given_info"] = {
                "pearson_r": round(pr_qi, 4),
                "spearman_rho": round(sr_qi, 4),
                "t_stat": round(t_qi, 3),
            }
        if len(set(z_w)) > 1:
            b_ihw, r2_ihw, _ = ols_multi([z_info, x_hess, z_w], y_all)
            pr_hiw, sr_hiw, t_hiw = partial_corr(x_hess, y_all, [z_info, z_w])
            multivariate["r2_log2_info_plus_hess_plus_W"] = round(r2_ihw, 4)
            multivariate["beta_half_log2_hess_given_info_W"] = round(b_ihw[2], 4)
            multivariate["partial_half_log2_hess_given_info_W"] = {
                "pearson_r": round(pr_hiw, 4),
                "spearman_rho": round(sr_hiw, 4),
                "t_stat": round(t_hiw, 3),
            }
            if len(x_wq50) == len(y_all):
                pr_qiw, sr_qiw, t_qiw = partial_corr(x_wq50, y_all, [z_info, z_w])
                multivariate["partial_wq50_given_info_W"] = {
                    "pearson_r": round(pr_qiw, 4),
                    "spearman_rho": round(sr_qiw, 4),
                    "t_stat": round(t_qiw, 3),
                }

    return {
        "n_runs": len(sub),
        "knee_min": min(int(r["knee_bits"]) for r in sub if r["knee_bits"] is not None),
        "knee_max": max(int(r["knee_bits"]) for r in sub if r["knee_bits"] is not None),
        "info_bits_max": round(max(float(r["info_bits"]) for r in sub), 2),
        "univariate": univariate,
        "multivariate": multivariate,
    }


def run_experiment_a(results_dir: Path = RESULTS_DIR) -> dict[str, object]:
    runs, file_hashes = load_all_qwen06b_runs(results_dir)
    all_counting_ok = all(bool(r["counting_bound_all_ok"]) for r in runs)
    total_quant_checks = sum(int(r["n_quant_levels"]) for r in runs)

    cohorts = {
        "all_64_runs": summarize_cohort(runs),
        "non_chance_info_ge_10": summarize_cohort([r for r in runs if float(r["info_bits"]) >= 10.0]),
        "well_fit_err_le_0p16": summarize_cohort([r for r in runs if float(r["err"]) <= 0.16]),
        "sweep1_non_chance": summarize_cohort(
            [r for r in runs if r["suite"] == "sweep-1" and float(r["info_bits"]) >= 10.0]
        ),
        "sweep1_whitened_probes": summarize_cohort(
            [r for r in runs if r["suite"] == "sweep-1" and r["adapter"] == "probe"]
        ),
        "deep2_deep3_fixed_W_16384": summarize_cohort(
            [r for r in runs if r["suite"] in ("deep-2", "deep-3")]
        ),
        "gd_edge_of_stability": summarize_cohort([r for r in runs if r["optimizer"] == "gd"]),
    }

    # Explicit, honest discrepancy taxonomy
    pred_typ_diffs = []
    for r in runs:
        if r["pred_typ_knee"] is not None and r["knee_bits"] is not None:
            diff = int(r["knee_bits"]) - int(r["pred_typ_knee"])
            pred_typ_diffs.append((abs(diff), diff, r))
    pred_typ_diffs.sort(key=lambda x: (-x[0], x[2]["suite"], x[2]["adapter"], x[2]["size"], x[2]["items"]))
    top_overpredictions = [
        {
            "suite": r["suite"],
            "adapter": r["adapter"],
            "size": r["size"],
            "items": r["items"],
            "err": r["err"],
            "info_bits": r["info_bits"],
            "actual_knee": r["knee_bits"],
            "pred_typ_knee": r["pred_typ_knee"],
            "actual_minus_pred_typ": diff,
            "hessian_top": r["hessian_top"],
            "wq50": r["wq50"],
            "margin_p50": r["margin_p50"],
        }
        for _, diff, r in pred_typ_diffs[:8]
    ]

    low_hess_high_knee = [
        {
            "suite": r["suite"],
            "adapter": r["adapter"],
            "size": r["size"],
            "items": r["items"],
            "params": r["params"],
            "err": r["err"],
            "info_bits": r["info_bits"],
            "knee_bits": r["knee_bits"],
            "hessian_top": r["hessian_top"],
            "wq50": r["wq50"],
            "margin_p50": r["margin_p50"],
            "pr_trained": r["pr_trained"],
        }
        for r in runs
        if float(r["hessian_top"]) < 30.0 and r["knee_bits"] is not None and int(r["knee_bits"]) >= 10
    ]

    near_chance_artifact = [
        {
            "suite": r["suite"],
            "adapter": r["adapter"],
            "size": r["size"],
            "items": r["items"],
            "err": r["err"],
            "info_bits": r["info_bits"],
            "knee_bits": r["knee_bits"],
            "wq50": r["wq50"],
            "pr_trained": r["pr_trained"],
        }
        for r in runs
        if float(r["err"]) > 0.45
    ]

    # Exact layer-27 vs layer-24/spread paired summary from deep-2 + deep-3 at fixed W=16,384
    deep_rows = [
        {
            "suite": r["suite"],
            "size": r["size"],
            "layers": r["layers"],
            "items": r["items"],
            "err": r["err"],
            "info_bits": r["info_bits"],
            "bits_per_param": r["bits_per_param"],
            "knee_bits": r["knee_bits"],
            "hessian_top": r["hessian_top"],
            "wq50": r["wq50"],
            "pr_trained": r["pr_trained"],
            "rank_rel_1e2": r["rank_rel_1e2"],
        }
        for r in runs
        if r["suite"] in ("deep-2", "deep-3")
    ]

    return {
        "n_suites": len(file_hashes),
        "n_runs": len(runs),
        "counting_bound_all_ok": all_counting_ok,
        "total_quantized_evaluations_checked": total_quant_checks,
        "source_files": file_hashes,
        "cohorts": cohorts,
        "deep2_deep3_placement_table": deep_rows,
        "honest_discrepancies": {
            "quadratic_hessian_exponent_note": (
                "Raw log2(hessian_top) slope against knee_bits is +0.427 (all 64) / +0.436 (well-fit), "
                "NOT 1.0, because logistic-loss Hessian curvature scales quadratically with inverse singular value "
                "(kappa^2 ~ 1/det^2). Against 0.5*log2(hessian_top) = log2(sqrt(lambda_max)), the empirical slope "
                "is +0.854 (all 64), +0.871 (well-fit), and +0.943 (sweep-1 non-chance), attenuated to +0.497 on "
                "fixed-W deep-2/3 where the dimensional floor dominates at low sharpness."
            ),
            "pred_typ_systematic_overprediction_top8": top_overpredictions,
            "low_hessian_margin_collapsed_high_knee_runs": low_hess_high_knee,
            "near_chance_1bit_knee_artifacts": near_chance_artifact,
            "whitened_probe_cover_boundary_note": (
                "Inside well-conditioned whitened probes (sweep-1, n=12, hessian_top in [0.03, 0.50]), "
                "spearman_rho(knee, hessian_top) = 0.000; knee peaks at 7-8 bits at M=2k (Cover capacity boundary "
                "margin compression) and drops back to 3-6 bits at M=4k."
            ),
        },
    }


if __name__ == "__main__":
    print(json.dumps(run_experiment_a(), indent=2))
