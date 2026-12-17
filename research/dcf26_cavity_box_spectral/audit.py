#!/usr/bin/env python3
"""DCF-26: Evidence-Conditioned Cavity-Box Spectral Certificate Audit.

Evaluates DCF-26's outward-rounded invariant cavity-box certificates and exact
Weitz Self-Avoiding Walk (SAW) marginal decision enclosures head-to-head against
DCF-25's global worst-case non-backtracking baseline (`chs01_rho_nb_full`),
heuristic confidence abstention, width thresholds, and a diagnostic-only local
fixed-point linearization (`DIAGNOSTIC_UNSOUND_FOR_GLOBAL_PROOF`) across:
  - DCF-14 held-out test (288 verified graphs / 576 cells),
  - DCF-21 generalization (407 verified graphs / 814 cells),
  - DCF-24 high-width regime (88 verified wide graphs / 88 cells, widths 5-19),
  - Pooled Real DCF (783 verified graphs / 1,478 cells),
  - Cohort D double dissociation (36 graphs / 72 cells, identical to DCF-25),
  - Cohort E evidence-saturated wide separation (12 wide graphs / 24 cells).

Also executes 14 independent adversarial certificate tampering / escape controls.

Usage:
  python audit.py            # run audit and write deterministic receipt.json
  python audit.py --check    # verify committed receipt.json byte-for-byte
"""
from __future__ import annotations

import argparse
import copy
import gzip
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parent
RESEARCH = ROOT.parent
for rel in ("dcf14_width_routing", "dcf16_decision_curriculum", "dcf25_spectral_regime_locus"):
    p = str(RESEARCH / rel)
    if p not in sys.path:
        sys.path.insert(0, p)
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import cavity_box_cert as CB  # noqa: E402
import curriculum16 as C16  # noqa: E402
import fg  # noqa: E402
from gen import make_problem  # noqa: E402

RECEIPT_FILE = ROOT / "receipt.json"

POLICY_ORDER = (
    "always_bp",
    "heuristic_conf_abstain",
    "width_le_4",
    "dcf25_global_nb_full",
    "dcf26_cav_nb_raw",
    "dcf26_cav_nb_readout",
    "dcf26_cav_exact_decision",
    "dcf26_patch_join_full",
    "dcf26_saw_readout_full",
    "dcf26_patch_join_saw_full",
    "diag_local_fp_unsound",
)


def _r6(x: float | None) -> float | None:
    if x is None:
        return None
    val = round(float(x), 6)
    return 0.0 if val == 0.0 else val


def _evaluate_cell_policy(policy: str, item: dict[str, Any]) -> bool:
    """Return True iff `policy` certifies BP safe on decision cell `item`."""
    if policy == "always_bp":
        return True
    if policy == "heuristic_conf_abstain":
        return item["p_bp"] is not None and fg.decide(item["p_bp"], item["penalty"]) >= 0
    if policy == "width_le_4":
        return item["width"] <= 4
    if policy == "dcf25_global_nb_full":
        return bool(item["safe_global_nb_cov"])
    if policy == "dcf26_cav_nb_raw":
        return bool(item["safe_cav_nb"])
    if policy == "dcf26_cav_nb_readout":
        return bool(item["safe_cav_nb_cov"])
    if policy == "dcf26_cav_exact_decision":
        return bool(item["safe_cav_nb_cov"] and item["safe_exact_margin"])
    if policy == "dcf26_patch_join_full":
        return bool(item["safe_global_nb_cov"] or (item["safe_cav_nb_cov"] and item["safe_exact_margin"]))
    if policy == "dcf26_saw_readout_full":
        return bool(item["q_covered"] and item["safe_exact_margin"])
    if policy == "dcf26_patch_join_saw_full":
        return bool(item["safe_global_nb_cov"] or (item["q_covered"] and item["safe_exact_margin"]))
    if policy == "diag_local_fp_unsound":
        return bool(item["local_fp_lt_1"] and item["q_covered"])
    raise ValueError(f"Unknown policy: {policy}")


def summarize_policies(items: list[dict[str, Any]], target_key: str) -> dict[str, Any]:
    """Score every routing/certification policy on a cohort of decision cells."""
    n = len(items)
    out: dict[str, Any] = {}
    for pol in POLICY_ORDER:
        n_safe = 0
        dec_err = 0
        conf_wrong = 0
        err_gt_002 = 0
        err_gt_005 = 0
        max_err = 0.0
        sum_err = 0.0
        routed_eu_sum = 0.0
        exact_eu_sum = 0.0

        for x in items:
            p_t = x[target_key]
            pen = x["penalty"]
            a_exact = fg.decide(p_t, pen)
            u_exact = fg.expected_utility(a_exact, p_t, pen)
            exact_eu_sum += u_exact
            if _evaluate_cell_policy(pol, x):
                n_safe += 1
                p_bp = x["p_bp"]
                if p_bp is None:
                    dec_err += 1
                    err_gt_002 += 1
                    err_gt_005 += 1
                    max_err = max(max_err, 1.0)
                    sum_err += 1.0
                    u_pol = 0.0
                else:
                    e = abs(p_bp - p_t)
                    sum_err += e
                    if e > max_err:
                        max_err = e
                    if e > 0.02:
                        err_gt_002 += 1
                    if e > 0.05:
                        err_gt_005 += 1
                    a_bp = fg.decide(p_bp, pen)
                    u_pol = fg.expected_utility(a_bp, p_t, pen)
                    if a_bp != a_exact:
                        dec_err += 1
                        if a_bp >= 0:
                            conf_wrong += 1
                routed_eu_sum += u_pol
            else:
                routed_eu_sum += u_exact

        n_esc = n - n_safe
        entry: dict[str, Any] = {
            "n_cells": n,
            "certified_safe": n_safe,
            "escalated": n_esc,
            "certified_safe_rate": _r6(n_safe / n if n else 0.0),
            "escalation_rate": _r6(n_esc / n if n else 0.0),
            "decision_errors": dec_err,
            "confident_wrong_decisions": conf_wrong,
            "false_safe_decision_rate": _r6(dec_err / n_safe if n_safe else 0.0),
            "err_gt_002": err_gt_002,
            "err_gt_005": err_gt_005,
            "max_abs_error": _r6(max_err),
            "mean_abs_error_certified": _r6(sum_err / n_safe if n_safe else 0.0),
            "routed_mean_eu": _r6(routed_eu_sum / n if n else 0.0),
            "exact_mean_eu": _r6(exact_eu_sum / n if n else 0.0),
            "routed_eu_regret": _r6((exact_eu_sum - routed_eu_sum) / n if n else 0.0),
        }
        if pol == "diag_local_fp_unsound":
            entry["diagnostic_status"] = CB.DIAGNOSTIC_LOCAL_LABEL
        out[pol] = entry
    return out


def summarize_by_family(graphs: list[dict[str, Any]], cells: list[dict[str, Any]]) -> dict[str, Any]:
    """Per-family global vs cavity-box vs diagnostic local linearization breakdown."""
    by_fam_g: dict[str, list[dict[str, Any]]] = {}
    for g in graphs:
        by_fam_g.setdefault(g["family"], []).append(g)
    by_fam_c: dict[str, list[dict[str, Any]]] = {}
    for c in cells:
        by_fam_c.setdefault(c["family"], []).append(c)

    out: dict[str, Any] = {}
    for fam in sorted(by_fam_g):
        rows = by_fam_g[fam]
        crows = by_fam_c[fam]
        n = len(rows)
        nc = len(crows)
        widths = [r["width"] for r in rows]
        rg = [r["rho_global_nb"] for r in rows]
        rc = [r["rho_cav_nb"] for r in rows]
        rl = [r["rho_local_fp"] for r in rows if r["rho_local_fp"] is not None]
        bws = [r["avg_box_width"] for r in rows if r["avg_box_width"] is not None]
        errs_all = [abs(r["p_bp"] - r["p_sol"]) for r in rows if r["p_bp"] is not None]
        cav_exact_cells = [c for c in crows if _evaluate_cell_policy("dcf26_cav_exact_decision", c)]
        cav_exact_errs = [abs(c["p_bp"] - c["p_sol"]) for c in cav_exact_cells if c["p_bp"] is not None]
        out[fam] = {
            "n_graphs": n,
            "n_cells": nc,
            "width_min": int(min(widths)),
            "width_median": _r6(float(np.median(widths))),
            "width_max": int(max(widths)),
            "rho_global_min": _r6(min(rg)),
            "rho_global_median": _r6(float(np.median(rg))),
            "rho_global_max": _r6(max(rg)),
            "rho_cav_min": _r6(min(rc)),
            "rho_cav_median": _r6(float(np.median(rc))),
            "rho_cav_max": _r6(max(rc)),
            "diag_local_fp_status": CB.DIAGNOSTIC_LOCAL_LABEL,
            "diag_local_fp_median": _r6(float(np.median(rl))) if rl else None,
            "diag_local_fp_lt_1_graphs": sum(1 for r in rows if r["local_fp_lt_1"]),
            "avg_box_width_median": _r6(float(np.median(bws))) if bws else None,
            "safe_dcf25_global_full_graphs": sum(1 for r in rows if r["safe_global_nb_cov"]),
            "safe_dcf26_cav_raw_graphs": sum(1 for r in rows if r["safe_cav_nb"]),
            "safe_dcf26_cav_readout_graphs": sum(1 for r in rows if r["safe_cav_nb_cov"]),
            "safe_dcf25_global_full_cells": sum(1 for c in crows if _evaluate_cell_policy("dcf25_global_nb_full", c)),
            "safe_dcf26_cav_readout_cells": sum(1 for c in crows if _evaluate_cell_policy("dcf26_cav_nb_readout", c)),
            "safe_dcf26_cav_exact_cells": len(cav_exact_cells),
            "safe_dcf26_patch_join_cells": sum(1 for c in crows if _evaluate_cell_policy("dcf26_patch_join_full", c)),
            "safe_dcf26_saw_readout_cells": sum(1 for c in crows if _evaluate_cell_policy("dcf26_saw_readout_full", c)),
            "max_bp_solver_err_all": _r6(max(errs_all) if errs_all else 0.0),
            "max_bp_solver_err_cav_exact": _r6(max(cav_exact_errs) if cav_exact_errs else 0.0),
        }
    return out


def _make_entries(
    meta: dict[str, Any],
    prob: fg.Problem,
    p_bp: float | None,
    p_sol: float,
    p_ref: float,
    penalties: tuple[int, ...],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Certify `prob`, check soundness invariants, and build graph + cell entries."""
    info = CB.certify_cavity_box_problem(prob, verify=False)
    saw = info["saw_enclosure"]
    pscale = saw["prob_scale"]
    saw_violation = False
    if saw["applicable"]:
        p_lo = saw["p_lo_int"] / float(pscale)
        p_hi = saw["p_hi_int"] / float(pscale)
        if not (p_lo - 1e-9 <= p_sol <= p_hi + 1e-9):
            saw_violation = True
    assert not saw_violation, f"Exact SAW enclosure violated on {meta}: p_sol={p_sol}, saw={saw}"

    ld = info["local_fp_diagnostic"]
    g_entry = {
        **meta,
        "m_nb": info["m"],
        "has_zero": info["has_zero"],
        "acyclic": info["acyclic"],
        "q_covered": info["q_covered"],
        "rho_global_nb": info["rho_global_nb"],
        "safe_global_nb": info["safe_global_nb"],
        "safe_global_nb_cov": info["safe_global_nb_cov"],
        "rho_cav_nb": info["rho_cav_nb"],
        "safe_cav_nb": info["safe_cav_nb"],
        "safe_cav_nb_cov": info["safe_cav_nb_cov"],
        "box_iters": info["box_iters"],
        "box_invariant": info["box_invariant"],
        "avg_box_width": info["avg_box_width"],
        "max_box_width": info["max_box_width"],
        "saw_applicable": bool(saw["applicable"]),
        "saw_p_lo_int": int(saw["p_lo_int"]),
        "saw_p_hi_int": int(saw["p_hi_int"]),
        "saw_width": float(saw["width"]),
        "saw_violation": saw_violation,
        "rho_local_fp": ld["rho_local_fp"],
        "local_fp_lt_1": bool(ld["local_lt_1"]),
        "p_bp": p_bp,
        "p_sol": float(p_sol),
        "p_ref": float(p_ref),
    }

    cells: list[dict[str, Any]] = []
    verified_saw_pens: list[int] = []
    for pen in penalties:
        safe_exact_margin = False
        if saw["applicable"] and p_bp is not None:
            a_lo = CB.decide_int(saw["p_lo_int"], pen, pscale)
            a_hi = CB.decide_int(saw["p_hi_int"], pen, pscale)
            a_bp = fg.decide(p_bp, pen)
            if a_lo == a_hi and a_bp == a_lo:
                safe_exact_margin = True
                if g_entry["safe_cav_nb_cov"]:
                    verified_saw_pens.append(pen)
        elif info["acyclic"] and info["q_covered"] and (not info["has_zero"]) and p_bp is not None:
            safe_exact_margin = True

        cells.append(
            {
                **g_entry,
                "penalty": pen,
                "safe_exact_margin": safe_exact_margin,
            }
        )

    # Independently verify every positive cavity-box certificate ONCE per graph (including SAW pens)!
    if g_entry["safe_cav_nb"]:
        ok_v, rsn_v = CB.verify_cavity_box_certificate(
            prob,
            info["cert_cav"],
            require_readout_coverage=bool(verified_saw_pens),
            require_global_enclosure=True,
            require_exact_decision_penalty=verified_saw_pens if verified_saw_pens else None,
            claimed_p_bp=p_bp if verified_saw_pens else None,
        )
        assert ok_v, f"Independent DCF-26 verification failed on {meta}: {rsn_v}"
    return g_entry, cells


def load_dcf14_or_dcf21_cohort(
    path: Path,
    penalties: tuple[int, ...] = (4, 9),
    budget_key: str = "bp_B18",
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    raw = json.loads(
        gzip.open(path, "rt", encoding="utf-8").read()
        if path.suffix == ".gz"
        else path.read_text(encoding="utf-8")
    )
    graphs: list[dict[str, Any]] = []
    cells: list[dict[str, Any]] = []
    for rec in raw["records"]:
        if not rec["verified"]:
            continue
        sp = rec["spec"]
        prob = make_problem(sp["family"], sp["n"], sp["seed"], sp["noise"], sp["query_size"], sp["misspec"])
        bp = rec["methods"].get(budget_key)
        p_bp = bp["p"] if (bp is not None and bp.get("p") is not None) else None
        ve = rec["methods"].get("ve_min_fill")
        p_sol = ve["p"] if (ve is not None and ve.get("p") is not None) else rec["reference"]
        p_ref = rec["reference"]
        meta = {
            "family": sp["family"],
            "n": int(sp["n"]),
            "seed": int(sp["seed"]),
            "query_size": int(sp["query_size"]),
            "misspec": bool(sp["misspec"]),
            "width": int(rec["features"]["width_min_fill"]),
        }
        g, cs = _make_entries(meta, prob, p_bp, float(p_sol), float(p_ref), penalties)
        graphs.append(g)
        cells.extend(cs)
    return graphs, cells


def load_dcf24_cohort(path: Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    recs = [json.loads(line) for line in gzip.open(path, "rt", encoding="utf-8")]
    graphs: list[dict[str, Any]] = []
    cells: list[dict[str, Any]] = []
    for rec in recs:
        prob = C16.to_problem(rec)
        bp = rec["receipts"]["bp"]
        p_bp = bp["p"] if (bp is not None and bp.get("p") is not None) else None
        ex = [o for o in rec["operators"] if o["exact"] and o.get("p") is not None]
        p_sol = ex[0]["p"] if ex else rec["verification"]["reference_p"]
        p_ref = rec["verification"]["reference_p"]
        pen = int(-rec["decision_rule"]["reward"]["wrong"])
        meta = {
            "family": rec["family"],
            "n": int(rec["n"]),
            "seed": int(rec["seed"]),
            "query_size": len(rec["problem"]["query"]),
            "misspec": bool(rec["conditions"]["model_misspecified"]),
            "width": int(rec["candidate_representations"][3]["induced_width"]),
        }
        g, cs = _make_entries(meta, prob, p_bp, float(p_sol), float(p_ref), (pen,))
        graphs.append(g)
        cells.extend(cs)
    return graphs, cells


def build_cohort_d() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Reuse DCF-25's exact 36-graph double-dissociation suite under DCF-26 certification."""
    specs: list[tuple[str, int, fg.Problem]] = []
    for idx, noise in enumerate([0.01, 0.02, 0.03, 0.04, 0.05, 0.07]):
        scopes = [(0, 1), (1, 2), (2, 3), (3, 0), (0, 2), (0,), (1,), (3,)]
        tables = [
            fg.sensor_table(2, "agree", 1, noise),
            fg.sensor_table(2, "agree", 1, noise),
            fg.sensor_table(2, "agree", 1, noise),
            fg.sensor_table(2, "agree", 1, noise),
            fg.sensor_table(2, "agree", 0, noise),
            fg.sensor_table(1, "id", 1, 0.24 + 0.01 * idx),
            fg.sensor_table(1, "id", 0, 0.26 + 0.01 * idx),
            fg.sensor_table(1, "id", 1, 0.28 + 0.01 * idx),
        ]
        specs.append(("narrow_noncontractive_Z", 25000 + idx, fg.Problem(4, scopes, tables, (0,))))
    for idx, noise in enumerate([0.02, 0.03, 0.04, 0.05, 0.06, 0.08]):
        scopes = [(0, 1), (0, 1), (1, 2), (2, 0), (0,), (1,), (2,)]
        tables = [
            fg.sensor_table(2, "agree", 1, noise),
            fg.sensor_table(2, "agree", 1, noise),
            fg.sensor_table(2, "agree", 1, noise),
            fg.sensor_table(2, "agree", 0, noise),
            fg.sensor_table(1, "id", 1, 0.30),
            fg.sensor_table(1, "id", 1, 0.35),
            fg.sensor_table(1, "id", 0, 0.32),
        ]
        specs.append(("narrow_noncontractive_Z", 25010 + idx, fg.Problem(3, scopes, tables, (0,))))
    for idx, (n_vars, noise) in enumerate(
        [(10, 0.455), (10, 0.46), (10, 0.465), (12, 0.462), (12, 0.466), (12, 0.47)]
    ):
        rng = np.random.default_rng(25100 + idx)
        scopes, tables = [], []
        for i in range(n_vars):
            scopes.append((i,))
            tables.append(fg.sensor_table(1, "id", int(rng.integers(2)), 0.15))
        for i in range(n_vars):
            for j in range(i + 1, n_vars):
                if rng.random() < 0.85:
                    scopes.append((i, j))
                    kind = "xor" if (i + j) % 2 == 0 else "agree"
                    tables.append(fg.sensor_table(2, kind, int(rng.integers(2)), noise))
        specs.append(("wide_contractive_U", 25100 + idx, fg.Problem(n_vars, scopes, tables, (0,))))
    for idx, (side, noise) in enumerate(
        [(6, 0.38), (6, 0.39), (6, 0.40), (7, 0.385), (7, 0.395), (7, 0.405)]
    ):
        rng = np.random.default_rng(25200 + idx)
        n_vars = side * side
        scopes, tables = [], []
        for v in range(n_vars):
            scopes.append((v,))
            tables.append(fg.sensor_table(1, "id", int(rng.integers(2)), 0.15))
        for r in range(side):
            for c in range(side):
                v = r * side + c
                if c + 1 < side:
                    scopes.append((v, v + 1))
                    tables.append(fg.sensor_table(2, "agree", int(rng.integers(2)), noise))
                if r + 1 < side:
                    scopes.append((v, v + side))
                    tables.append(fg.sensor_table(2, "xor", int(rng.integers(2)), noise))
        specs.append(("wide_contractive_U", 25200 + idx, fg.Problem(n_vars, scopes, tables, (0,))))
    for idx, (deg, loop_noise) in enumerate(
        [(5, 0.25), (6, 0.24), (7, 0.26), (8, 0.22), (9, 0.25), (10, 0.23)]
    ):
        rng = np.random.default_rng(25300 + idx)
        n_vars = 3 + deg
        scopes = [(0, 1), (1, 2), (2, 0)]
        tables = [
            fg.sensor_table(2, "agree", 1, loop_noise),
            fg.sensor_table(2, "xor", 0, loop_noise),
            fg.sensor_table(2, "agree", 1, loop_noise),
        ]
        for leaf in range(3, n_vars):
            scopes.append((0, leaf))
            tables.append(fg.sensor_table(2, "agree", int(rng.integers(2)), 0.05))
        for v in range(n_vars):
            scopes.append((v,))
            tables.append(fg.sensor_table(1, "id", int(rng.integers(2)), 0.18))
        specs.append(("asymmetric_nb_only_U", 25300 + idx, fg.Problem(n_vars, scopes, tables, (0,))))
    for idx, (strong_e, weak_e) in enumerate(
        [(0.04, 0.34), (0.05, 0.35), (0.06, 0.36), (0.03, 0.35), (0.04, 0.36), (0.05, 0.37)]
    ):
        rng = np.random.default_rng(25400 + idx)
        n_vars = 8
        scopes = [(0, 1), (1, 2), (2, 3), (3, 0), (0, 4), (0, 5), (2, 6), (2, 7)]
        tables = [
            fg.sensor_table(2, "agree", 1, weak_e),
            fg.sensor_table(2, "xor", 1, weak_e),
            fg.sensor_table(2, "agree", 0, weak_e),
            fg.sensor_table(2, "xor", 0, weak_e),
            fg.sensor_table(2, "agree", int(rng.integers(2)), strong_e),
            fg.sensor_table(2, "agree", int(rng.integers(2)), strong_e),
            fg.sensor_table(2, "agree", int(rng.integers(2)), strong_e),
            fg.sensor_table(2, "agree", int(rng.integers(2)), strong_e),
        ]
        for v in range(n_vars):
            scopes.append((v,))
            tables.append(fg.sensor_table(1, "id", int(rng.integers(2)), 0.18))
        specs.append(("asymmetric_nb_only_U", 25400 + idx, fg.Problem(n_vars, scopes, tables, (0,))))

    graphs, cells = [], []
    for fam, seed, prob in specs:
        comp, variables = fg.query_component(prob)
        order, width = fg.elimination_order(variables, comp.scopes, comp.query, "min_fill")
        p_exact = float(fg.variable_elimination(prob, order=order)["p"])
        p_bp = fg.loopy_bp(prob, max_iters=100, damping=0.5, tol=1e-7)["p"]
        meta = {
            "family": fam,
            "n": int(prob.n),
            "seed": int(seed),
            "query_size": len(prob.query),
            "misspec": False,
            "width": int(width),
        }
        g, cs = _make_entries(meta, prob, float(p_bp) if p_bp is not None else None, p_exact, p_exact, (4, 9))
        graphs.append(g)
        cells.extend(cs)
    return graphs, cells


def build_cohort_e_evidence_saturated() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Cohort E: 12 wide strongly-coupled graphs (`rho_global > 1.5`, width 6-7) where
    unary evidence saturation contracts `B_cav` (`rho_cav < 0.5`), mirroring Lean Theorem 12.
    """
    specs: list[tuple[str, int, fg.Problem]] = []
    for idx, (side, edge_e, unary_e) in enumerate(
        [
            (6, 0.18, 0.04),
            (6, 0.19, 0.04),
            (6, 0.20, 0.05),
            (6, 0.21, 0.05),
            (6, 0.22, 0.06),
            (6, 0.23, 0.06),
            (7, 0.19, 0.04),
            (7, 0.20, 0.04),
            (7, 0.21, 0.05),
            (7, 0.22, 0.05),
            (7, 0.23, 0.06),
            (7, 0.24, 0.06),
        ]
    ):
        rng = np.random.default_rng(26500 + idx)
        n_vars = side * side
        truth = rng.integers(0, 2, size=n_vars)
        scopes, tables = [], []
        for v in range(n_vars):
            scopes.append((v,))
            tables.append(fg.sensor_table(1, "id", int(truth[v]), unary_e))
        for r in range(side):
            for c in range(side):
                v = r * side + c
                if c + 1 < side:
                    u = v + 1
                    y = int(truth[v] == truth[u])
                    scopes.append((v, u))
                    tables.append(fg.sensor_table(2, "agree", y, edge_e))
                if r + 1 < side:
                    u = v + side
                    y = int(truth[v] ^ truth[u])
                    scopes.append((v, u))
                    tables.append(fg.sensor_table(2, "xor", y, edge_e))
        specs.append(("evidence_saturated_wide_U", 26500 + idx, fg.Problem(n_vars, scopes, tables, (0,))))

    graphs, cells = [], []
    for fam, seed, prob in specs:
        comp, variables = fg.query_component(prob)
        order, width = fg.elimination_order(variables, comp.scopes, comp.query, "min_fill")
        p_exact = float(fg.variable_elimination(prob, order=order)["p"])
        p_bp = fg.loopy_bp(prob, max_iters=100, damping=0.5, tol=1e-7)["p"]
        meta = {
            "family": fam,
            "n": int(prob.n),
            "seed": int(seed),
            "query_size": len(prob.query),
            "misspec": False,
            "width": int(width),
        }
        g, cs = _make_entries(meta, prob, float(p_bp) if p_bp is not None else None, p_exact, p_exact, (4, 9))
        graphs.append(g)
        cells.extend(cs)
    return graphs, cells


def run_adversarial_controls() -> dict[str, Any]:
    """Execute 14 adversarial cavity-box & exact-marginal certificate tampering controls."""
    # Strongly coupled diamond (K4 - e): rho_global = 1.095 > 1 yet unary evidence contracts rho_cav = 0.016 < 1!
    base_prob = fg.Problem(
        4,
        [(0, 1), (1, 2), (2, 3), (3, 0), (0, 2), (0,), (1,), (2,), (3,)],
        [
            fg.sensor_table(2, "agree", 1, 0.14),
            fg.sensor_table(2, "agree", 1, 0.14),
            fg.sensor_table(2, "agree", 1, 0.14),
            fg.sensor_table(2, "agree", 1, 0.14),
            fg.sensor_table(2, "agree", 1, 0.14),
            fg.sensor_table(1, "id", 1, 0.03),
            fg.sensor_table(1, "id", 1, 0.03),
            fg.sensor_table(1, "id", 1, 0.03),
            fg.sensor_table(1, "id", 1, 0.03),
        ],
        (0,),
    )
    base_info = CB.certify_cavity_box_problem(base_prob)
    base_cert = base_info["cert_cav"]
    base_p_bp = float(fg.loopy_bp(base_prob, max_iters=100, damping=0.5, tol=1e-9)["p"])
    ok_base, rsn_base = CB.verify_cavity_box_certificate(
        base_prob,
        base_cert,
        require_readout_coverage=True,
        require_global_enclosure=True,
        require_exact_decision_penalty=4,
        claimed_p_bp=base_p_bp,
    )
    assert ok_base and rsn_base == "VALID", f"Base cavity cert failed: {rsn_base}"
    assert (not base_info["safe_global_nb"]) and base_info["safe_cav_nb"]

    ferro_prob = fg.Problem(
        2,
        [(0, 1), (0, 1), (0, 1)],
        [
            fg.sensor_table(2, "agree", 1, 0.05),
            fg.sensor_table(2, "agree", 1, 0.05),
            fg.sensor_table(2, "agree", 1, 0.05),
        ],
        (0,),
    )
    ferro_info = CB.certify_cavity_box_problem(ferro_prob)
    ferro_model = CB._prepare_graph_model(ferro_prob)

    uncovered_prob = fg.Problem(
        3,
        [(0, 1), (1, 2), (0,), (2,)],
        [
            fg.sensor_table(2, "agree", 1, 0.05),
            fg.sensor_table(2, "agree", 1, 0.05),
            fg.sensor_table(1, "id", 1, 0.15),
            fg.sensor_table(1, "id", 1, 0.15),
        ],
        (0, 2),
    )
    uncovered_cert = CB.certify_cavity_box_problem(uncovered_prob)["cert_cav"]

    recs24 = [
        json.loads(line)
        for line in gzip.open(RESEARCH / "dcf24_high_width/records24.jsonl.gz", "rt", encoding="utf-8")
    ]
    bethe_rec = [r for r in recs24 if r["family"] == "grid" and r["n"] == 100 and r["seed"] == 487100][0]
    bethe_prob = C16.to_problem(bethe_rec)
    bethe_info = CB.certify_cavity_box_problem(bethe_prob)
    bethe_p_bp = float(bethe_rec["receipts"]["bp"]["p"])

    controls: list[dict[str, Any]] = []

    def record(name: str, ok: bool, reason: str, expected_prefix: str) -> None:
        rejected = (not ok) and reason.startswith(expected_prefix)
        controls.append(
            {
                "name": name,
                "rejected": rejected,
                "verifier_ok": ok,
                "reason": reason,
                "expected_prefix": expected_prefix,
            }
        )

    # 1. Forged non-invariant box shifted up
    c1 = copy.deepcopy(base_cert)
    c1["L_int"][0] = c1["U_int"][0] + 1000
    c1["U_int"][0] = c1["L_int"][0] + 5000
    ok, rsn = CB.verify_cavity_box_certificate(base_prob, c1)
    record("01_forged_non_invariant_box_shifted_up", ok, rsn, "box_not_invariant")

    # 2. Forged non-invariant box shifted down
    c2 = copy.deepcopy(base_cert)
    c2["U_int"][0] = c2["L_int"][0] - 1000
    c2["L_int"][0] = c2["U_int"][0] - 5000
    ok, rsn = CB.verify_cavity_box_certificate(base_prob, c2)
    record("02_forged_non_invariant_box_shifted_down", ok, rsn, "box_not_invariant")

    # 3. Inverted box interval (L > U)
    c3 = copy.deepcopy(base_cert)
    c3["L_int"][0] = c3["U_int"][0] + 10
    ok, rsn = CB.verify_cavity_box_certificate(base_prob, c3)
    record("03_inverted_cavity_box_interval", ok, rsn, "invalid_box_interval")

    # 4. Local-only invariant ferromagnetic lobe missing global enclosure
    c4 = copy.deepcopy(ferro_info["cert_cav"])
    c4["L_int"] = [2_800_000] * c4["m"]
    c4["U_int"] = [3_100_000] * c4["m"]
    rows_loc = CB.extract_cavity_nb_rows(ferro_model, c4["L_int"], c4["U_int"], CB.BOX_SCALE)
    c4["rows_int"] = rows_loc
    c4["w"] = [1] * c4["m"]
    c4["num"] = CB.SC._exact_weighted_num(rows_loc, c4["w"])
    ok_loc_only, _ = CB.verify_cavity_box_certificate(ferro_prob, c4, require_global_enclosure=False)
    assert ok_loc_only, "Expected positive ferromagnetic lobe to be locally invariant & contractive"
    ok, rsn = CB.verify_cavity_box_certificate(ferro_prob, c4, require_global_enclosure=True)
    record("04_local_ferromagnetic_lobe_missing_global_enclosure", ok, rsn, "box_not_globally_enclosing")

    # 5. Understated local Jacobian entry
    c5 = copy.deepcopy(base_cert)
    for row in c5["rows_int"]:
        if row:
            col, val = row[0]
            row[0] = (col, val - 1)
            break
    ok, rsn = CB.verify_cavity_box_certificate(base_prob, c5)
    record("05_understated_local_jacobian_entry", ok, rsn, "understated_local_coupling")

    # 6. Point linearization M(m*) substituted for box supremum M(B_cav)
    c6 = copy.deepcopy(ferro_info["cert_cav"])
    c6["rows_int"] = rows_loc
    c6["w"] = [1] * c6["m"]
    c6["num"] = CB.SC._exact_weighted_num(rows_loc, c6["w"])
    ok, rsn = CB.verify_cavity_box_certificate(ferro_prob, c6)
    record("06_point_linearization_substituted_for_box_sup", ok, rsn, "understated_local_coupling")

    # 7. Missing non-backtracking edge in local matrix
    c7 = copy.deepcopy(base_cert)
    for row in c7["rows_int"]:
        if row:
            row.pop(0)
            break
    ok, rsn = CB.verify_cavity_box_certificate(base_prob, c7)
    record("07_missing_nb_edge_in_local_matrix", ok, rsn, "missing_nb_edge")

    # 8. Forged contraction numerator lowered below tight weighted ratio
    c8 = copy.deepcopy(base_cert)
    tight_num = CB.SC._exact_weighted_num(c8["rows_int"], c8["w"])
    c8["num"] = max(0, tight_num - 1)
    ok, rsn = CB.verify_cavity_box_certificate(base_prob, c8)
    record("08_forged_contraction_bound_num", ok, rsn, "row_contraction_violated")

    # 9. Non-contractive num >= den
    c9 = copy.deepcopy(base_cert)
    c9["num"] = c9["den"]
    ok, rsn = CB.verify_cavity_box_certificate(base_prob, c9)
    record("09_non_contractive_num_ge_den", ok, rsn, "invalid_contraction_num")

    # 10. Zero Collatz-Wielandt gauge weight
    c10 = copy.deepcopy(base_cert)
    c10["w"][0] = 0
    ok, rsn = CB.verify_cavity_box_certificate(base_prob, c10)
    record("10_zero_collatz_wielandt_weight", ok, rsn, "non_positive_weight")

    # 11. Tampered Collatz-Wielandt weight breaking row inequality
    c11 = copy.deepcopy(base_cert)
    c11["w"][0] = max(1, c11["w"][0] // 8)
    c11["num"] = tight_num
    ok, rsn = CB.verify_cavity_box_certificate(base_prob, c11)
    record("11_tampered_collatz_wielandt_weight", ok, rsn, "row_contraction_violated")

    # 12. Forged readout coverage claim (Z_readout)
    c12 = copy.deepcopy(uncovered_cert)
    c12["q_covered"] = True
    ok, rsn = CB.verify_cavity_box_certificate(uncovered_prob, c12, require_readout_coverage=True)
    record("12_forged_readout_coverage_claim", ok, rsn, "readout_uncovered")

    # 13. Forged / artificially narrowed SAW exact-marginal enclosure
    c13 = copy.deepcopy(bethe_info["cert_cav"])
    c13["saw_enclosure"]["p_lo_int"] = 180_000
    c13["saw_enclosure"]["p_hi_int"] = 195_000
    ok, rsn = CB.verify_cavity_box_certificate(
        bethe_prob,
        c13,
        require_readout_coverage=True,
        require_exact_decision_penalty=4,
        claimed_p_bp=bethe_p_bp,
    )
    record("13_forged_narrowed_saw_marginal_enclosure", ok, rsn, "forged_marginal_enclosure")

    # 14. Real DCF-24 grid n=100 Bethe threshold-straddling escape caught by Z_bethe
    assert bethe_info["safe_cav_nb_cov"], "Expected grid n=100 seed=487100 to pass cav_nb_cov"
    ok, rsn = CB.verify_cavity_box_certificate(
        bethe_prob,
        bethe_info["cert_cav"],
        require_readout_coverage=True,
        require_exact_decision_penalty=4,
        claimed_p_bp=bethe_p_bp,
    )
    record("14_bethe_threshold_straddling_caught_on_dcf24_grid", ok, rsn, "bethe_margin_uncertified")

    return {
        "total_controls": len(controls),
        "all_rejected": all(c["rejected"] for c in controls),
        "base_valid_cert_passed": bool(ok_base),
        "controls": controls,
    }


def build_receipt() -> dict[str, Any]:
    """Run the complete deterministic DCF-26 empirical & adversarial audit."""
    p14 = RESEARCH / "dcf14_width_routing" / "receipt14_test.json"
    p21 = RESEARCH / "dcf21_escalation_generalization" / "receipt21.json.gz"
    p24 = RESEARCH / "dcf24_high_width" / "records24.jsonl.gz"

    g14, c14 = load_dcf14_or_dcf21_cohort(p14)
    g21, c21 = load_dcf14_or_dcf21_cohort(p21)
    g24, c24 = load_dcf24_cohort(p24)
    gd, cd = build_cohort_d()
    ge, ce = build_cohort_e_evidence_saturated()

    g_real = g14 + g21 + g24
    c_real = c14 + c21 + c24

    def pack_cohort(
        name: str,
        source: str,
        graphs: list[dict[str, Any]],
        cells: list[dict[str, Any]],
    ) -> dict[str, Any]:
        g_global = sum(1 for g in graphs if g["safe_global_nb_cov"])
        g_cav_raw = sum(1 for g in graphs if g["safe_cav_nb"])
        g_cav_ro = sum(1 for g in graphs if g["safe_cav_nb_cov"])
        sol = summarize_policies(cells, "p_sol")
        ref = summarize_policies(cells, "p_ref")
        return {
            "name": name,
            "source": source,
            "n_graphs": len(graphs),
            "n_decision_cells": len(cells),
            "width_range": [int(min(g["width"] for g in graphs)), int(max(g["width"] for g in graphs))],
            "invariants": {
                "monotone_refinement_global_subset_cav": all(
                    (not g["safe_global_nb"]) or g["safe_cav_nb"] for g in graphs
                ),
                "all_finite_boxes_invariant": all((not g["has_zero"]) <= g["box_invariant"] for g in graphs),
                "saw_enclosure_violations": sum(1 for g in graphs if g["saw_violation"]),
            },
            "coverage_summary": {
                "dcf25_global_full_graphs": g_global,
                "dcf26_cav_raw_graphs": g_cav_raw,
                "dcf26_cav_readout_graphs": g_cav_ro,
                "dcf25_global_full_cells": sol["dcf25_global_nb_full"]["certified_safe"],
                "dcf26_cav_readout_cells": sol["dcf26_cav_nb_readout"]["certified_safe"],
                "dcf26_cav_exact_cells": sol["dcf26_cav_exact_decision"]["certified_safe"],
                "dcf26_patch_join_cells": sol["dcf26_patch_join_full"]["certified_safe"],
                "dcf26_saw_readout_cells": sol["dcf26_saw_readout_full"]["certified_safe"],
                "dcf26_patch_join_saw_cells": sol["dcf26_patch_join_saw_full"]["certified_safe"],
                "gain_patch_join_over_dcf25_cells": (
                    sol["dcf26_patch_join_full"]["certified_safe"] - sol["dcf25_global_nb_full"]["certified_safe"]
                ),
                "gain_patch_join_saw_over_dcf25_cells": (
                    sol["dcf26_patch_join_saw_full"]["certified_safe"] - sol["dcf25_global_nb_full"]["certified_safe"]
                ),
            },
            "policies_vs_solver_exact": sol,
            "policies_vs_generating_ref": ref,
            "by_family": summarize_by_family(graphs, cells),
        }

    cohorts = {
        "dcf14_test": pack_cohort(
            "DCF-14 held-out test (10 families, B=18, pen in {4,9})",
            "research/dcf14_width_routing/receipt14_test.json",
            g14,
            c14,
        ),
        "dcf21_generalization": pack_cohort(
            "DCF-21 escalation generalization (10 families, B=18, pen in {4,9})",
            "research/dcf21_escalation_generalization/receipt21.json.gz",
            g21,
            c21,
        ),
        "dcf24_high_width": pack_cohort(
            "DCF-24 high-width regime (dense/grid/sparse, width 5-19, B=18)",
            "research/dcf24_high_width/records24.jsonl.gz",
            g24,
            c24,
        ),
        "pooled_real_dcf": pack_cohort(
            "Pooled real DCF-14 test + DCF-21 + DCF-24 (783 verified graphs)",
            "pooled(dcf14_test, dcf21_generalization, dcf24_high_width)",
            g_real,
            c_real,
        ),
        "cohort_d_double_dissociation": pack_cohort(
            "Cohort D controlled narrow-vs-wide & asymmetric suite (DCF-25 match)",
            "deterministic_generator(dcf26_cohort_d)",
            gd,
            cd,
        ),
        "cohort_e_evidence_saturated": pack_cohort(
            "Cohort E wide evidence-saturated strong-coupling separation (width 6-7)",
            "deterministic_generator(dcf26_cohort_e)",
            ge,
            ce,
        ),
    }

    dcf24_cert_details = []
    dcf24_bethe_caught = []
    for c in c24:
        if _evaluate_cell_policy("dcf26_cav_nb_readout", c):
            a_bp = fg.decide(c["p_bp"], c["penalty"])
            a_sol = fg.decide(c["p_sol"], c["penalty"])
            rec_item = {
                "family": c["family"],
                "n": c["n"],
                "seed": c["seed"],
                "width": c["width"],
                "rho_global_nb": _r6(c["rho_global_nb"]),
                "rho_cav_nb": _r6(c["rho_cav_nb"]),
                "avg_box_width": _r6(c["avg_box_width"]),
                "saw_width": _r6(c["saw_width"]),
                "safe_exact_margin": c["safe_exact_margin"],
                "bp_solver_abs_err": _r6(abs(c["p_bp"] - c["p_sol"])),
                "bp_decision_error": bool(a_bp != a_sol),
            }
            dcf24_cert_details.append(rec_item)
            if not c["safe_exact_margin"]:
                dcf24_bethe_caught.append(rec_item)

    adv = run_adversarial_controls()

    pooled_sol = cohorts["pooled_real_dcf"]["policies_vs_solver_exact"]
    c14_sol = cohorts["dcf14_test"]["policies_vs_solver_exact"]
    c21_sol = cohorts["dcf21_generalization"]["policies_vs_solver_exact"]
    c24_sol = cohorts["dcf24_high_width"]["policies_vs_solver_exact"]
    c24_fam = cohorts["dcf24_high_width"]["by_family"]
    d_fam = cohorts["cohort_d_double_dissociation"]["by_family"]
    e_fam = cohorts["cohort_e_evidence_saturated"]["by_family"]
    e_sol = cohorts["cohort_e_evidence_saturated"]["policies_vs_solver_exact"]

    gates = {
        "G1_zero_false_safe_certified_policies_pooled_real": (
            pooled_sol["dcf25_global_nb_full"]["decision_errors"] == 0
            and pooled_sol["dcf26_cav_exact_decision"]["decision_errors"] == 0
            and pooled_sol["dcf26_patch_join_full"]["decision_errors"] == 0
            and pooled_sol["dcf26_saw_readout_full"]["decision_errors"] == 0
            and pooled_sol["dcf26_patch_join_saw_full"]["decision_errors"] == 0
        ),
        "G2_breaks_dcf25_zero_coverage_on_dcf24_wide": (
            c24_sol["dcf25_global_nb_full"]["certified_safe"] == 0
            and c24_sol["dcf26_cav_exact_decision"]["certified_safe"] >= 20
            and c24_sol["dcf26_cav_exact_decision"]["decision_errors"] == 0
            and c24_sol["dcf26_patch_join_saw_full"]["certified_safe"] >= 24
            and c24_sol["dcf26_patch_join_saw_full"]["decision_errors"] == 0
        ),
        "G3_strict_coverage_gain_every_real_cohort": (
            c14_sol["dcf26_patch_join_full"]["certified_safe"] > c14_sol["dcf25_global_nb_full"]["certified_safe"]
            and c21_sol["dcf26_patch_join_full"]["certified_safe"] > c21_sol["dcf25_global_nb_full"]["certified_safe"]
            and c24_sol["dcf26_patch_join_full"]["certified_safe"] > c24_sol["dcf25_global_nb_full"]["certified_safe"]
            and pooled_sol["dcf26_patch_join_full"]["certified_safe"]
            > pooled_sol["dcf25_global_nb_full"]["certified_safe"] + 100
        ),
        "G4_monotone_refinement_and_saw_soundness_invariants": all(
            c["invariants"]["monotone_refinement_global_subset_cav"]
            and c["invariants"]["all_finite_boxes_invariant"]
            and c["invariants"]["saw_enclosure_violations"] == 0
            for c in cohorts.values()
        ),
        "G5_bethe_locus_and_dense_local_gap_characterized": (
            pooled_sol["dcf26_cav_nb_readout"]["decision_errors"] > 0
            and pooled_sol["dcf26_cav_exact_decision"]["decision_errors"] == 0
            and c24_fam["dense"]["safe_dcf26_cav_readout_graphs"] == 0
            and c24_fam["dense"]["diag_local_fp_lt_1_graphs"] >= 25
        ),
        "G6_cohort_d_and_e_separation_verified": (
            d_fam["narrow_noncontractive_Z"]["safe_dcf26_cav_exact_cells"] == 0
            and d_fam["wide_contractive_U"]["safe_dcf26_patch_join_cells"] == 24
            and d_fam["asymmetric_nb_only_U"]["safe_dcf26_patch_join_cells"] == 24
            and e_fam["evidence_saturated_wide_U"]["safe_dcf25_global_full_graphs"] == 0
            and e_fam["evidence_saturated_wide_U"]["safe_dcf26_cav_readout_graphs"] == 12
            and e_fam["evidence_saturated_wide_U"]["safe_dcf26_cav_exact_cells"] == 24
            and e_sol["dcf26_cav_exact_decision"]["decision_errors"] == 0
        ),
        "G7_all_14_adversarial_controls_rejected": (
            adv["total_controls"] >= 14 and adv["all_rejected"]
        ),
    }

    input_digests = {
        "dcf14_test_sha256": hashlib.sha256(p14.read_bytes()).hexdigest(),
        "dcf21_receipt_sha256": hashlib.sha256(p21.read_bytes()).hexdigest(),
        "dcf24_records_sha256": hashlib.sha256(p24.read_bytes()).hexdigest(),
    }

    return {
        "schema": "dcf26.cavity_box_spectral_audit.v1",
        "status": "PASS" if all(gates.values()) else "FAIL",
        "parameters": {
            "cert_den": CB.CERT_DEN,
            "box_scale": CB.BOX_SCALE,
            "prob_scale": CB.PROB_SCALE,
            "cav_max_iters": CB.DEFAULT_CAV_MAX_ITERS,
            "saw_max_nodes": CB.DEFAULT_SAW_MAX_NODES,
            "saw_max_edge_ops": CB.DEFAULT_SAW_MAX_EDGE_OPS,
            "saw_max_depth": CB.DEFAULT_SAW_MAX_DEPTH,
        },
        "input_digests": input_digests,
        "gates": gates,
        "cohorts": cohorts,
        "dcf24_characterization": {
            "cav_readout_certified_count": len(dcf24_cert_details),
            "cav_exact_certified_count": sum(1 for x in dcf24_cert_details if x["safe_exact_margin"]),
            "bethe_locus_escalated_count": len(dcf24_bethe_caught),
            "bethe_locus_escalated_cases": dcf24_bethe_caught,
            "cav_readout_details": dcf24_cert_details,
        },
        "adversarial_controls": adv,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Verify committed receipt.json")
    args = parser.parse_args(argv)

    receipt = build_receipt()
    text = json.dumps(receipt, indent=2, sort_keys=False) + "\n"

    if args.check:
        cur = RECEIPT_FILE.read_bytes().decode("utf-8")
        if cur != text:
            print("FAIL: receipt.json drifted from deterministic audit.py output", file=sys.stderr)
            return 1
        print(f"PASS: receipt.json matches byte-for-byte; status={receipt['status']}, gates={receipt['gates']}")
        return 0

    RECEIPT_FILE.write_bytes(text.encode("utf-8"))
    print(f"WROTE receipt.json: status={receipt['status']}, gates={receipt['gates']}")
    for cname, cdata in receipt["cohorts"].items():
        sol = cdata["policies_vs_solver_exact"]
        print(f"\n[{cname}] graphs={cdata['n_graphs']} cells={cdata['n_decision_cells']} width={cdata['width_range']}")
        for pol in (
            "heuristic_conf_abstain",
            "dcf25_global_nb_full",
            "dcf26_cav_nb_readout",
            "dcf26_cav_exact_decision",
            "dcf26_patch_join_full",
            "dcf26_patch_join_saw_full",
            "diag_local_fp_unsound",
        ):
            r = sol[pol]
            print(
                f"  {pol:26s}: safe={r['certified_safe']:4d} ({r['certified_safe_rate']:6.4f}) "
                f"esc={r['escalation_rate']:6.4f} dec_err={r['decision_errors']:2d} "
                f"(fs={r['false_safe_decision_rate']:6.4f}, conf={r['confident_wrong_decisions']:2d}) "
                f"max_err={r['max_abs_error']:.4f} regret={r['routed_eu_regret']:.4f}"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
