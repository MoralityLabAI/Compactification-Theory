#!/usr/bin/env python3
"""DCF-25: Structural Spectral-Regime Exceptional Locus Z audit on DCF-14 / DCF-21 / DCF-24.

Evaluates CHS-01's `(exceptional locus Z, error bound B)` framework head-to-head
against:
  1. Heuristic confidence-abstention baseline (DCF-21 / DCF-24 failure mode),
  2. Width-only threshold rules (`width <= 2`, `width <= 4`, `width <= 8`),
  3. Exact rational unweighted Dobrushin l_inf contraction (`rho_inf < 1`),
  4. Exact integer Collatz-Wielandt non-backtracking spectral contraction
     (`rho(M_NB) < 1`), both spectral-only and readout-gated (`Z = Z_spec ∪ Z_readout`).

Also executes 12 independent adversarial certificate controls verifying that every
tampered, forged, missing-edge, or escape certificate is rejected by the pure-integer
verifier.

Usage:
  python regime_audit.py            # run audit and write deterministic receipt.json
  python regime_audit.py --check    # verify committed receipt.json byte-for-byte
"""
from __future__ import annotations

import argparse
import copy
import gzip
import hashlib
import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parent
RESEARCH = ROOT.parent
for rel in ("dcf14_width_routing", "dcf16_decision_curriculum"):
    p = str(RESEARCH / rel)
    if p not in sys.path:
        sys.path.insert(0, p)

import curriculum16 as C16  # noqa: E402
import fg  # noqa: E402
from gen import make_problem  # noqa: E402

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
import spectral_cert as SC  # noqa: E402

RECEIPT_FILE = ROOT / "receipt.json"
POLICY_ORDER = (
    "always_bp",
    "heuristic_conf_abstain",
    "width_le_2",
    "width_le_4",
    "width_le_8",
    "chs01_rho_inf_raw",
    "chs01_rho_nb_raw",
    "chs01_rho_inf_full",
    "chs01_rho_nb_full",
)


def _r6(x: float | None) -> float | None:
    if x is None:
        return None
    val = round(float(x), 6)
    return 0.0 if val == 0.0 else val


def _evaluate_cell_policy(policy: str, item: dict[str, Any]) -> bool:
    """Return True iff `policy` certifies BP safe on `item` (False => escalate)."""
    if policy == "always_bp":
        return True
    if policy == "heuristic_conf_abstain":
        return item["p_bp"] is not None and fg.decide(item["p_bp"], item["penalty"]) >= 0
    if policy == "width_le_2":
        return item["width"] <= 2
    if policy == "width_le_4":
        return item["width"] <= 4
    if policy == "width_le_8":
        return item["width"] <= 8
    if policy == "chs01_rho_inf_raw":
        return bool(item["safe_rho_inf"])
    if policy == "chs01_rho_nb_raw":
        return bool(item["safe_rho_nb"])
    if policy == "chs01_rho_inf_full":
        return bool(item["safe_rho_inf_cov"])
    if policy == "chs01_rho_nb_full":
        return bool(item["safe_rho_nb_cov"])
    raise ValueError(f"Unknown policy: {policy}")


def summarize_policies(items: list[dict[str, Any]], target_key: str) -> dict[str, Any]:
    """Score every routing/certification policy on a cohort of decision cells."""
    n = len(items)
    out: dict[str, Any] = {}
    for pol in POLICY_ORDER:
        safe_items = [x for x in items if _evaluate_cell_policy(pol, x)]
        n_safe = len(safe_items)
        n_esc = n - n_safe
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

        out[pol] = {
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
            "false_safe_err05_rate": _r6(err_gt_005 / n_safe if n_safe else 0.0),
            "max_abs_error": _r6(max_err),
            "mean_abs_error_certified": _r6(sum_err / n_safe if n_safe else 0.0),
            "routed_mean_eu": _r6(routed_eu_sum / n if n else 0.0),
            "exact_mean_eu": _r6(exact_eu_sum / n if n else 0.0),
            "routed_eu_regret": _r6((exact_eu_sum - routed_eu_sum) / n if n else 0.0),
        }
    return out


def summarize_by_family(graphs: list[dict[str, Any]]) -> dict[str, Any]:
    """Per-family spectral vs width diagnostics on graph-level instances."""
    by_fam: dict[str, list[dict[str, Any]]] = {}
    for g in graphs:
        by_fam.setdefault(g["family"], []).append(g)

    out: dict[str, Any] = {}
    for fam in sorted(by_fam):
        rows = by_fam[fam]
        n = len(rows)
        widths = [r["width"] for r in rows]
        r_inf = [r["rho_inf"] for r in rows]
        r_nb = [r["rho_nb"] for r in rows]
        errs_sol = [abs(r["p_bp"] - r["p_sol"]) for r in rows if r["p_bp"] is not None]
        safe_nb_cov = [r for r in rows if r["safe_rho_nb_cov"]]
        safe_nb_cov_errs = [
            abs(r["p_bp"] - r["p_sol"]) for r in safe_nb_cov if r["p_bp"] is not None
        ]
        out[fam] = {
            "n_graphs": n,
            "width_min": int(min(widths)),
            "width_median": _r6(float(np.median(widths))),
            "width_max": int(max(widths)),
            "rho_inf_min": _r6(min(r_inf)),
            "rho_inf_median": _r6(float(np.median(r_inf))),
            "rho_inf_max": _r6(max(r_inf)),
            "rho_nb_min": _r6(min(r_nb)),
            "rho_nb_median": _r6(float(np.median(r_nb))),
            "rho_nb_max": _r6(max(r_nb)),
            "acyclic_count": sum(1 for r in rows if r["acyclic"]),
            "safe_rho_inf_raw": sum(1 for r in rows if r["safe_rho_inf"]),
            "safe_rho_nb_raw": sum(1 for r in rows if r["safe_rho_nb"]),
            "safe_rho_inf_full": sum(1 for r in rows if r["safe_rho_inf_cov"]),
            "safe_rho_nb_full": sum(1 for r in rows if r["safe_rho_nb_cov"]),
            "max_bp_solver_err": _r6(max(errs_sol) if errs_sol else 0.0),
            "safe_nb_full_max_solver_err": _r6(
                max(safe_nb_cov_errs) if safe_nb_cov_errs else 0.0
            ),
        }
    return out


def load_dcf14_or_dcf21_cohort(
    path: Path,
    penalties: tuple[int, ...] = (4, 9),
    budget_key: str = "bp_B18",
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Load verified DCF-14 test or DCF-21 instances and certify each graph."""
    if path.suffix == ".gz":
        raw = json.loads(gzip.open(path, "rt", encoding="utf-8").read())
    else:
        raw = json.loads(path.read_text(encoding="utf-8"))

    graphs: list[dict[str, Any]] = []
    cells: list[dict[str, Any]] = []
    for rec in raw["records"]:
        if not rec["verified"]:
            continue
        sp = rec["spec"]
        prob = make_problem(
            sp["family"],
            sp["n"],
            sp["seed"],
            sp["noise"],
            sp["query_size"],
            sp["misspec"],
        )
        cert_info = SC.certify_problem(prob)
        # Invariant: unweighted l_inf cert is always subsumed by weighted NB cert (Lean Thm 18/19)
        assert (not cert_info["safe_rho_inf"]) or cert_info["safe_rho_nb"], (
            f"Patch inclusion violated on {sp}"
        )

        bp = rec["methods"].get(budget_key)
        p_bp = bp["p"] if (bp is not None and bp.get("p") is not None) else None
        ve = rec["methods"].get("ve_min_fill")
        p_sol = ve["p"] if (ve is not None and ve.get("p") is not None) else rec["reference"]
        p_ref = rec["reference"]
        width = int(rec["features"]["width_min_fill"])

        g_entry = {
            "family": sp["family"],
            "n": int(sp["n"]),
            "seed": int(sp["seed"]),
            "query_size": int(sp["query_size"]),
            "misspec": bool(sp["misspec"]),
            "width": width,
            "m_nb": cert_info["m"],
            "acyclic": cert_info["acyclic"],
            "q_covered": cert_info["q_covered"],
            "rho_inf": cert_info["rho_inf"],
            "rho_nb": cert_info["rho_nb"],
            "safe_rho_inf": cert_info["safe_rho_inf"],
            "safe_rho_nb": cert_info["safe_rho_nb"],
            "safe_rho_inf_cov": cert_info["safe_rho_inf_cov"],
            "safe_rho_nb_cov": cert_info["safe_rho_nb_cov"],
            "p_bp": p_bp,
            "p_sol": float(p_sol),
            "p_ref": float(p_ref),
        }
        graphs.append(g_entry)
        for pen in penalties:
            cells.append({**g_entry, "penalty": pen})
    return graphs, cells


def load_dcf24_cohort(path: Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Load all 88 verified DCF-24 high-width records and certify each graph."""
    recs = [json.loads(line) for line in gzip.open(path, "rt", encoding="utf-8")]
    graphs: list[dict[str, Any]] = []
    cells: list[dict[str, Any]] = []
    for rec in recs:
        prob = C16.to_problem(rec)
        cert_info = SC.certify_problem(prob)
        assert (not cert_info["safe_rho_inf"]) or cert_info["safe_rho_nb"]

        bp = rec["receipts"]["bp"]
        p_bp = bp["p"] if (bp is not None and bp.get("p") is not None) else None
        ex = [o for o in rec["operators"] if o["exact"] and o.get("p") is not None]
        p_sol = ex[0]["p"] if ex else rec["verification"]["reference_p"]
        p_ref = rec["verification"]["reference_p"]
        pen = int(-rec["decision_rule"]["reward"]["wrong"])
        width = int(rec["candidate_representations"][3]["induced_width"])

        g_entry = {
            "family": rec["family"],
            "n": int(rec["n"]),
            "seed": int(rec["seed"]),
            "query_size": len(rec["problem"]["query"]),
            "misspec": bool(rec["conditions"]["model_misspecified"]),
            "width": width,
            "m_nb": cert_info["m"],
            "acyclic": cert_info["acyclic"],
            "q_covered": cert_info["q_covered"],
            "rho_inf": cert_info["rho_inf"],
            "rho_nb": cert_info["rho_nb"],
            "safe_rho_inf": cert_info["safe_rho_inf"],
            "safe_rho_nb": cert_info["safe_rho_nb"],
            "safe_rho_inf_cov": cert_info["safe_rho_inf_cov"],
            "safe_rho_nb_cov": cert_info["safe_rho_nb_cov"],
            "p_bp": p_bp,
            "p_sol": float(p_sol),
            "p_ref": float(p_ref),
        }
        graphs.append(g_entry)
        cells.append({**g_entry, "penalty": pen})
    return graphs, cells


def build_double_dissociation_cohort() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Deterministic Cohort D: narrow-vs-wide double dissociation & asymmetric separation.

    All 36 instances are verified by exact `fg.variable_elimination` (solver model =
    generating model, zero misspecification, single-variable or factor-covered query):
      1. `narrow_noncontractive_Z` (12 graphs, width 2, rho_nb >= 1):
         Frustrated odd cycles (3/5/7) and strong ferromagnetic multi-cycles mirroring
         Lean Theorems 14-17; width-only rules (`width <= 2/4/8`) certify safe and
         suffer large BP errors / confident mistakes, while `(Z_spec, B)` escalates 100%.
      2. `wide_contractive_U` (12 graphs, width 6-11, rho_nb < 1):
         Wide weakly-coupled dense (n=10,12) and grid (6x6, 7x7) graphs where width-only
         rules (`width <= 4`) escalate 100%, while `(Z_spec, B)` certifies safe with
         exact integer `ContractionCert` witnesses and near-zero BP error.
      3. `asymmetric_nb_only_U` (12 graphs, width 2, rho_inf > 1 yet rho_nb < 1):
         Heterogeneous-coupling cycles & star-plus-weak-loop graphs mirroring Lean
         Theorems 18-19 where unweighted `rho_inf` rejects 100% while weighted
         Collatz-Wielandt `rho(M_NB) < 1` certifies 100%.
    """
    specs: list[tuple[str, int, fg.Problem]] = []

    # 1. Narrow non-contractive Z (12 graphs, induced width = 2, rho_nb > 1)
    # 1a. 6 frustrated diamond (K4 minus e) 2-trees (width = 2, two coupled odd triangles)
    for idx, noise in enumerate([0.01, 0.02, 0.03, 0.04, 0.05, 0.07]):
        # Diamond graph: triangles (0,1,2) and (0,2,3) sharing diagonal (0,2); treewidth = 2!
        # Both triangles frustrated (two agree + one disagree on shared diagonal)
        scopes = [(0, 1), (1, 2), (2, 3), (3, 0), (0, 2), (0,), (1,), (3,)]
        tables = [
            fg.sensor_table(2, "agree", 1, noise),
            fg.sensor_table(2, "agree", 1, noise),
            fg.sensor_table(2, "agree", 1, noise),
            fg.sensor_table(2, "agree", 1, noise),
            fg.sensor_table(2, "agree", 0, noise),  # frustrated shared diagonal
            fg.sensor_table(1, "id", 1, 0.24 + 0.01 * idx),
            fg.sensor_table(1, "id", 0, 0.26 + 0.01 * idx),
            fg.sensor_table(1, "id", 1, 0.28 + 0.01 * idx),
        ]
        prob = fg.Problem(4, scopes, tables, (0,))
        specs.append(("narrow_noncontractive_Z", 25000 + idx, prob))

    # 1b. 6 strong ferromagnetic/frustrated parallel-2-cycles (width = 2, rho_nb > 1)
    for idx, noise in enumerate([0.02, 0.03, 0.04, 0.05, 0.06, 0.08]):
        # Two parallel strong couplings between (0, 1) + (1, 2) + frustrated closing (2, 0)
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
        prob = fg.Problem(3, scopes, tables, (0,))
        specs.append(("narrow_noncontractive_Z", 25010 + idx, prob))

    # 2. Wide contractive U (12 graphs, width >= 6, rho_nb < 1)
    # 2a. 6 wide weakly-coupled dense graphs (n=10, 12, edge prob 0.75, e=0.455..0.47)
    for idx, (n_vars, noise) in enumerate(
        [(10, 0.455), (10, 0.46), (10, 0.465), (12, 0.462), (12, 0.466), (12, 0.47)]
    ):
        rng = np.random.default_rng(25100 + idx)
        scopes = []
        tables = []
        for i in range(n_vars):
            scopes.append((i,))
            tables.append(fg.sensor_table(1, "id", int(rng.integers(2)), 0.15))
        for i in range(n_vars):
            for j in range(i + 1, n_vars):
                if rng.random() < 0.85:
                    scopes.append((i, j))
                    kind = "xor" if (i + j) % 2 == 0 else "agree"
                    tables.append(fg.sensor_table(2, kind, int(rng.integers(2)), noise))
        prob = fg.Problem(n_vars, scopes, tables, (0,))
        specs.append(("wide_contractive_U", 25100 + idx, prob))

    # 2b. 6 wide weakly-coupled 2D grids (6x6 width=6, 7x7 width=7, e=0.38..0.41)
    for idx, (side, noise) in enumerate(
        [(6, 0.38), (6, 0.39), (6, 0.40), (7, 0.385), (7, 0.395), (7, 0.405)]
    ):
        rng = np.random.default_rng(25200 + idx)
        n_vars = side * side
        scopes = []
        tables = []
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
        prob = fg.Problem(n_vars, scopes, tables, (0,))
        specs.append(("wide_contractive_U", 25200 + idx, prob))

    # 3. Asymmetric NB-only separation (12 graphs: rho_inf > 1, rho_nb < 1, mirrors Lean Thm 18/19)
    # 3a. 6 high-degree stars attached to a weak contractive triangle (rho_inf >> 1, rho_nb < 0.7)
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
        # Strong star leaves on node 0 -> huge unweighted row sum rho_inf > 3, zero cycle contribution!
        for leaf in range(3, n_vars):
            scopes.append((0, leaf))
            tables.append(fg.sensor_table(2, "agree", int(rng.integers(2)), 0.05))
        for v in range(n_vars):
            scopes.append((v,))
            tables.append(fg.sensor_table(1, "id", int(rng.integers(2)), 0.18))
        prob = fg.Problem(n_vars, scopes, tables, (0,))
        specs.append(("asymmetric_nb_only_U", 25300 + idx, prob))

    # 3b. 6 heterogeneous-hub graphs: strong bridge edges + weak cycle edges (rho_inf > 1.5, rho_nb < 0.85)
    for idx, (strong_e, weak_e) in enumerate(
        [(0.04, 0.34), (0.05, 0.35), (0.06, 0.36), (0.03, 0.35), (0.04, 0.36), (0.05, 0.37)]
    ):
        rng = np.random.default_rng(25400 + idx)
        # 4-cycle (0-1-2-3-0) with weak couplings + 4 strong pendants on nodes 0 and 2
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
        prob = fg.Problem(n_vars, scopes, tables, (0,))
        specs.append(("asymmetric_nb_only_U", 25400 + idx, prob))

    graphs: list[dict[str, Any]] = []
    cells: list[dict[str, Any]] = []
    for fam, seed, prob in specs:
        comp, variables = fg.query_component(prob)
        order, width = fg.elimination_order(variables, comp.scopes, comp.query, "min_fill")
        p_exact = float(fg.variable_elimination(prob, order=order)["p"])
        bp_res = fg.loopy_bp(prob, max_iters=100, damping=0.5, tol=1e-7)
        p_bp = bp_res["p"]
        cert_info = SC.certify_problem(prob)
        assert (not cert_info["safe_rho_inf"]) or cert_info["safe_rho_nb"]

        g_entry = {
            "family": fam,
            "n": int(prob.n),
            "seed": int(seed),
            "query_size": len(prob.query),
            "misspec": False,
            "width": int(width),
            "m_nb": cert_info["m"],
            "acyclic": cert_info["acyclic"],
            "q_covered": cert_info["q_covered"],
            "rho_inf": cert_info["rho_inf"],
            "rho_nb": cert_info["rho_nb"],
            "safe_rho_inf": cert_info["safe_rho_inf"],
            "safe_rho_nb": cert_info["safe_rho_nb"],
            "safe_rho_inf_cov": cert_info["safe_rho_inf_cov"],
            "safe_rho_nb_cov": cert_info["safe_rho_nb_cov"],
            "p_bp": float(p_bp) if p_bp is not None else None,
            "p_sol": p_exact,
            "p_ref": p_exact,
        }
        graphs.append(g_entry)
        for pen in (4, 9):
            cells.append({**g_entry, "penalty": pen})
    return graphs, cells


def run_adversarial_controls() -> dict[str, Any]:
    """Execute 12 adversarial certificate tampering / escape controls."""
    # Base contractive cyclic graph (weak 3-cycle, rho_nb < 1, covered query)
    base_prob = fg.Problem(
        3,
        [
            (0, 1),
            (1, 2),
            (2, 0),
            (0,),
        ],
        [
            fg.sensor_table(2, "agree", 1, 0.30),
            fg.sensor_table(2, "agree", 1, 0.30),
            fg.sensor_table(2, "agree", 1, 0.30),
            fg.sensor_table(1, "id", 1, 0.15),
        ],
        (0,),
    )
    base_info = SC.certify_problem(base_prob)
    base_cert = base_info["cert_nb"]
    ok_base, reason_base = SC.verify_contraction_certificate(
        base_prob,
        base_cert,
        require_readout_coverage=True,
        delta_int=100,
        claimed_bound_int=SC.compute_aposteriori_bound_int(
            base_cert["num"], base_cert["den"], 100, max(base_cert["w"])
        ),
    )
    assert ok_base and reason_base == "VALID", f"Base cert unexpectedly failed: {reason_base}"

    # Uncovered multi-variable chain query (rho_nb = 0, q_covered = False)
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
    uncovered_cert = SC.certify_problem(uncovered_prob)["cert_nb"]

    # Frustrated odd 3-cycle in Z (rho_nb = 1.0, mirrors Lean Thm 14-15)
    frust_prob = fg.Problem(
        3,
        [(0, 1), (1, 2), (2, 0)],
        [
            fg.sensor_table(2, "agree", 1, 0.0),
            fg.sensor_table(2, "agree", 1, 0.0),
            fg.sensor_table(2, "agree", 0, 0.0),
        ],
        (0,),
    )
    frust_info = SC.certify_problem(frust_prob)

    # Ferromagnetic saturated 2-cycle in Z (parallel strong edges, rho_nb > 1, mirrors Lean Thm 16-17)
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
    ferro_info = SC.certify_problem(ferro_prob)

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

    # 1. Forged contraction bound (num lowered below tight weighted row ratio)
    c1 = copy.deepcopy(base_cert)
    c1["num"] = max(0, c1["num"] - 1)
    ok, rsn = SC.verify_contraction_certificate(base_prob, c1)
    record("01_forged_contraction_bound", ok, rsn, "row_contraction_violated")

    # 2. Non-contractive num >= den
    c2 = copy.deepcopy(base_cert)
    c2["num"] = c2["den"]
    ok, rsn = SC.verify_contraction_certificate(base_prob, c2)
    record("02_non_contractive_num_ge_den", ok, rsn, "invalid_contraction_num")

    # 3. Zero gauge weight (violates hw_pos: w_i > 0)
    c3 = copy.deepcopy(base_cert)
    c3["w"][0] = 0
    ok, rsn = SC.verify_contraction_certificate(base_prob, c3)
    record("03_zero_gauge_weight", ok, rsn, "non_positive_weight")

    # 4. Negative gauge weight
    c4 = copy.deepcopy(base_cert)
    c4["w"][1] = -5
    ok, rsn = SC.verify_contraction_certificate(base_prob, c4)
    record("04_negative_gauge_weight", ok, rsn, "non_positive_weight")

    # 5. Tampered gauge weight breaking a row-sum inequality
    c5 = copy.deepcopy(base_cert)
    c5["w"][0] = max(1, c5["w"][0] // 4)
    ok, rsn = SC.verify_contraction_certificate(base_prob, c5)
    record("05_tampered_row_sum_witness_weight", ok, rsn, "row_contraction_violated")

    # 6. Missing non-backtracking edge in cert.rows_int
    c6 = copy.deepcopy(base_cert)
    for row in c6["rows_int"]:
        if row:
            row.pop(0)
            break
    ok, rsn = SC.verify_contraction_certificate(base_prob, c6)
    record("06_missing_nb_edge_in_matrix", ok, rsn, "missing_nb_edge")

    # 7. Understated coupling entry (M[e, e'] lowered by 1 below ceil(L * den))
    c7 = copy.deepcopy(base_cert)
    for row in c7["rows_int"]:
        if row:
            col, val = row[0]
            row[0] = (col, val - 1)
            break
    ok, rsn = SC.verify_contraction_certificate(base_prob, c7)
    record("07_understated_coupling_entry", ok, rsn, "understated_coupling")

    # 8. Truncated edge dimension
    c8 = copy.deepcopy(base_cert)
    c8["m"] = base_cert["m"] - 1
    c8["w"] = c8["w"][:-1]
    c8["edges"] = c8["edges"][:-1]
    c8["rows_int"] = c8["rows_int"][:-1]
    ok, rsn = SC.verify_contraction_certificate(base_prob, c8)
    record("08_truncated_edge_dimension", ok, rsn, "dimension_mismatch")

    # 9. Non-positive denominator (den = 0)
    c9 = copy.deepcopy(base_cert)
    c9["den"] = 0
    ok, rsn = SC.verify_contraction_certificate(base_prob, c9)
    record("09_non_positive_denominator", ok, rsn, "invalid_denominator")

    # 10. Forged readout coverage flag on uncovered cross-block parity query
    c10 = copy.deepcopy(uncovered_cert)
    c10["q_covered"] = True
    ok, rsn = SC.verify_contraction_certificate(
        uncovered_prob, c10, require_readout_coverage=True
    )
    record("10_forged_readout_coverage_claim", ok, rsn, "readout_uncovered")

    # 11. Forged a posteriori Banach error bound B (strictly below Lean Thm 5 requirement)
    exact_b = SC.compute_aposteriori_bound_int(
        base_cert["num"], base_cert["den"], 100, max(base_cert["w"])
    )
    ok, rsn = SC.verify_contraction_certificate(
        base_prob,
        base_cert,
        require_readout_coverage=True,
        delta_int=100,
        claimed_bound_int=exact_b - 1,
    )
    record("11_forged_aposteriori_error_bound", ok, rsn, "forged_aposteriori_bound")

    # 12. Frustrated odd 3-cycle & ferromagnetic 2-cycle escape witnesses in Z
    c12_frust = copy.deepcopy(frust_info["cert_nb"])
    c12_frust["num"] = SC.CERT_DEN - 1
    c12_frust["w"] = [1] * c12_frust["m"]
    ok_f, rsn_f = SC.verify_contraction_certificate(frust_prob, c12_frust)
    c12_ferro = copy.deepcopy(ferro_info["cert_nb"])
    c12_ferro["num"] = SC.CERT_DEN - 1
    c12_ferro["w"] = [1] * c12_ferro["m"]
    ok_m, rsn_m = SC.verify_contraction_certificate(ferro_prob, c12_ferro)
    both_rejected = (
        (not frust_info["safe_rho_nb"])
        and (not ferro_info["safe_rho_nb"])
        and (not ok_f)
        and (not ok_m)
        and rsn_f.startswith("row_contraction_violated")
        and rsn_m.startswith("row_contraction_violated")
    )
    controls.append(
        {
            "name": "12_escape_witnesses_frustrated_and_ferromagnetic_in_Z",
            "rejected": both_rejected,
            "verifier_ok": bool(ok_f or ok_m),
            "reason": f"frust={rsn_f}; ferro={rsn_m}",
            "expected_prefix": "row_contraction_violated",
            "frustrated_rho_nb": _r6(frust_info["rho_nb"]),
            "ferromagnetic_rho_nb": _r6(ferro_info["rho_nb"]),
        }
    )

    return {
        "total_controls": len(controls),
        "all_rejected": all(c["rejected"] for c in controls),
        "base_valid_cert_passed": bool(ok_base),
        "controls": controls,
    }


def build_receipt() -> dict[str, Any]:
    """Run the full deterministic DCF-25 empirical and adversarial audit."""
    p14 = RESEARCH / "dcf14_width_routing" / "receipt14_test.json"
    p21 = RESEARCH / "dcf21_escalation_generalization" / "receipt21.json.gz"
    p24 = RESEARCH / "dcf24_high_width" / "records24.jsonl.gz"

    g14, c14 = load_dcf14_or_dcf21_cohort(p14)
    g21, c21 = load_dcf14_or_dcf21_cohort(p21)
    g24, c24 = load_dcf24_cohort(p24)
    gd, cd = build_double_dissociation_cohort()

    # Pooled real DCF cohort (DCF-14 test + DCF-21 + DCF-24)
    g_real = g14 + g21 + g24
    c_real = c14 + c21 + c24

    def pack_cohort(
        name: str,
        source: str,
        graphs: list[dict[str, Any]],
        cells: list[dict[str, Any]],
    ) -> dict[str, Any]:
        inf_raw = sum(1 for g in graphs if g["safe_rho_inf"])
        nb_raw = sum(1 for g in graphs if g["safe_rho_nb"])
        inf_full = sum(1 for g in graphs if g["safe_rho_inf_cov"])
        nb_full = sum(1 for g in graphs if g["safe_rho_nb_cov"])
        return {
            "name": name,
            "source": source,
            "n_graphs": len(graphs),
            "n_decision_cells": len(cells),
            "width_range": [
                int(min(g["width"] for g in graphs)),
                int(max(g["width"] for g in graphs)),
            ],
            "conservatism_comparison": {
                "safe_rho_inf_raw": inf_raw,
                "safe_rho_nb_raw": nb_raw,
                "nb_over_inf_raw_ratio": _r6(nb_raw / inf_raw) if inf_raw else None,
                "safe_rho_inf_full": inf_full,
                "safe_rho_nb_full": nb_full,
                "nb_over_inf_full_ratio": _r6(nb_full / inf_full) if inf_full else None,
                "unweighted_subset_of_nb_invariant": all(
                    (not g["safe_rho_inf"]) or g["safe_rho_nb"] for g in graphs
                ),
            },
            "policies_vs_solver_exact": summarize_policies(cells, "p_sol"),
            "policies_vs_generating_ref": summarize_policies(cells, "p_ref"),
            "by_family": summarize_by_family(graphs),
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
            "Cohort D controlled narrow-vs-wide & asymmetric phase-boundary suite",
            "deterministic_generator(dcf25_regime_audit)",
            gd,
            cd,
        ),
    }

    adv = run_adversarial_controls()

    # Key acceptance invariants
    pooled_sol = cohorts["pooled_real_dcf"]["policies_vs_solver_exact"]
    d_sol = cohorts["cohort_d_double_dissociation"]["policies_vs_solver_exact"]
    d_fam = cohorts["cohort_d_double_dissociation"]["by_family"]
    gates = {
        "G1_zero_false_safe_pooled_real_solver": (
            pooled_sol["chs01_rho_nb_full"]["decision_errors"] == 0
            and pooled_sol["chs01_rho_inf_full"]["decision_errors"] == 0
        ),
        "G2_nb_strictly_less_conservative_than_linf": (
            cohorts["pooled_real_dcf"]["conservatism_comparison"]["safe_rho_nb_full"]
            > cohorts["pooled_real_dcf"]["conservatism_comparison"]["safe_rho_inf_full"]
            and cohorts["pooled_real_dcf"]["conservatism_comparison"]["safe_rho_nb_raw"]
            > cohorts["pooled_real_dcf"]["conservatism_comparison"]["safe_rho_inf_raw"]
        ),
        "G3_beats_heuristic_and_width_false_safe_on_real": (
            pooled_sol["chs01_rho_nb_full"]["decision_errors"]
            < pooled_sol["heuristic_conf_abstain"]["decision_errors"]
            and pooled_sol["chs01_rho_nb_full"]["decision_errors"]
            < pooled_sol["width_le_4"]["decision_errors"]
        ),
        "G4_double_dissociation_verified": (
            d_fam["narrow_noncontractive_Z"]["safe_rho_nb_full"] == 0
            and d_fam["wide_contractive_U"]["safe_rho_nb_full"] == 12
            and d_fam["asymmetric_nb_only_U"]["safe_rho_inf_full"] == 0
            and d_fam["asymmetric_nb_only_U"]["safe_rho_nb_full"] == 12
            and d_sol["chs01_rho_nb_full"]["decision_errors"] == 0
        ),
        "G5_all_adversarial_controls_rejected": (
            adv["total_controls"] >= 8 and adv["all_rejected"]
        ),
    }

    input_digests = {
        "dcf14_test_sha256": hashlib.sha256(p14.read_bytes()).hexdigest(),
        "dcf21_receipt_sha256": hashlib.sha256(p21.read_bytes()).hexdigest(),
        "dcf24_records_sha256": hashlib.sha256(p24.read_bytes()).hexdigest(),
    }

    return {
        "schema": "dcf25.spectral_regime_audit.v1",
        "status": "PASS" if all(gates.values()) else "FAIL",
        "cert_den": SC.CERT_DEN,
        "input_digests": input_digests,
        "gates": gates,
        "cohorts": cohorts,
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
            print("FAIL: receipt.json drifted from deterministic regime_audit.py output", file=sys.stderr)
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
            "width_le_4",
            "chs01_rho_inf_full",
            "chs01_rho_nb_full",
        ):
            r = sol[pol]
            print(
                f"  {pol:24s}: safe={r['certified_safe']:3d} ({r['certified_safe_rate']:6.4f}) "
                f"esc={r['escalation_rate']:6.4f} dec_err={r['decision_errors']:2d} "
                f"(fs={r['false_safe_decision_rate']:6.4f}, conf={r['confident_wrong_decisions']:2d}) "
                f"max_err={r['max_abs_error']:.4f}"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
