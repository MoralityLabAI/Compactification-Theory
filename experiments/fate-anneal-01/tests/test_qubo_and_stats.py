"""Unit tests for QUBO selector exact qualification, leak blocking, bootstrap, and MAM-02."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src import qubo_selector as qs
from src import stats_and_frontier as sf
from src.tasks import multiplication as mult_mod
from src.tasks import replay_retention as rep_mod


def _make_mini_pool() -> list[dict]:
    items = []
    for i, (x, y) in enumerate([(3, 4), (5, 7), (12, 3), (24, 2), (17, 6), (23, 11), (31, 12), (45, 3), (19, 8), (62, 4)]):
        it = mult_mod.build_example(f"mp_{i}", 2100001 + i, "train", x, y)
        it["completion_tokens"] = 40 + 5 * (i % 5)
        it["total_tokens"] = it["completion_tokens"] + 30
        items.append(it)
    for j, rep in enumerate(rep_mod.sample_replay_items("train", 2900001, 3)):
        rep["completion_tokens"] = 30
        rep["total_tokens"] = 60
        items.append(rep)
    return items


def test_qubo_exact_enumeration_matches_sa() -> None:
    pool = _make_mini_pool()
    qual = qs.qualify_annealer_exact(pool, sizes=(8, 10, 12), seed=777)
    assert qual["all_exact_matched"], f"SA missed exact optimum: {qual}"


def test_qubo_blocks_non_train_leak() -> None:
    pool = _make_mini_pool()
    pool[0]["split"] = "test_ood_band"
    blocked = False
    try:
        qs.select_qubo_sa(pool, target_tokens=200, target_replay_tokens=40)
    except RuntimeError as exc:
        blocked = "LEAK BLOCKED" in str(exc)
    assert blocked, "Selector must block non-train items!"


def test_qubo_rejects_unverified() -> None:
    pool = _make_mini_pool()
    pool[0]["verified"] = False
    res = qs.select_qubo_sa(pool, target_tokens=240, target_replay_tokens=45)
    assert res["n_rejected_unverified"] == 1
    assert pool[0]["item_id"] not in res["selected_item_ids"]
    assert res["final_feasibility"]["all_verified"] is True


def test_uniform_greedy_qubo_run_and_feasibility() -> None:
    pool = _make_mini_pool()
    tot = sum(it["completion_tokens"] for it in pool)
    rep = sum(it["completion_tokens"] for it in pool if it["task"] == "replay")
    cfg = qs.QUBOConfig(budget_tol_frac=0.10, replay_tol_frac=0.35, sa_restarts=6, sa_sweeps=25)
    a = qs.select_uniform_stratified(pool, target_tokens=int(0.55 * tot), target_replay_tokens=int(0.65 * rep), cfg=cfg)
    b = qs.select_greedy_diverse(pool, target_tokens=int(0.55 * tot), target_replay_tokens=int(0.65 * rep), cfg=cfg)
    c = qs.select_qubo_sa(pool, target_tokens=int(0.55 * tot), target_replay_tokens=int(0.65 * rep), cfg=cfg)
    assert a["final_feasibility"]["all_verified"]
    assert b["final_feasibility"]["all_verified"]
    assert c["final_feasibility"]["all_verified"]


def test_bootstrap_mcnemar_and_mam02() -> None:
    # Compensated floor failure example directly from EvalMath MAM-02 doc!
    res = sf.mam02_frontier_check(
        [
            {"name": "x_compensated", "utility": 0.764, "cost": 1.0, "hard_feasible": True, "robustness": {"retention": 0.95, "worst_family": 0.02}},
            {"name": "y_balanced", "utility": 0.720, "cost": 1.0, "hard_feasible": True, "robustness": {"retention": 0.72, "worst_family": 0.72}},
        ],
        floors={"retention": 0.40, "worst_family": 0.40},
    )
    assert res["selected_winner"] == "y_balanced"
    assert set(res["pareto_frontier"]) == {"x_compensated", "y_balanced"}

    # Missing metric returns UNKNOWN, never imputed PASS
    res_miss = sf.mam02_frontier_check(
        [{"name": "z_miss", "utility": 0.9, "cost": 1.0, "hard_feasible": True, "robustness": {"retention": None}}],
        floors={"retention": 0.5},
    )
    assert res_miss["candidates"][0]["verdict"] == "UNKNOWN"
    assert res_miss["selected_winner"] == "HOLD_NO_QUALIFIED_CANDIDATE"

    sa = {f"r{i}": 0.0 for i in range(20)}
    sb = {f"r{i}": 1.0 for i in range(20)}
    boot = sf.paired_root_bootstrap(sa, sb, n_boot=500, seed=1)
    assert boot["delta_b_minus_a"] == 1.0 and boot["p_signflip"] < 0.01
    mc = sf.mcnemar_exact([(1, 1), (1, 0), (0, 1), (0, 0)])
    assert mc["flip_rate"] == 0.5 and mc["p_exact"] == 1.0
