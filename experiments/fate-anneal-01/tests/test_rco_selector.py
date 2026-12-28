"""Unit tests for RCO (Helcig & Alistarh 2026) manifold primitives, exact DP, and qualification."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src import rco_selector as rco
from src.tasks import multiplication as mult_mod
from src.tasks import replay_retention as rep_mod


def _mini_pool() -> list[dict]:
    items = []
    for i, (x, y) in enumerate([(3, 4), (5, 7), (12, 3), (24, 2), (17, 6), (23, 11), (31, 12), (45, 3)]):
        it = mult_mod.build_example(f"rmp_{i}", 2100001 + i, "train", x, y)
        it["completion_tokens"] = 40 + 5 * (i % 4)
        it["total_tokens"] = it["completion_tokens"] + 30
        items.append(it)
    for j, rep in enumerate(rep_mod.sample_replay_items("train", 2900001, 4)):
        rep["completion_tokens"] = 25 + 5 * (j % 2)
        rep["total_tokens"] = rep["completion_tokens"] + 25
        items.append(rep)
    return items


def test_manifold_retraction_and_tangent_orthogonality() -> None:
    rng = np.random.default_rng(0)
    alpha = rng.normal(0.0, 1.0, size=20)
    costs = rng.uniform(20.0, 300.0, size=20)
    target = 0.43 * float(np.sum(costs))
    a_ret, achieved, _ = rco.retract_block(alpha, costs, target)
    assert abs(achieved - target) < 1e-5
    n = rco.budget_normal(a_ret, costs)
    g = rng.normal(0.0, 1.0, size=20)
    gp, _ = rco.project_tangent(g, n)
    assert abs(float(np.dot(gp, n))) < 1e-9


def test_rco_matches_exact_feasible_tiny() -> None:
    pool = _mini_pool()
    qual = rco.qualify_rco_vs_exact_feasible(pool, sizes=(8, 10, 12), seed=42)
    assert qual["all_feasible"], qual
    assert qual["all_exact_matched"], qual


def test_rco_blocks_non_train_and_unverified() -> None:
    pool = _mini_pool()
    pool[0]["split"] = "test_id"
    try:
        rco.select_rco(pool, target_tokens=240, target_replay_tokens=55)
        raise AssertionError("Should have blocked test_id leak")
    except RuntimeError as exc:
        assert "LEAK BLOCKED" in str(exc)

    pool2 = _mini_pool()
    pool2[0]["verified"] = False
    res = rco.select_rco(pool2, target_tokens=240, target_replay_tokens=55, cfg=rco.RCOConfig(steps=60, restarts=2, min_per_motif=0))
    assert res["n_rejected_unverified"] == 1
    assert pool2[0]["item_id"] not in res["selected_item_ids"]
    assert res["final_feasibility"]["all_verified"] is True


def test_milp_ref_feasible_and_zero_repair() -> None:
    pool = _mini_pool()
    tot = sum(it["completion_tokens"] for it in pool)
    rep = sum(it["completion_tokens"] for it in pool if it["task"] == "replay")
    cfg = rco.RCOConfig(budget_tol_frac=0.10, replay_tol_frac=0.25, min_per_motif=0)
    m = rco.select_milp_linear_ref(pool, target_tokens=int(0.55 * tot), target_replay_tokens=int(0.55 * rep), cfg=cfg)
    assert m["raw_feasibility"]["feasible"] and m["repair_edits"] == 0
