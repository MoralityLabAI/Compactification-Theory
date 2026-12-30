#!/usr/bin/env python3
"""Run matched-budget selector showdown on Aleph-RCO-01 train_pool using DataGoblin's RCO module."""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

DATAGOBLIN_SRC = Path(__file__).resolve().parents[1] / "DataGoblin" / "src"
if str(DATAGOBLIN_SRC) not in sys.path:
    sys.path.insert(0, str(DATAGOBLIN_SRC))

from datagoblin.datasets.rco_selector import (  # noqa: E402
    CandidateItem,
    ObjectiveConfig,
    QUBOConfig,
    RCOConfig,
    build_selection_objective,
    build_similarity_matrix,
    objective_value,
    qualify_rco_exact_feasible,
    select_greedy,
    select_qubo_sa,
    select_rco,
    select_uniform_stratified,
)


def _to_candidate(r: dict[str, Any]) -> CandidateItem:
    mm = r.get("meta", {})
    g = r["game"]
    feats = (
        1.0 if g == "ai_diplomacy" else 0.0,
        1.0 if g == "they_sing" else 0.0,
        1.0 if g == "ai_court" else 0.0,
        float(mm.get("n_locs", 0)) / 6.0,
        float(mm.get("n_support_convoy", 0)) / 4.0,
        1.0 if mm.get("phase_type") == "A" else 0.0,
        1.0 if mm.get("has_comms", False) else 0.0,
        float(mm.get("engine_quality_score", 0.5)),
        float(r["completion_tokens"]) / 250.0,
        float(r["prompt_tokens"]) / 1600.0,
    )
    return CandidateItem(
        item_id=r["item_id"],
        group_id=r["episode_id"],
        stratum=r["stratum"],
        is_replay=bool(r["is_replay"]),
        cost_tokens=int(r["completion_tokens"]),
        value=float(r["value"]),
        verified=bool(r["verified"]),
        split=str(r["split"]),
        text=r["prompt"] + "\n" + r["completion"],
        features=feats,
    )


def main() -> int:
    root = Path(__file__).resolve().parents[1]
    data_dir = root / "data"
    out_dir = root / "artifacts" / "selector"
    out_dir.mkdir(parents=True, exist_ok=True)

    raw_rows = [json.loads(ln) for ln in (data_dir / "train_pool.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
    pool = [_to_candidate(r) for r in raw_rows]

    tot_pool_tok = sum(it.cost_tokens for it in pool)
    rep_pool_tok = sum(it.cost_tokens for it in pool if it.is_replay)
    # 50% supervised completion-token budget (~35.3K tok), 20% replay quota (~7.1K tok — stresses replay constraint!)
    target_tokens = round(0.50 * tot_pool_tok)
    target_replay_tokens = round(0.20 * target_tokens)
    assert target_replay_tokens <= rep_pool_tok

    sim = build_similarity_matrix(pool)
    obj_cfg = ObjectiveConfig(
        alpha_value=2.0,
        eta_minority=0.35,
        beta_same=0.90,
        beta_cross=0.15,
        mu_stratum=0.45,
        min_per_stratum=1,
        budget_tol_frac=0.05,
        replay_tol_frac=0.15,
    )

    qual = qualify_rco_exact_feasible(pool, sizes=(10, 12, 14), seed=20261228)

    sel_a = select_uniform_stratified(
        pool, target_tokens=target_tokens, target_replay_tokens=target_replay_tokens,
        obj_cfg=obj_cfg, seed=20261228, sim_override=sim,
    )
    sel_b = select_greedy(
        pool, target_tokens=target_tokens, target_replay_tokens=target_replay_tokens,
        obj_cfg=obj_cfg, sim_override=sim,
    )
    sel_c = select_qubo_sa(
        pool, target_tokens=target_tokens, target_replay_tokens=target_replay_tokens,
        cfg=QUBOConfig(objective=obj_cfg, rho_replay=0.55, lam_budget=1.60, sa_restarts=16, sa_sweeps=45, seed=20261228),
        selector_name="C_qubo_sa",
        sim_override=sim,
    )
    sel_r = select_rco(
        pool, target_tokens=target_tokens, target_replay_tokens=target_replay_tokens,
        cfg=RCOConfig(objective=obj_cfg, tight_budget_tol_frac=0.01, tight_replay_tol_frac=0.03, steps=240, restarts=6, seed=20261228),
        selector_name="R_rco",
        sim_override=sim,
    )
    sel_rb = select_rco(
        pool, target_tokens=target_tokens, target_replay_tokens=target_replay_tokens,
        cfg=RCOConfig(objective=obj_cfg, tight_budget_tol_frac=None, tight_replay_tol_frac=None, steps=240, restarts=6, seed=20261228),
        selector_name="R_rco_band_ablation",
        sim_override=sim,
    )
    sel_rp = select_rco(
        pool, target_tokens=target_tokens, target_replay_tokens=target_replay_tokens,
        cfg=RCOConfig(objective=obj_cfg, tight_budget_tol_frac=0.01, tight_replay_tol_frac=0.03, steps=240, restarts=6, seed=20261228, pure_manifold=True),
        selector_name="R_rco_pure_ablation",
        sim_override=sim,
    )

    # Apples-to-apples true objective & pairwise Jaccard
    lin, w_full, const, _ = build_selection_objective(pool, target_tokens=target_tokens, target_replay_tokens=target_replay_tokens, cfg=obj_cfg, sim_override=sim)
    id_idx = {it.item_id: i for i, it in enumerate(pool)}
    selectors = {s["selector"]: s for s in (sel_a, sel_b, sel_c, sel_r, sel_rb, sel_rp)}
    true_l = {}
    sets = {}
    for k, s in selectors.items():
        xv = np.zeros(len(pool), dtype=np.int8)
        for iid in s["selected_item_ids"]:
            xv[id_idx[iid]] = 1
        true_l[k] = round(objective_value(lin, w_full, const, xv), 6)
        sets[k] = set(s["selected_item_ids"])
    jacc = {}
    keys = sorted(sets.keys())
    for i in range(len(keys)):
        for j in range(i + 1, len(keys)):
            a, b = keys[i], keys[j]
            jacc[f"{a}__vs__{b}"] = round(len(sets[a] & sets[b]) / max(1, len(sets[a] | sets[b])), 4)

    receipt = {
        "schema": "ALEPH-RCO-01/selector_receipt/v1",
        "pool_tokens_total": tot_pool_tok,
        "pool_tokens_replay": rep_pool_tok,
        "target_tokens": target_tokens,
        "target_replay_tokens": target_replay_tokens,
        "exact_feasible_qualification": qual,
        "true_penalty_free_objective_L": true_l,
        "pairwise_jaccard": jacc,
        "selectors": selectors,
        "test_set_files_opened": [],
    }
    (out_dir / "selector_receipt.json").write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")

    print(json.dumps({
        "target_tokens": target_tokens,
        "target_replay_tokens": target_replay_tokens,
        "exact_qual_all_matched": qual["all_exact_matched"],
        "exact_qual_all_feasible": qual["all_feasible"],
        "true_L": true_l,
        "summary": {
            k: {
                "n": s["final_feasibility"]["n_selected"],
                "tok": s["final_feasibility"]["total_tokens"],
                "tok_err": s["final_feasibility"]["budget_err_frac"],
                "rep": s["final_feasibility"]["replay_tokens"],
                "rep_err": s["final_feasibility"]["replay_err_frac"],
                "raw_feas": s["raw_feasibility"]["feasible"],
                "fin_feas": s["final_feasibility"]["feasible"],
                "edits": s["repair_edits"],
                "rt_s": s["selector_runtime_s"],
                "mean_v": s["final_feasibility"]["mean_value"],
                "strata": s["final_feasibility"]["stratum_counts"],
            }
            for k, s in selectors.items()
        },
        "jaccard": jacc,
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
