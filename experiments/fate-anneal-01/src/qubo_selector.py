#!/usr/bin/env python3
"""Binary QUBO Instance Selection via Classical Simulated Annealing (BCos-extended).

Adapts Pasin, Cunha, Gonçalves & Ferro (IIR 2024, 'A Quantum Annealing-Based Instance
Selection Approach for Transformer Fine-Tuning', Eqs. 1-3) for compositional reasoning
supervision under matched supervised-token budgets and replay quotas.

Given candidate pool P (STRICTLY train_pool ONLY — zero test-set information enters!):
  - x_i in {0, 1}: include candidate i in selected adapter training subset S
  - c_i > 0: supervised completion token count (measured with exact Qwen3.5 tokenizer)
  - v_i in [0, 1]: independently verified instructional value (strictly parent-agnostic
    & test-free: structural reasoning density, non-trivial carry/tie/deduction/CSP steps,
    oracle-verification gate = hard requirement!)
  - S_{ij} = cos(e_i, e_j): cosine similarity over structural DAG features + TF-IDF lexical n-grams
  - m(i): task:motif stratum; is_replay(i): replay/retention slice indicator

Binary QUBO objective (minimize E(x) = x^T Q x + const):
  E(x) = -alpha * sum_i v_i x_i
         - eta   * sum_i (1 - |P[m(i)]| / |P|) x_i         # BCos eq. (2c) minority-motif boost
         + beta  * sum_{i<j, m(i)=m(j)} S_{ij} x_i x_j      # BCos eq. (2a) penalize within-motif redundancy
         - beta_x* sum_{i<j, m(i)!=m(j)} S_{ij} x_i x_j     # BCos eq. (2b) reward cross-motif boundary diversity
         + mu    * sum_m (sum_{i in m} x_i - q_m)^2         # motif coverage quota
         + rho   * (sum_{i in R} c_i x_i - B_R)^2           # replay-token quota
         + lam   * (sum_i c_i x_i - B)^2                    # matched supervised-token budget

All token terms inside Q are scaled by `1 / mean(c)` so penalties are well-conditioned;
post-solve feasibility verification is ALWAYS computed in exact raw tokenizer tokens!

Selectors exposed:
  - A_uniform:     stratified uniform verified selection (matched budget + replay quota)
  - B_greedy:      greedy relevance-minus-redundancy per token (matched budget + replay quota)
  - C_qubo_sa:     full binary QUBO solved with classical SA (+ 2-opt swap polish)
  - C_qubo_batch:  IIR2024 batch-decomposed QUBO SA ablation (batch size B=80)
  - D_bcos_only:   pure IIR2024 BCos ablation (no structural value or motif coverage term)

Qualification:
  - Exact brute-force enumeration on tiny instances (N in {10, 12, 14, 16}, vectorized 2^N!)
    measuring energy gap to global optimum, optimal-hit rate, feasibility rate, and runtime.
  - Strictly deterministic seeds, complete cost receipts (wall time, candidates evaluated,
    rejected examples, raw vs repaired feasibility).
"""
from __future__ import annotations

import hashlib
import json
import math
import random
import time
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize


@dataclass(frozen=True)
class QUBOConfig:
    alpha_value: float = 2.0
    eta_minority: float = 0.35
    beta_same: float = 0.90
    beta_cross: float = 0.15
    mu_motif: float = 0.45
    rho_replay: float = 0.55
    lam_budget: float = 1.60
    budget_tol_frac: float = 0.05
    replay_tol_frac: float = 0.15
    min_per_motif: int = 1
    sa_restarts: int = 16
    sa_sweeps: int = 45
    sa_t_init: float = 3.0
    sa_t_final: float = 0.005
    seed: int = 20261227
    mode: str = "full"  # "full" or "bcos_only"


def _pool_sha256(pool: list[dict[str, Any]]) -> str:
    h = hashlib.sha256()
    for iid in sorted(it["item_id"] for it in pool):
        h.update((iid + "\n").encode("utf-8"))
    return h.hexdigest()


def compute_independent_instructional_value(item: dict[str, Any]) -> float:
    """Independently verified, parent-agnostic, test-free instructional value v_i in [0, 1].

    Hard gate: unverified items receive 0.0 (and are rejected before QUBO construction).
    Rewards non-trivial compositional structure (depth, branching/parallelism, task-specific
    rule diversity: carries, tie-breaks, relational clues, backtracking/UNSAT witnesses).
    """
    if not item.get("verified", False):
        return 0.0
    gm = item["graph_metrics"]
    t = item["task"]
    mm = item.get("motif_meta", {})
    depth_s = min(1.0, gm["depth"] / 12.0)
    width_s = min(1.0, gm["topo_width"] / 10.0)
    par_s = min(1.0, gm["avg_parallelism"] / 4.0)
    branch_s = min(1.0, gm["branching_max"] / 4.0)
    base = 0.35 * depth_s + 0.20 * width_s + 0.15 * par_s + 0.10 * branch_s
    bonus = 0.0
    if t == "multiplication":
        bonus = min(0.20, 0.05 * float(mm.get("total_carries", 0)))
    elif t == "dynamic_programming":
        bonus = 0.15 if mm.get("has_tie") else (0.10 if mm.get("motif") == "mixed_standard" else 0.05)
    elif t == "einstein":
        bonus = min(0.20, 0.04 * len(mm.get("clue_kinds", [])))
    elif t == "stagecraft":
        bonus = 0.10 + (0.08 if mm.get("ambiguity") == "unsat" else 0.03) + 0.02 * float(mm.get("W", 1))
    elif t == "replay":
        bonus = 0.12 if mm.get("kind") == "redacted" else 0.08
    return round(min(1.0, max(0.05, base + bonus)), 6)


def build_feature_similarity_matrix(pool: list[dict[str, Any]]) -> np.ndarray:
    """Compute cosine similarity matrix S in [0, 1]^{N x N} blending graph + TF-IDF features."""
    texts = [it["prompt"] + "\n" + it["completion"] for it in pool]
    vec = TfidfVectorizer(ngram_range=(1, 2), max_features=2048, sublinear_tf=True, token_pattern=r"(?u)\b\w+\b")
    X_txt = normalize(vec.fit_transform(texts), norm="l2").toarray().astype(np.float64)

    feats = []
    for it in pool:
        gm = it["graph_metrics"]
        t = it["task"]
        feats.append([
            gm["depth"] / 12.0,
            gm["topo_width"] / 10.0,
            gm["branching_max"] / 4.0,
            gm["avg_parallelism"] / 4.0,
            gm["num_nodes"] / 30.0,
            gm["num_edges"] / 40.0,
            float(it.get("completion_tokens", 100)) / 300.0,
            1.0 if t == "multiplication" else 0.0,
            1.0 if t == "dynamic_programming" else 0.0,
            1.0 if t == "einstein" else 0.0,
            1.0 if t == "stagecraft" else 0.0,
            1.0 if t == "replay" else 0.0,
        ])
    X_str = normalize(np.asarray(feats, dtype=np.float64), norm="l2")
    S = 0.55 * (X_txt @ X_txt.T) + 0.45 * (X_str @ X_str.T)
    S = np.clip(S, 0.0, 1.0)
    np.fill_diagonal(S, 0.0)
    return S


def _filter_verified_candidates(pool: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], int]:
    """Enforce verified-only hard gate and forbid any non-train split entry."""
    valid: list[dict[str, Any]] = []
    rejected = 0
    for it in pool:
        if it.get("split") != "train":
            raise RuntimeError(f"TEST/NON-TRAIN LEAK BLOCKED in selector: {it.get('item_id')} split={it.get('split')!r}")
        if not it.get("verified", False):
            rejected += 1
            continue
        valid.append(it)
    return valid, rejected


def build_qubo_matrix(
    pool: list[dict[str, Any]],
    *,
    target_tokens: int,
    target_replay_tokens: int,
    cfg: QUBOConfig,
    S_override: np.ndarray | None = None,
    v_override: np.ndarray | None = None,
) -> tuple[np.ndarray, float, dict[str, Any]]:
    """Construct symmetric Q (stored upper-triangular-friendly as symmetric with diag on diag) and constant offset.

    Energy: E(x) = x^T Q x + const  for x in {0, 1}^N.
    Using symmetric matrix: diag Q[i,i] collects linear + diagonal quadratic terms;
    off-diagonal Q[i,j] = Q[j,i] = 0.5 * coeff_{ij} so x^T Q x = sum_i Q[i,i] x_i + sum_{i<j} (2 Q[i,j]) x_i x_j.
    """
    n = len(pool)
    assert n > 0
    c_raw = np.asarray([float(it["completion_tokens"]) for it in pool], dtype=np.float64)
    c_mean = float(np.mean(c_raw))
    c_norm = c_raw / max(1.0, c_mean)
    B_norm = float(target_tokens) / max(1.0, c_mean)
    B_rep_norm = float(target_replay_tokens) / max(1.0, c_mean)

    S = build_feature_similarity_matrix(pool) if S_override is None else S_override
    v = np.asarray([compute_independent_instructional_value(it) for it in pool], dtype=np.float64) if v_override is None else v_override
    motifs = [f"{it['task']}:{it['motif']}" for it in pool]
    motif_counts = Counter(motifs)
    is_replay = np.asarray([1.0 if it["task"] == "replay" else 0.0 for it in pool], dtype=np.float64)

    # Compute motif target counts proportional to pool share of non-replay budget (min 1 per motif if feasible)
    total_non_rep_tok = float(np.sum(c_raw[is_replay == 0]))
    frac_non_rep = min(1.0, max(0.0, (target_tokens - target_replay_tokens) / max(1.0, total_non_rep_tok)))
    q_motif: dict[str, float] = {}
    for m, cnt in motif_counts.items():
        if m.startswith("replay:"):
            q_motif[m] = max(1.0, round(cnt * (target_replay_tokens / max(1.0, float(np.sum(c_raw[is_replay == 1]))))))
        else:
            q_motif[m] = max(float(cfg.min_per_motif), round(cnt * frac_non_rep))

    Q = np.zeros((n, n), dtype=np.float64)
    const = 0.0

    # 1. Linear relevance & BCos Eq. (2c) minority-motif balancing
    if cfg.mode == "bcos_only":
        for i in range(n):
            minority_w = 1.0 - (motif_counts[motifs[i]] / float(n))
            Q[i, i] -= cfg.eta_minority * minority_w
    else:
        for i in range(n):
            minority_w = 1.0 - (motif_counts[motifs[i]] / float(n))
            Q[i, i] -= cfg.alpha_value * v[i] + cfg.eta_minority * minority_w

    # 2. Pairwise BCos Eq. (2a) redundancy & Eq. (2b) cross-motif boundary diversity
    for i in range(n):
        mi = motifs[i]
        for j in range(i + 1, n):
            sij = float(S[i, j])
            if sij <= 1e-12:
                continue
            if motifs[j] == mi:
                w = cfg.beta_same * sij
            else:
                w = -cfg.beta_cross * sij
            Q[i, j] += 0.5 * w
            Q[j, i] += 0.5 * w

    # 3. Motif coverage quadratic penalties (omitted in pure BCos ablation!)
    if cfg.mode != "bcos_only" and cfg.mu_motif > 0:
        by_m: dict[str, list[int]] = defaultdict(list)
        for i, m in enumerate(motifs):
            by_m[m].append(i)
        for m, idxs in by_m.items():
            qm = q_motif[m]
            const += cfg.mu_motif * (qm ** 2)
            for i in idxs:
                Q[i, i] += cfg.mu_motif * (1.0 - 2.0 * qm)
            for a in range(len(idxs)):
                ia = idxs[a]
                for b in range(a + 1, len(idxs)):
                    ib = idxs[b]
                    Q[ia, ib] += cfg.mu_motif
                    Q[ib, ia] += cfg.mu_motif

    # 4. Replay-token quota quadratic penalty
    if cfg.rho_replay > 0 and np.any(is_replay > 0):
        const += cfg.rho_replay * (B_rep_norm ** 2)
        rep_idxs = np.where(is_replay > 0)[0]
        for i in rep_idxs:
            Q[i, i] += cfg.rho_replay * (c_norm[i] ** 2 - 2.0 * B_rep_norm * c_norm[i])
        for a in range(len(rep_idxs)):
            ia = int(rep_idxs[a])
            for b in range(a + 1, len(rep_idxs)):
                ib = int(rep_idxs[b])
                w = cfg.rho_replay * c_norm[ia] * c_norm[ib]
                Q[ia, ib] += w
                Q[ib, ia] += w

    # 5. Global matched supervised-token budget quadratic penalty (IIR2024 Eq. 3 generalized to weighted tokens!)
    if cfg.lam_budget > 0:
        const += cfg.lam_budget * (B_norm ** 2)
        Q += cfg.lam_budget * np.outer(c_norm, c_norm)
        # Note: outer(c, c) puts c_i^2 on diag and c_i*c_j on both (i,j) and (j,i), exact!
        Q[np.arange(n), np.arange(n)] -= 2.0 * cfg.lam_budget * B_norm * c_norm

    meta = {
        "n_candidates": n,
        "c_mean_tokens": round(c_mean, 3),
        "target_tokens": int(target_tokens),
        "target_replay_tokens": int(target_replay_tokens),
        "n_motifs": len(motif_counts),
        "q_motif_targets": q_motif,
        "const_offset": float(const),
    }
    return Q, float(const), meta


def qubo_energy(Q: np.ndarray, const: float, x: np.ndarray) -> float:
    xf = x.astype(np.float64, copy=False)
    return float(xf @ Q @ xf + const)


def check_feasibility(
    pool: list[dict[str, Any]],
    selected_idx: list[int],
    *,
    target_tokens: int,
    target_replay_tokens: int,
    cfg: QUBOConfig,
) -> dict[str, Any]:
    sel = [pool[i] for i in selected_idx]
    tot_tok = sum(int(it["completion_tokens"]) for it in sel)
    rep_tok = sum(int(it["completion_tokens"]) for it in sel if it["task"] == "replay")
    all_verified = all(bool(it.get("verified", False)) for it in sel)
    all_train = all(it.get("split") == "train" for it in sel)
    tok_err_frac = abs(tot_tok - target_tokens) / max(1.0, float(target_tokens))
    rep_err_frac = abs(rep_tok - target_replay_tokens) / max(1.0, float(target_replay_tokens)) if target_replay_tokens > 0 else 0.0
    pool_motifs = {f"{it['task']}:{it['motif']}" for it in pool}
    sel_motif_counts = Counter(f"{it['task']}:{it['motif']}" for it in sel)
    missing_motifs = sorted(m for m in pool_motifs if sel_motif_counts[m] < cfg.min_per_motif)
    budget_ok = tok_err_frac <= cfg.budget_tol_frac
    replay_ok = rep_err_frac <= cfg.replay_tol_frac
    motif_ok = len(missing_motifs) == 0
    feasible = all_verified and all_train and budget_ok and replay_ok and motif_ok
    return {
        "feasible": feasible,
        "all_verified": all_verified,
        "all_train": all_train,
        "budget_ok": budget_ok,
        "replay_ok": replay_ok,
        "motif_ok": motif_ok,
        "n_selected": len(sel),
        "total_completion_tokens": tot_tok,
        "total_prompt_plus_comp_tokens": sum(int(it["total_tokens"]) for it in sel),
        "replay_completion_tokens": rep_tok,
        "budget_err_frac": round(tok_err_frac, 5),
        "replay_err_frac": round(rep_err_frac, 5),
        "motif_coverage_frac": round((len(pool_motifs) - len(missing_motifs)) / max(1, len(pool_motifs)), 4),
        "missing_motifs": missing_motifs,
        "motif_counts": dict(sorted(sel_motif_counts.items())),
        "task_counts": dict(sorted(Counter(it["task"] for it in sel).items())),
        "mean_instructional_value": round(
            float(np.mean([compute_independent_instructional_value(it) for it in sel])) if sel else 0.0, 5
        ),
    }


def solve_qubo_exact_enumeration(Q: np.ndarray, const: float, *, max_n: int = 18) -> dict[str, Any]:
    """Vectorized exact brute-force global optimum solver for tiny qualification instances (N <= 18)."""
    n = Q.shape[0]
    if n > max_n:
        raise ValueError(f"Exact enumeration limited to N<={max_n}, got {n}")
    t0 = time.perf_counter()
    diag = np.diag(Q)
    Q_off = Q.copy()
    np.fill_diagonal(Q_off, 0.0)
    total_states = 1 << n
    best_e = float("inf")
    best_x: np.ndarray | None = None
    chunk = 1 << min(n, 14)
    shifts = np.arange(n, dtype=np.uint32)
    for start in range(0, total_states, chunk):
        end = min(total_states, start + chunk)
        ints = np.arange(start, end, dtype=np.uint32)[:, None]
        X = ((ints >> shifts) & 1).astype(np.float64)  # [C, n]
        # E = X @ diag + sum_j (X @ Q_off)_j * X_j + const
        energies = X @ diag + np.sum((X @ Q_off) * X, axis=1) + const
        idx = int(np.argmin(energies))
        if float(energies[idx]) < best_e:
            best_e = float(energies[idx])
            best_x = X[idx].astype(np.int8)
    assert best_x is not None
    return {
        "best_x": best_x,
        "best_energy": best_e,
        "states_evaluated": total_states,
        "runtime_s": round(time.perf_counter() - t0, 5),
    }


def solve_qubo_sa(
    Q: np.ndarray,
    const: float,
    *,
    restarts: int = 12,
    sweeps: int = 40,
    t_init: float = 3.0,
    t_final: float = 0.005,
    seed: int = 20261227,
    init_frac: float = 0.5,
) -> dict[str, Any]:
    """Fast classical Simulated Annealing with incremental delta-E + greedy 1-opt/2-opt polish."""
    t0 = time.perf_counter()
    n = Q.shape[0]
    rng = np.random.default_rng(seed)
    diag = np.diag(Q).copy()
    Q_sym = Q + Q.T
    np.fill_diagonal(Q_sym, 0.0)
    # Note: flipping x_i (0->1: s=+1; 1->0: s=-1) changes E by:
    #   dE_i = s * (diag[i] + sum_{j!=i} Q_sym[i, j] * x_j)
    # Check: E(x) = sum_i Q_ii x_i + sum_{i<j} 2 Q_ij x_i x_j.
    # For symmetric Q, Q_sym[i,j] = 2 Q_ij. Exact!
    best_e = float("inf")
    best_x = np.zeros(n, dtype=np.int8)
    restart_energies: list[float] = []
    n_flips_eval = 0

    for r in range(restarts):
        x = (rng.random(n) < init_frac).astype(np.int8)
        # h_i = diag[i] + sum_{j!=i} Q_sym[i,j] x_j
        h = diag + Q_sym @ x.astype(np.float64)
        cur_e = qubo_energy(Q, const, x)
        local_best_e = cur_e
        local_best_x = x.copy()

        total_steps = sweeps * n
        ratio = (t_final / max(1e-9, t_init)) ** (1.0 / max(1, sweeps - 1)) if sweeps > 1 else 1.0
        temp = t_init
        for sw in range(sweeps):
            order = rng.permutation(n)
            for idx in order:
                i = int(idx)
                s = 1.0 if x[i] == 0 else -1.0
                dE = s * h[i]
                n_flips_eval += 1
                if dE <= 0.0 or rng.random() < math.exp(-dE / max(1e-12, temp)):
                    x[i] ^= 1
                    cur_e += dE
                    h += s * Q_sym[i]
                    if cur_e < local_best_e:
                        local_best_e = cur_e
                        local_best_x = x.copy()
            temp *= ratio

        # Greedy 1-opt descent polish
        x = local_best_x
        h = diag + Q_sym @ x.astype(np.float64)
        cur_e = qubo_energy(Q, const, x)
        improved = True
        while improved:
            improved = False
            s_vec = 1.0 - 2.0 * x.astype(np.float64)
            dEs = s_vec * h
            j = int(np.argmin(dEs))
            if dEs[j] < -1e-12:
                s = s_vec[j]
                x[j] ^= 1
                cur_e += float(dEs[j])
                h += s * Q_sym[j]
                n_flips_eval += n
                improved = True

        # Exact 2-opt swap polish (1->0 and 0->1 pair) for tight budget constraints!
        for _ in range(min(40, n)):
            ones = np.where(x == 1)[0]
            zeros = np.where(x == 0)[0]
            if len(ones) == 0 or len(zeros) == 0:
                break
            # Exact swap deltaE(out i, in j) = -h[i] + h[j] - Q_sym[i, j]
            sub_Q = Q_sym[np.ix_(ones, zeros)]
            dE_mat = (-h[ones])[:, None] + h[zeros][None, :] - sub_Q
            flat = int(np.argmin(dE_mat))
            oi, zj = divmod(flat, len(zeros))
            dE_best = float(dE_mat[oi, zj])
            n_flips_eval += len(ones) * len(zeros)
            if dE_best < -1e-12:
                i_out = int(ones[oi])
                j_in = int(zeros[zj])
                x[i_out] = 0
                h -= Q_sym[i_out]
                x[j_in] = 1
                h += Q_sym[j_in]
                cur_e += dE_best
            else:
                break

        cur_e = qubo_energy(Q, const, x)
        restart_energies.append(cur_e)
        if cur_e < best_e:
            best_e = cur_e
            best_x = x.copy()

    return {
        "best_x": best_x,
        "best_energy": best_e,
        "restart_energies": [round(e, 6) for e in restart_energies],
        "flips_evaluated": int(n_flips_eval),
        "runtime_s": round(time.perf_counter() - t0, 5),
    }


def _repair_feasibility(
    pool: list[dict[str, Any]],
    Q: np.ndarray,
    const: float,
    selected_idx: list[int],
    *,
    target_tokens: int,
    target_replay_tokens: int,
    cfg: QUBOConfig,
) -> tuple[list[int], int]:
    """Deterministic post-solve feasibility repair (tracks exact number of edits)."""
    sel_set = set(selected_idx)
    edits = 0
    c_raw = [int(it["completion_tokens"]) for it in pool]
    motifs = [f"{it['task']}:{it['motif']}" for it in pool]
    pool_motifs = sorted(set(motifs))

    # 1. Ensure minimum coverage per motif
    for m in pool_motifs:
        cur_m = [i for i in sel_set if motifs[i] == m]
        if len(cur_m) < cfg.min_per_motif:
            cands = sorted([i for i in range(len(pool)) if motifs[i] == m and i not in sel_set],
                           key=lambda i: -compute_independent_instructional_value(pool[i]))
            for ci in cands[: cfg.min_per_motif - len(cur_m)]:
                sel_set.add(ci)
                edits += 1

    def _tok_sum(s: set[int]) -> int:
        return sum(c_raw[i] for i in s)

    def _rep_sum(s: set[int]) -> int:
        return sum(c_raw[i] for i in s if pool[i]["task"] == "replay")

    # 2. Repair replay quota first
    for _ in range(len(pool)):
        rt = _rep_sum(sel_set)
        if abs(rt - target_replay_tokens) <= cfg.replay_tol_frac * max(1, target_replay_tokens):
            break
        if rt < target_replay_tokens:
            cands = [i for i in range(len(pool)) if i not in sel_set and pool[i]["task"] == "replay"]
            if not cands:
                break
            best = min(cands, key=lambda i: abs((rt + c_raw[i]) - target_replay_tokens))
            sel_set.add(best)
            edits += 1
        else:
            cands = [i for i in sel_set if pool[i]["task"] == "replay" and sum(1 for j in sel_set if motifs[j] == motifs[i]) > cfg.min_per_motif]
            if not cands:
                break
            best = min(cands, key=lambda i: abs((rt - c_raw[i]) - target_replay_tokens))
            sel_set.remove(best)
            edits += 1

    # 3. Repair total token budget using non-replay items minimizing QUBO energy delta
    for _ in range(len(pool)):
        tt = _tok_sum(sel_set)
        if abs(tt - target_tokens) <= cfg.budget_tol_frac * max(1, target_tokens):
            break
        cur_x = np.zeros(len(pool), dtype=np.int8)
        for i in sel_set:
            cur_x[i] = 1
        cur_e = qubo_energy(Q, const, cur_x)
        if tt < target_tokens:
            cands = [i for i in range(len(pool)) if i not in sel_set and pool[i]["task"] != "replay"]
            if not cands:
                break
            # Prefer items that move closer to budget and lower QUBO energy
            best_i = min(
                cands,
                key=lambda i: (
                    max(0, (tt + c_raw[i]) - int(target_tokens * (1 + cfg.budget_tol_frac))),
                    qubo_energy(Q, const, np.where(np.arange(len(pool)) == i, 1, cur_x)) - cur_e,
                ),
            )
            sel_set.add(best_i)
            edits += 1
        else:
            m_counts = Counter(motifs[i] for i in sel_set)
            cands = [i for i in sel_set if pool[i]["task"] != "replay" and m_counts[motifs[i]] > cfg.min_per_motif]
            if not cands:
                break
            best_i = min(
                cands,
                key=lambda i: (
                    abs((tt - c_raw[i]) - target_tokens),
                    qubo_energy(Q, const, np.where(np.arange(len(pool)) == i, 0, cur_x)) - cur_e,
                ),
            )
            sel_set.remove(best_i)
            edits += 1

    return sorted(sel_set), edits


def select_uniform_stratified(
    raw_pool: list[dict[str, Any]],
    *,
    target_tokens: int,
    target_replay_tokens: int,
    seed: int = 20261227,
    cfg: QUBOConfig = QUBOConfig(),
) -> dict[str, Any]:
    """Selector A: stratified uniform verified selection under matched token & replay budgets."""
    t0 = time.perf_counter()
    pool, n_rej_ver = _filter_verified_candidates(raw_pool)
    rng = random.Random(seed)

    rep_items = [i for i, it in enumerate(pool) if it["task"] == "replay"]
    non_rep_by_motif: dict[str, list[int]] = defaultdict(list)
    for i, it in enumerate(pool):
        if it["task"] != "replay":
            non_rep_by_motif[f"{it['task']}:{it['motif']}"].append(i)
    for lst in non_rep_by_motif.values():
        rng.shuffle(lst)
    rng.shuffle(rep_items)

    sel: list[int] = []
    rep_tok = 0
    for i in rep_items:
        c = int(pool[i]["completion_tokens"])
        if rep_tok + c <= target_replay_tokens * (1.0 + cfg.replay_tol_frac):
            sel.append(i)
            rep_tok += c
            if rep_tok >= target_replay_tokens * 0.96:
                break

    # Round-robin across motif strata for balanced coverage
    m_keys = sorted(non_rep_by_motif.keys())
    rng.shuffle(m_keys)
    ptrs = {m: 0 for m in m_keys}
    tot_tok = rep_tok
    added = True
    while added and tot_tok < target_tokens:
        added = False
        for m in m_keys:
            if ptrs[m] < len(non_rep_by_motif[m]):
                idx = non_rep_by_motif[m][ptrs[m]]
                ptrs[m] += 1
                c = int(pool[idx]["completion_tokens"])
                if tot_tok + c <= target_tokens * (1.0 + cfg.budget_tol_frac):
                    sel.append(idx)
                    tot_tok += c
                    added = True
                if tot_tok >= target_tokens * 0.99:
                    break

    sel = sorted(set(sel))
    feas = check_feasibility(pool, sel, target_tokens=target_tokens, target_replay_tokens=target_replay_tokens, cfg=cfg)
    rt = round(time.perf_counter() - t0, 5)
    return {
        "selector": "A_uniform",
        "pool_sha256": _pool_sha256(pool),
        "selected_item_ids": [pool[i]["item_id"] for i in sel],
        "selected_root_ids": [pool[i]["root_id"] for i in sel],
        "n_candidates_total": len(raw_pool),
        "n_rejected_unverified": n_rej_ver,
        "n_rejected_unselected": len(pool) - len(sel),
        "selector_runtime_s": rt,
        "repair_edits": 0,
        "raw_feasibility": feas,
        "final_feasibility": feas,
        "zero_test_info_guaranteed": True,
    }


def select_greedy_diverse(
    raw_pool: list[dict[str, Any]],
    *,
    target_tokens: int,
    target_replay_tokens: int,
    cfg: QUBOConfig = QUBOConfig(),
) -> dict[str, Any]:
    """Selector B: greedy relevance/diversity selection per token (matched budget & replay quota)."""
    t0 = time.perf_counter()
    pool, n_rej_ver = _filter_verified_candidates(raw_pool)
    n = len(pool)
    S = build_feature_similarity_matrix(pool)
    v = np.asarray([compute_independent_instructional_value(it) for it in pool], dtype=np.float64)
    motifs = [f"{it['task']}:{it['motif']}" for it in pool]
    motif_counts = Counter(motifs)

    sel: set[int] = set()
    sel_motif_counts: Counter[str] = Counter()

    def _pick_loop(cands: list[int], budget: int, tol: float, cur_tok: int) -> int:
        nonlocal sel
        while cur_tok < budget * 0.99:
            rem = [i for i in cands if i not in sel and cur_tok + int(pool[i]["completion_tokens"]) <= budget * (1.0 + tol)]
            if not rem:
                break
            best_i = None
            best_score = -1e18
            for i in rem:
                mi = motifs[i]
                same_pen = sum(S[i, j] for j in sel if motifs[j] == mi)
                cross_rew = sum(S[i, j] for j in sel if motifs[j] != mi)
                cov_bonus = 0.6 if sel_motif_counts[mi] == 0 else (0.15 / (1.0 + sel_motif_counts[mi]))
                min_w = 1.0 - (motif_counts[mi] / float(n))
                gain = (
                    cfg.alpha_value * v[i]
                    + cfg.eta_minority * min_w
                    + cov_bonus
                    - cfg.beta_same * same_pen / max(1, len(sel))
                    + cfg.beta_cross * cross_rew / max(1, len(sel))
                )
                score = gain / max(1.0, float(pool[i]["completion_tokens"]) / 100.0)
                if score > best_score:
                    best_score = score
                    best_i = i
            if best_i is None:
                break
            sel.add(best_i)
            sel_motif_counts[motifs[best_i]] += 1
            cur_tok += int(pool[best_i]["completion_tokens"])
        return cur_tok

    rep_cands = [i for i in range(n) if pool[i]["task"] == "replay"]
    non_rep_cands = [i for i in range(n) if pool[i]["task"] != "replay"]
    rep_tok = _pick_loop(rep_cands, target_replay_tokens, cfg.replay_tol_frac, 0)
    _pick_loop(non_rep_cands, target_tokens, cfg.budget_tol_frac, rep_tok)

    sel_list = sorted(sel)
    feas = check_feasibility(pool, sel_list, target_tokens=target_tokens, target_replay_tokens=target_replay_tokens, cfg=cfg)
    Q, const, _ = build_qubo_matrix(pool, target_tokens=target_tokens, target_replay_tokens=target_replay_tokens, cfg=cfg, S_override=S, v_override=v)
    x_vec = np.zeros(n, dtype=np.int8)
    for i in sel_list:
        x_vec[i] = 1
    rt = round(time.perf_counter() - t0, 5)
    return {
        "selector": "B_greedy",
        "pool_sha256": _pool_sha256(pool),
        "selected_item_ids": [pool[i]["item_id"] for i in sel_list],
        "selected_root_ids": [pool[i]["root_id"] for i in sel_list],
        "n_candidates_total": len(raw_pool),
        "n_rejected_unverified": n_rej_ver,
        "n_rejected_unselected": n - len(sel_list),
        "selector_runtime_s": rt,
        "qubo_energy_eval": round(qubo_energy(Q, const, x_vec), 6),
        "repair_edits": 0,
        "raw_feasibility": feas,
        "final_feasibility": feas,
        "zero_test_info_guaranteed": True,
    }


def select_qubo_sa(
    raw_pool: list[dict[str, Any]],
    *,
    target_tokens: int,
    target_replay_tokens: int,
    cfg: QUBOConfig = QUBOConfig(),
    selector_name: str = "C_qubo_sa",
    batch_size: int | None = None,
) -> dict[str, Any]:
    """Selector C: classical SA over binary QUBO (+ optional IIR2024 batch decomposition ablation)."""
    t0 = time.perf_counter()
    pool, n_rej_ver = _filter_verified_candidates(raw_pool)
    n = len(pool)
    S = build_feature_similarity_matrix(pool)
    v = np.asarray([compute_independent_instructional_value(it) for it in pool], dtype=np.float64)
    Q_full, const_full, qmeta = build_qubo_matrix(
        pool, target_tokens=target_tokens, target_replay_tokens=target_replay_tokens, cfg=cfg, S_override=S, v_override=v
    )

    flips_total = 0
    restart_energies = []
    if batch_size is None or n <= batch_size:
        res = solve_qubo_sa(
            Q_full, const_full,
            restarts=cfg.sa_restarts, sweeps=cfg.sa_sweeps,
            t_init=cfg.sa_t_init, t_final=cfg.sa_t_final,
            seed=cfg.seed,
            init_frac=min(0.85, max(0.15, target_tokens / max(1.0, sum(int(it["completion_tokens"]) for it in pool)))),
        )
        raw_sel = [int(i) for i in np.where(res["best_x"] == 1)[0]]
        flips_total = res["flips_evaluated"]
        restart_energies = res["restart_energies"]
        raw_e = res["best_energy"]
    else:
        # IIR2024 Eq. (4) batch decomposition ablation (shuffled stratified batches of size B=80)
        rng = random.Random(cfg.seed)
        idxs = list(range(n))
        rng.shuffle(idxs)
        total_pool_tok = sum(int(it["completion_tokens"]) for it in pool)
        total_rep_tok = sum(int(it["completion_tokens"]) for it in pool if it["task"] == "replay")
        raw_sel_set: set[int] = set()
        for bi in range(0, n, batch_size):
            b_idx = idxs[bi: bi + batch_size]
            b_pool = [pool[i] for i in b_idx]
            b_tok = sum(int(it["completion_tokens"]) for it in b_pool)
            b_rep = sum(int(it["completion_tokens"]) for it in b_pool if it["task"] == "replay")
            b_target = int(round(target_tokens * (b_tok / max(1, total_pool_tok))))
            b_target_rep = int(round(target_replay_tokens * (b_rep / max(1, total_rep_tok)))) if total_rep_tok > 0 else 0
            b_S = S[np.ix_(b_idx, b_idx)]
            b_v = v[b_idx]
            Qb, cb, _ = build_qubo_matrix(b_pool, target_tokens=b_target, target_replay_tokens=b_target_rep, cfg=cfg, S_override=b_S, v_override=b_v)
            rb = solve_qubo_sa(
                Qb, cb, restarts=max(4, cfg.sa_restarts // 2), sweeps=cfg.sa_sweeps,
                t_init=cfg.sa_t_init, t_final=cfg.sa_t_final, seed=cfg.seed + bi,
                init_frac=min(0.85, max(0.15, b_target / max(1.0, b_tok))),
            )
            flips_total += rb["flips_evaluated"]
            for li in np.where(rb["best_x"] == 1)[0]:
                raw_sel_set.add(b_idx[int(li)])
        raw_sel = sorted(raw_sel_set)
        rx = np.zeros(n, dtype=np.int8)
        for i in raw_sel:
            rx[i] = 1
        raw_e = qubo_energy(Q_full, const_full, rx)

    raw_feas = check_feasibility(pool, raw_sel, target_tokens=target_tokens, target_replay_tokens=target_replay_tokens, cfg=cfg)
    if raw_feas["feasible"]:
        final_sel = raw_sel
        repair_edits = 0
        final_feas = raw_feas
        final_e = raw_e
    else:
        final_sel, repair_edits = _repair_feasibility(
            pool, Q_full, const_full, raw_sel, target_tokens=target_tokens, target_replay_tokens=target_replay_tokens, cfg=cfg
        )
        final_feas = check_feasibility(pool, final_sel, target_tokens=target_tokens, target_replay_tokens=target_replay_tokens, cfg=cfg)
        fx = np.zeros(n, dtype=np.int8)
        for i in final_sel:
            fx[i] = 1
        final_e = qubo_energy(Q_full, const_full, fx)

    rt = round(time.perf_counter() - t0, 5)
    return {
        "selector": selector_name,
        "qubo_mode": cfg.mode,
        "batch_size": batch_size,
        "qubo_config": asdict(cfg),
        "qubo_meta": qmeta,
        "pool_sha256": _pool_sha256(pool),
        "selected_item_ids": [pool[i]["item_id"] for i in final_sel],
        "selected_root_ids": [pool[i]["root_id"] for i in final_sel],
        "n_candidates_total": len(raw_pool),
        "n_rejected_unverified": n_rej_ver,
        "n_rejected_unselected": n - len(final_sel),
        "selector_runtime_s": rt,
        "flips_evaluated": int(flips_total),
        "raw_qubo_energy": round(raw_e, 6),
        "final_qubo_energy": round(final_e, 6),
        "restart_energies": restart_energies,
        "repair_edits": int(repair_edits),
        "raw_feasibility": raw_feas,
        "final_feasibility": final_feas,
        "zero_test_info_guaranteed": True,
    }


def qualify_annealer_exact(raw_pool: list[dict[str, Any]], *, sizes: tuple[int, ...] = (10, 12, 14, 16), seed: int = 12345) -> dict[str, Any]:
    """Qualify classical SA against exact brute-force enumeration on tiny sub-instances (2^N)."""
    pool, _ = _filter_verified_candidates(raw_pool)
    rng = random.Random(seed)
    results = []
    for n in sizes:
        # Stratified tiny sample ensuring >= 1 replay item and diverse motifs
        rep = [it for it in pool if it["task"] == "replay"]
        non_rep = [it for it in pool if it["task"] != "replay"]
        rng.shuffle(rep)
        rng.shuffle(non_rep)
        sub = rep[: max(2, n // 5)] + non_rep[: n - max(2, n // 5)]
        tot_tok = sum(int(it["completion_tokens"]) for it in sub)
        rep_tok = sum(int(it["completion_tokens"]) for it in sub if it["task"] == "replay")
        b_tot = int(round(0.55 * tot_tok))
        b_rep = int(round(0.50 * rep_tok))
        cfg = QUBOConfig(sa_restarts=8, sa_sweeps=35, seed=seed + n, min_per_motif=0, budget_tol_frac=0.12, replay_tol_frac=0.35)
        Q, const, _ = build_qubo_matrix(sub, target_tokens=b_tot, target_replay_tokens=b_rep, cfg=cfg)
        exact = solve_qubo_exact_enumeration(Q, const, max_n=18)
        sa = solve_qubo_sa(Q, const, restarts=cfg.sa_restarts, sweeps=cfg.sa_sweeps, t_init=cfg.sa_t_init, t_final=cfg.sa_t_final, seed=cfg.seed)
        gap = sa["best_energy"] - exact["best_energy"]
        exact_hit_restarts = sum(1 for e in sa["restart_energies"] if abs(e - exact["best_energy"]) <= 1e-6)
        exact_sel = [int(i) for i in np.where(exact["best_x"] == 1)[0]]
        sa_sel = [int(i) for i in np.where(sa["best_x"] == 1)[0]]
        results.append({
            "n_vars": n,
            "states_enumerated": exact["states_evaluated"],
            "exact_energy": round(exact["best_energy"], 6),
            "sa_best_energy": round(sa["best_energy"], 6),
            "energy_gap": round(gap, 8),
            "exact_optimum_matched": abs(gap) <= 1e-6,
            "exact_hit_rate_restarts": round(exact_hit_restarts / len(sa["restart_energies"]), 4),
            "exact_runtime_s": exact["runtime_s"],
            "sa_runtime_s": sa["runtime_s"],
            "exact_feas": check_feasibility(sub, exact_sel, target_tokens=b_tot, target_replay_tokens=b_rep, cfg=cfg)["feasible"],
            "sa_feas": check_feasibility(sub, sa_sel, target_tokens=b_tot, target_replay_tokens=b_rep, cfg=cfg)["feasible"],
        })
    return {
        "schema": "FATE-ANNEAL-01/annealer_exact_qualification/v1",
        "all_exact_matched": all(r["exact_optimum_matched"] for r in results),
        "instances": results,
    }


def run_selector_suite(data_dir: Path, out_dir: Path, *, budget_frac: float = 0.50, replay_frac_of_budget: float = 0.16, seed: int = 20261227) -> dict[str, Any]:
    """Run exact qualification + A/B/C selectors + BCos-only & batch-80 ablations on train_pool ONLY."""
    train_pool = [json.loads(line) for line in (data_dir / "train_pool.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    total_comp_tok = sum(int(it["completion_tokens"]) for it in train_pool)
    total_rep_tok = sum(int(it["completion_tokens"]) for it in train_pool if it["task"] == "replay")
    target_tokens = int(round(budget_frac * total_comp_tok))
    target_replay_tokens = min(int(round(total_rep_tok * 0.85)), int(round(replay_frac_of_budget * target_tokens)))

    qual = qualify_annealer_exact(train_pool, sizes=(10, 12, 14, 16), seed=seed)

    cfg_full = QUBOConfig(seed=seed, mode="full")
    cfg_bcos = QUBOConfig(seed=seed, mode="bcos_only")

    sel_A = select_uniform_stratified(train_pool, target_tokens=target_tokens, target_replay_tokens=target_replay_tokens, seed=seed, cfg=cfg_full)
    sel_B = select_greedy_diverse(train_pool, target_tokens=target_tokens, target_replay_tokens=target_replay_tokens, cfg=cfg_full)
    sel_C = select_qubo_sa(train_pool, target_tokens=target_tokens, target_replay_tokens=target_replay_tokens, cfg=cfg_full, selector_name="C_qubo_sa", batch_size=None)
    sel_C_batch = select_qubo_sa(train_pool, target_tokens=target_tokens, target_replay_tokens=target_replay_tokens, cfg=cfg_full, selector_name="C_qubo_batch80_ablation", batch_size=80)
    sel_D_bcos = select_qubo_sa(train_pool, target_tokens=target_tokens, target_replay_tokens=target_replay_tokens, cfg=cfg_bcos, selector_name="D_bcos_only_ablation", batch_size=None)
    cfg_noval = QUBOConfig(seed=seed, mode="full", alpha_value=0.0)
    sel_E_noval = select_qubo_sa(train_pool, target_tokens=target_tokens, target_replay_tokens=target_replay_tokens, cfg=cfg_noval, selector_name="E_no_value_ablation", batch_size=None)
    cfg_nored = QUBOConfig(seed=seed, mode="full", beta_same=0.0, beta_cross=0.0)
    sel_F_nored = select_qubo_sa(train_pool, target_tokens=target_tokens, target_replay_tokens=target_replay_tokens, cfg=cfg_nored, selector_name="F_no_redundancy_ablation", batch_size=None)
    cfg_short_sa = QUBOConfig(seed=seed, mode="full", sa_restarts=2, sa_sweeps=10)
    sel_G_short = select_qubo_sa(train_pool, target_tokens=target_tokens, target_replay_tokens=target_replay_tokens, cfg=cfg_short_sa, selector_name="G_sa_short_ablation", batch_size=None)

    # Pairwise Jaccard overlap between selected subsets (verifies selectors actually choose distinct subsets!)
    sets = {s["selector"]: set(s["selected_item_ids"]) for s in (sel_A, sel_B, sel_C, sel_C_batch, sel_D_bcos, sel_E_noval, sel_F_nored, sel_G_short)}
    jaccard: dict[str, float] = {}
    keys = list(sets.keys())
    for i in range(len(keys)):
        for j in range(i + 1, len(keys)):
            a, b = keys[i], keys[j]
            jaccard[f"{a}__vs__{b}"] = round(len(sets[a] & sets[b]) / max(1, len(sets[a] | sets[b])), 4)

    out_dir.mkdir(parents=True, exist_ok=True)
    receipt = {
        "schema": "FATE-ANNEAL-01/selector_suite_receipt/v1",
        "pool_sha256": _pool_sha256(train_pool),
        "pool_n_items": len(train_pool),
        "pool_total_completion_tokens": total_comp_tok,
        "pool_total_replay_tokens": total_rep_tok,
        "budget_frac": budget_frac,
        "target_tokens": target_tokens,
        "target_replay_tokens": target_replay_tokens,
        "exact_enumeration_qualification": qual,
        "pairwise_jaccard_overlap": jaccard,
        "selectors": {
            "A_uniform": sel_A,
            "B_greedy": sel_B,
            "C_qubo_sa": sel_C,
            "C_qubo_batch80_ablation": sel_C_batch,
            "D_bcos_only_ablation": sel_D_bcos,
            "E_no_value_ablation": sel_E_noval,
            "F_no_redundancy_ablation": sel_F_nored,
            "G_sa_short_ablation": sel_G_short,
        },
        "test_set_files_opened": [],
    }
    (out_dir / "selector_receipt.json").write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    return receipt


if __name__ == "__main__":
    ROOT = Path(__file__).resolve().parents[1]
    rec = run_selector_suite(ROOT / "data", ROOT / "artifacts" / "selector")
    print(json.dumps({
        "exact_all_matched": rec["exact_enumeration_qualification"]["all_exact_matched"],
        "target_tokens": rec["target_tokens"],
        "summary": {
            k: {
                "n_sel": v["n_selected"] if "n_selected" in v else v["final_feasibility"]["n_selected"],
                "tok": v["final_feasibility"]["total_completion_tokens"],
                "rep_tok": v["final_feasibility"]["replay_completion_tokens"],
                "raw_feas": v["raw_feasibility"]["feasible"],
                "final_feas": v["final_feasibility"]["feasible"],
                "edits": v["repair_edits"],
                "runtime_s": v["selector_runtime_s"],
                "mean_v": v["final_feasibility"]["mean_instructional_value"],
            }
            for k, v in rec["selectors"].items()
        },
        "jaccard": rec["pairwise_jaccard_overlap"],
    }, indent=2))
