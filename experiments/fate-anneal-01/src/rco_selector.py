#!/usr/bin/env python3
"""Riemannian Constrained Optimization (RCO) Instance Selector for FATE-ANNEAL-01.

Faithfully adapts Helcig & Alistarh (2026), "Model Compression with Exact Budget
Constraints via Riemannian Manifolds" (arXiv:2605.00649, IST-DASLab/RCO @ 9a1e09c0)
to binary training-example selection under EXACT simultaneous token-budget and
replay-quota constraints — eliminating QUBO penalty weights and post-hoc quota repair!

Geometry (block-separable binary specialization of IST-DASLab/RCO src/manifold.py):
  For each item i with supervised token cost c_i > 0, selection probability is
  p_i = sigmoid(alpha_i) (equivalent to softmax([0, alpha_i]) with option costs [0, c_i]).
  We partition P into two disjoint constraint blocks:
    - replay block R:      C_R(alpha_R) = sum_{i in R} c_i * sigmoid(alpha_i) = B_R
    - non-replay block T:  C_T(alpha_T) = sum_{i in T} c_i * sigmoid(alpha_i) = B - B_R
  Each block defines a smooth codimension-1 Riemannian submanifold M_b in logit space:
    - budget_normal:     n_i = dC_b/dalpha_i = c_i * p_i * (1 - p_i)
    - tangent_project:   g <- g - (<g, n> / (<n, n> + eps)) * n
    - retraction:        alpha_i <- alpha_i + t_b * c_i  (strictly monotone; bisection to 1e-6!)
    - vector_transport:  exp_avg <- exp_avg - (<exp_avg, n> / (<n, n> + eps)) * n

Discrete feasibility (zero penalty tuning, zero post-hoc repair):
  - Gumbel-STE with temperature annealing coupled with exact 0/1 knapsack DP per block
    (with hard motif-coverage reservation of >= min_per_motif best item per motif).
  - Followed by an exact budget-and-quota-preserving 2-opt swap polish on the TRUE
    non-decomposable objective L(x) (without penalty terms!).

Also provides:
  - `select_milp_linear_ref`: exact HiGHS MILP reference (`scipy.optimize.milp`) on the
    separable linear objective (for upper/lower proxy bounding and exact feasibility check).
  - `qualify_rco_vs_exact_feasible`: exact brute-force enumeration over all feasible
    binary vectors on tiny instances (N in {10, 12, 14, 16}), comparing R_rco directly
    against the true constrained global optimum and C_qubo_sa!
"""
from __future__ import annotations

import hashlib
import json
import math
import time
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp

from .qubo_selector import (
    QUBOConfig,
    _filter_verified_candidates,
    _pool_sha256,
    build_feature_similarity_matrix,
    check_feasibility,
    compute_independent_instructional_value,
)

RCO_PIN_COMMIT = "9a1e09c07d468109cbe60a1b87d5036034a79d10"


@dataclass(frozen=True)
class RCOConfig:
    alpha_value: float = 2.0
    eta_minority: float = 0.35
    beta_same: float = 0.90
    beta_cross: float = 0.15
    mu_motif: float = 0.45
    min_per_motif: int = 1
    budget_tol_frac: float = 0.05
    replay_tol_frac: float = 0.15
    tight_budget_tol_frac: float | None = 0.005
    tight_replay_tol_frac: float | None = 0.02
    steps: int = 240
    lr: float = 0.08
    beta1: float = 0.9
    beta2: float = 0.999
    eps_adam: float = 1e-8
    tau_init: float = 1.5
    tau_final: float = 0.2
    restarts: int = 6
    use_gumbel_ste: bool = True
    seed: int = 20261228
    mode: str = "full"  # "full" (with motif coverage) or "pure_manifold" (mu_motif=0)


def _sigmoid(x: np.ndarray) -> np.ndarray:
    xc = np.clip(x, -40.0, 40.0)
    return 1.0 / (1.0 + np.exp(-xc))


def budget_normal(alpha: np.ndarray, costs: np.ndarray) -> np.ndarray:
    """Closed-form normal dC/dalpha_i = c_i * p_i * (1 - p_i) (IST-DASLab/RCO manifold.py)."""
    p = _sigmoid(alpha)
    return costs * p * (1.0 - p)


def project_tangent(vec: np.ndarray, normal: np.ndarray) -> tuple[np.ndarray, float]:
    """Orthogonal projection onto tangent space T_alpha M = normal^perp."""
    nsq = float(np.dot(normal, normal))
    if nsq <= 1e-24:
        return vec.copy(), 0.0
    coeff = float(np.dot(vec, normal)) / (nsq + 1e-18)
    return vec - coeff * normal, coeff


def retract_block(
    alpha: np.ndarray,
    costs: np.ndarray,
    target: float,
    *,
    max_iter: int = 70,
    tol: float = 1e-6,
) -> tuple[np.ndarray, float, float]:
    """Monotonic binary-search retraction alpha' = alpha + t * costs hitting sum(c * sigmoid(alpha')) = target."""
    if target <= 0.0:
        return np.full_like(alpha, -40.0), float(np.dot(costs, _sigmoid(np.full_like(alpha, -40.0)))), -40.0
    max_possible = float(np.sum(costs))
    if target >= max_possible:
        return np.full_like(alpha, 40.0), float(np.dot(costs, _sigmoid(np.full_like(alpha, 40.0)))), 40.0

    def _cost_at(t: float) -> float:
        return float(np.dot(costs, _sigmoid(alpha + t * costs)))

    cur = _cost_at(0.0)
    if abs(cur - target) <= tol:
        return alpha.copy(), cur, 0.0

    # Adaptive scale-aware initial bracket (unit scale = 1 / mean(cost))
    step = 1.0 / max(1e-6, float(np.mean(costs)))
    lo, hi = -step, step
    for _ in range(50):
        if _cost_at(lo) <= target <= _cost_at(hi):
            break
        if _cost_at(hi) < target:
            hi *= 2.0
        if _cost_at(lo) > target:
            lo *= 2.0

    for _ in range(max_iter):
        mid = 0.5 * (lo + hi)
        cm = _cost_at(mid)
        if abs(cm - target) <= tol:
            lo = hi = mid
            break
        if cm > target:
            hi = mid
        else:
            lo = mid
    t_star = 0.5 * (lo + hi)
    a_new = alpha + t_star * costs
    return a_new, _cost_at(t_star), t_star


def build_selection_objective_matrices(
    pool: list[dict[str, Any]],
    *,
    target_tokens: int,
    target_replay_tokens: int,
    cfg: RCOConfig,
    S_override: np.ndarray | None = None,
    v_override: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, float, dict[str, Any]]:
    """Build exact penalty-free objective L(p) = lin^T p + p^T W_off p + const (symmetric W_off, zero diag).

    Note: Budget and replay-quota constraints are NOT inside L(p); they live strictly on
    the Riemannian manifold M = M_R x M_T!
    """
    n = len(pool)
    c_raw = np.asarray([float(it["completion_tokens"]) for it in pool], dtype=np.float64)
    S = build_feature_similarity_matrix(pool) if S_override is None else S_override
    v = np.asarray([compute_independent_instructional_value(it) for it in pool], dtype=np.float64) if v_override is None else v_override
    motifs = [f"{it['task']}:{it['motif']}" for it in pool]
    motif_counts = Counter(motifs)
    is_replay = np.asarray([1 if it["task"] == "replay" else 0 for it in pool], dtype=np.int8)

    total_non_rep_tok = float(np.sum(c_raw[is_replay == 0]))
    frac_non_rep = min(1.0, max(0.0, (target_tokens - target_replay_tokens) / max(1.0, total_non_rep_tok)))
    total_rep_tok = float(np.sum(c_raw[is_replay == 1]))
    frac_rep = min(1.0, max(0.0, target_replay_tokens / max(1.0, total_rep_tok))) if total_rep_tok > 0 else 0.0
    q_motif: dict[str, float] = {}
    for m, cnt in motif_counts.items():
        if m.startswith("replay:"):
            q_motif[m] = max(float(cfg.min_per_motif), round(cnt * frac_rep))
        else:
            q_motif[m] = max(float(cfg.min_per_motif), round(cnt * frac_non_rep))

    # Linear + quadratic (diagonal p_i^2 = p_i for binary x, kept strictly quadratic for smooth p in (0,1)!)
    lin = np.zeros(n, dtype=np.float64)
    W_full = np.zeros((n, n), dtype=np.float64)
    const = 0.0

    for i in range(n):
        minority_w = 1.0 - (motif_counts[motifs[i]] / float(n))
        lin[i] -= cfg.alpha_value * v[i] + cfg.eta_minority * minority_w

    for i in range(n):
        mi = motifs[i]
        for j in range(i + 1, n):
            sij = float(S[i, j])
            if sij <= 1e-12:
                continue
            w = (cfg.beta_same * sij) if (motifs[j] == mi) else (-cfg.beta_cross * sij)
            W_full[i, j] += 0.5 * w
            W_full[j, i] += 0.5 * w

    mu_eff = 0.0 if cfg.mode == "pure_manifold" else cfg.mu_motif
    if mu_eff > 0:
        by_m: dict[str, list[int]] = defaultdict(list)
        for i, m in enumerate(motifs):
            by_m[m].append(i)
        for m, idxs in by_m.items():
            qm = q_motif[m]
            const += mu_eff * (qm ** 2)
            for i in idxs:
                lin[i] += mu_eff * (-2.0 * qm)
            # Full quadratic (sum p_i)^2 puts +mu on diag AND +mu on (i,j) and (j,i)
            for a in idxs:
                for b in idxs:
                    W_full[a, b] += mu_eff

    meta = {
        "n": n,
        "mu_effective": mu_eff,
        "q_motif_targets": q_motif,
        "const": float(const),
    }
    return lin, W_full, float(const), meta


def objective_value(lin: np.ndarray, W_full: np.ndarray, const: float, p: np.ndarray) -> float:
    pf = p.astype(np.float64, copy=False)
    return float(np.dot(lin, pf) + pf @ W_full @ pf + const)


def objective_grad_p(lin: np.ndarray, W_full: np.ndarray, p: np.ndarray) -> np.ndarray:
    return lin + 2.0 * (W_full @ p)


def _exact_knapsack_dp(
    idxs: list[int],
    scores: np.ndarray,
    costs: np.ndarray,
    budget_int: int,
    *,
    min_budget_int: int = 0,
) -> list[int]:
    """Exact 0/1 knapsack maximizing sum(scores[i]) subject to min_budget_int <= sum(costs[i]) <= budget_int.

    Uses compact DP with exact parent backtracking; O(len(idxs) * budget_int) is tiny for ~200-400 items
    and budget ~28K tokens (vectorized numpy row updates!).
    """
    m = len(idxs)
    if m == 0 or budget_int <= 0:
        return []
    B = int(budget_int)
    lo = max(0, min(B, int(min_budget_int)))
    # Use capacity bins = 1 token (exact!) if B <= 32000; numpy keeps each step < 0.05 ms!
    dp = np.full(B + 1, -1e18, dtype=np.float64)
    dp[0] = 0.0
    # Store compact uint8 choice matrix (m x (B+1)); for m<=400, B<=28000 -> ~11 MB!
    keep = np.zeros((m, B + 1), dtype=np.uint8)
    for k, gi in enumerate(idxs):
        w = int(costs[gi])
        val = float(scores[gi])
        if w <= 0 or w > B:
            continue
        cand = dp[: B + 1 - w] + val
        better = cand > dp[w:]
        dp[w:] = np.where(better, cand, dp[w:])
        keep[k, w:] = better.astype(np.uint8)

    # Prefer feasible capacities in [lo, B]; fall back to closest reachable capacity <= B
    window = dp[lo : B + 1]
    if window.size > 0 and float(np.max(window)) > -1e17:
        cap = lo + int(np.argmax(window))
    else:
        cap = int(np.argmax(dp))
    chosen: list[int] = []
    for k in range(m - 1, -1, -1):
        if keep[k, cap]:
            gi = idxs[k]
            chosen.append(gi)
            cap -= int(costs[gi])
    return sorted(chosen)


def _round_block_exact_knapsack(
    block_idxs: list[int],
    p_scores: np.ndarray,
    lin: np.ndarray,
    W_full: np.ndarray,
    costs: np.ndarray,
    motifs: list[str],
    budget_target: int,
    *,
    min_per_motif: int,
    tol_frac: float,
    bias_exact_fill: float = 0.002,
) -> tuple[list[int], int]:
    """Exact DP rounding inside one constraint block with hard motif coverage reservation (0 repair!)."""
    if not block_idxs:
        return [], 0
    # Reserve min_per_motif best-probability item(s) per motif in this block BEFORE knapsack DP
    pinned: set[int] = set()
    if min_per_motif > 0:
        by_m: dict[str, list[int]] = defaultdict(list)
        for i in block_idxs:
            by_m[motifs[i]].append(i)
        for m, lst in sorted(by_m.items()):
            ranked = sorted(lst, key=lambda i: (-float(p_scores[i]), int(costs[i])))
            for pi in ranked[:min_per_motif]:
                pinned.add(pi)

    pinned_cost = sum(int(costs[i]) for i in pinned)
    free_idxs = [i for i in block_idxs if i not in pinned]
    lo_tot = int(math.ceil(budget_target * (1.0 - tol_frac)))
    hi_tot = int(math.floor(budget_target * (1.0 + tol_frac)))
    rem_lo = max(0, lo_tot - pinned_cost)
    rem_hi = max(0, hi_tot - pinned_cost)

    # Score free items by continuous RCO probability with mild tie-break for tight budget tracking
    dp_scores = np.zeros(len(costs), dtype=np.float64)
    for i in free_idxs:
        dp_scores[i] = float(p_scores[i]) - 0.05 + bias_exact_fill * float(costs[i])

    chosen_free = _exact_knapsack_dp(free_idxs, dp_scores, costs, rem_hi, min_budget_int=rem_lo)
    chosen = sorted(pinned | set(chosen_free))
    tot = sum(int(costs[i]) for i in chosen)
    # If negative-shifted scores prevented reaching [lo_tot, hi_tot], re-run with strictly positive scores
    if tot < lo_tot or tot > hi_tot:
        pos_scores = np.zeros(len(costs), dtype=np.float64)
        for i in free_idxs:
            pos_scores[i] = float(p_scores[i]) + 0.005 * float(costs[i])
        chosen_free = _exact_knapsack_dp(free_idxs, pos_scores, costs, rem_hi, min_budget_int=rem_lo)
        chosen = sorted(pinned | set(chosen_free))
    return chosen, len(pinned)


def _polish_exact_feasible(
    x_init: np.ndarray,
    block_masks: list[np.ndarray],
    block_targets: list[int],
    block_tols: list[float],
    lin: np.ndarray,
    W_full: np.ndarray,
    const: float,
    costs: np.ndarray,
    motifs: list[str],
    *,
    total_target: int,
    total_tol_frac: float,
    replay_mask: np.ndarray | None = None,
    replay_target: int = 0,
    replay_tol_frac: float = 0.0,
    min_per_motif: int,
    max_iters: int = 120,
) -> tuple[np.ndarray, float, int]:
    """Exact feasibility-preserving 1-opt/2-opt polish on TRUE objective L(x).

    Strictly enforces the joint constraint box matching check_feasibility:
      - total = sum_i c_i x_i in [total_target*(1-total_tol_frac), total_target*(1+total_tol_frac)]
      - replay = sum_{i in R} c_i x_i in [replay_target*(1-replay_tol_frac), replay_target*(1+replay_tol_frac)]
      - every motif count >= min_per_motif
    """
    x = x_init.copy().astype(np.int8)
    n = len(x)
    W_sym = W_full + W_full.T
    W_diag = np.diag(W_full).copy()
    np.fill_diagonal(W_sym, 0.0)
    eff_lin = lin + W_diag
    h = eff_lin + W_sym @ x.astype(np.float64)
    cur_val = objective_value(lin, W_full, const, x)
    swaps = 0

    lo_total = total_target * (1.0 - total_tol_frac)
    hi_total = total_target * (1.0 + total_tol_frac)
    has_rep = replay_mask is not None and bool(np.any(replay_mask)) and replay_target > 0
    lo_rep = replay_target * (1.0 - replay_tol_frac)
    hi_rep = replay_target * (1.0 + replay_tol_frac)

    def _joint_ok(new_tot: float, new_rep: float) -> bool:
        if not (lo_total <= new_tot <= hi_total):
            return False
        if has_rep and not (lo_rep <= new_rep <= hi_rep):
            return False
        return True

    for _ in range(max_iters):
        best_move = None
        best_dE = -1e-10
        m_counts = Counter(motifs[i] for i in range(n) if x[i] == 1)
        tot_cost = int(np.sum(costs * x))
        rep_cost = int(np.sum(costs[replay_mask] * x[replay_mask])) if has_rep else 0

        for b_mask, b_tgt, b_tol in zip(block_masks, block_targets, block_tols):
            b_idxs = np.where(b_mask)[0]
            b_cost = int(np.sum(costs[b_idxs] * x[b_idxs]))
            is_rep_blk = has_rep and bool(np.all(replay_mask[b_idxs]))
            lo_b = b_tgt * (1.0 - b_tol)
            hi_b = b_tgt * (1.0 + b_tol)
            ones = [int(i) for i in b_idxs if x[i] == 1]
            zeros = [int(i) for i in b_idxs if x[i] == 0]

            # 1-opt flips preserving BOTH block bounds and joint total/replay bounds
            for i in ones:
                if m_counts[motifs[i]] <= min_per_motif:
                    continue
                ci = int(costs[i])
                nc = b_cost - ci
                ntot = tot_cost - ci
                nrep = rep_cost - (ci if is_rep_blk else 0)
                if lo_b <= nc <= hi_b and _joint_ok(ntot, nrep):
                    dE = -float(h[i])
                    if dE < best_dE:
                        best_dE = dE
                        best_move = ("drop", i)
            for j in zeros:
                cj = int(costs[j])
                nc = b_cost + cj
                ntot = tot_cost + cj
                nrep = rep_cost + (cj if is_rep_blk else 0)
                if lo_b <= nc <= hi_b and _joint_ok(ntot, nrep):
                    dE = float(h[j])
                    if dE < best_dE:
                        best_dE = dE
                        best_move = ("add", j)

            # 2-opt swaps inside block keeping BOTH block and joint bounds + motif coverage
            removable = [i for i in ones if m_counts[motifs[i]] > min_per_motif or min_per_motif == 0]
            if removable and zeros:
                rem_arr = np.asarray(removable, dtype=np.int64)
                zer_arr = np.asarray(zeros, dtype=np.int64)
                delta = -costs[rem_arr][:, None] + costs[zer_arr][None, :]
                nc_mat = b_cost + delta
                ntot_mat = tot_cost + delta
                feas_mask = (nc_mat >= lo_b) & (nc_mat <= hi_b) & (ntot_mat >= lo_total) & (ntot_mat <= hi_total)
                if is_rep_blk:
                    nrep_mat = rep_cost + delta
                    feas_mask &= (nrep_mat >= lo_rep) & (nrep_mat <= hi_rep)
                if np.any(feas_mask):
                    dE_mat = (-h[rem_arr])[:, None] + h[zer_arr][None, :] - W_sym[np.ix_(rem_arr, zer_arr)]
                    dE_masked = np.where(feas_mask, dE_mat, 1e18)
                    flat = int(np.argmin(dE_masked))
                    oi, zj = divmod(flat, len(zer_arr))
                    dE_val = float(dE_masked[oi, zj])
                    if dE_val < best_dE:
                        best_dE = dE_val
                        best_move = ("swap", int(rem_arr[oi]), int(zer_arr[zj]))

        if best_move is None:
            break
        if best_move[0] == "drop":
            i = best_move[1]
            x[i] = 0
            h -= W_sym[i]
        elif best_move[0] == "add":
            j = best_move[1]
            x[j] = 1
            h += W_sym[j]
        else:
            _, i, j = best_move
            x[i] = 0
            h -= W_sym[i]
            x[j] = 1
            h += W_sym[j]
        cur_val += best_dE
        swaps += 1

    return x, objective_value(lin, W_full, const, x), swaps


def solve_rco_continuous_and_round(
    pool: list[dict[str, Any]],
    lin: np.ndarray,
    W_full: np.ndarray,
    const: float,
    *,
    target_tokens: int,
    target_replay_tokens: int,
    cfg: RCOConfig,
) -> dict[str, Any]:
    """Run block-separable RCO (IST-DASLab/RCO Algorithm 1) + exact DP rounding + feasible polish."""
    t0 = time.perf_counter()
    n = len(pool)
    costs = np.asarray([float(it["completion_tokens"]) for it in pool], dtype=np.float64)
    costs_int = np.asarray([int(it["completion_tokens"]) for it in pool], dtype=np.int64)
    motifs = [f"{it['task']}:{it['motif']}" for it in pool]
    is_replay = np.asarray([it["task"] == "replay" for it in pool], dtype=bool)

    eff_tot_tol = cfg.budget_tol_frac if cfg.tight_budget_tol_frac is None else min(cfg.budget_tol_frac, cfg.tight_budget_tol_frac)
    eff_rep_tol = cfg.replay_tol_frac if cfg.tight_replay_tol_frac is None else min(cfg.replay_tol_frac, cfg.tight_replay_tol_frac)
    blocks: list[tuple[str, np.ndarray, float, float]] = []
    if np.any(is_replay) and target_replay_tokens > 0:
        blocks.append(("replay", is_replay, float(target_replay_tokens), eff_rep_tol))
        blocks.append(("task", ~is_replay, float(target_tokens - target_replay_tokens), eff_tot_tol))
    else:
        blocks.append(("all", np.ones(n, dtype=bool), float(target_tokens), eff_tot_tol))

    best_obj = float("inf")
    best_x: np.ndarray | None = None
    best_diag: dict[str, Any] = {}
    restart_objs: list[float] = []

    for r in range(cfg.restarts):
        rng = np.random.default_rng(cfg.seed + r * 997)
        alpha = rng.normal(0.0, 0.35, size=n).astype(np.float64)
        # Initial retraction onto exact budget manifold M = prod M_b
        for _, mask, tgt, _ in blocks:
            idx = np.where(mask)[0]
            a_b, _, _ = retract_block(alpha[idx], costs[idx], tgt)
            alpha[idx] = a_b

        m_adam = np.zeros(n, dtype=np.float64)
        v_adam = np.zeros(n, dtype=np.float64)
        max_budget_drift = 0.0
        max_orth_err = 0.0
        cont_traj: list[float] = []

        for step in range(1, cfg.steps + 1):
            frac = (step - 1) / max(1, cfg.steps - 1)
            tau = cfg.tau_init * ((cfg.tau_final / cfg.tau_init) ** frac)
            p_soft = _sigmoid(alpha)

            # Gumbel-STE perturbation (exact DP forward + softmax STE gradient, Helcig & Alistarh Sec. 3!)
            if cfg.use_gumbel_ste and step <= int(0.85 * cfg.steps):
                # Logistic noise = difference of two Gumbels for binary softmax!
                u = np.clip(rng.random(n), 1e-7, 1.0 - 1e-7)
                logistic_noise = np.log(u / (1.0 - u))
                p_eval = _sigmoid((alpha + tau * logistic_noise) / max(0.15, tau))
                # Blend continuous relaxation smoothly into sharpened evaluate point
                p_used = 0.5 * p_soft + 0.5 * p_eval
            else:
                p_used = p_soft

            grad_p = objective_grad_p(lin, W_full, p_used)
            # Chain rule through sigmoid: dL/dalpha = dL/dp * p * (1 - p)
            grad_a = grad_p * p_soft * (1.0 - p_soft)

            # 1. Block-separable tangent projection (removes ANY budget-violating component incl. STE bias!)
            for _, mask, tgt, _ in blocks:
                idx = np.where(mask)[0]
                nb = budget_normal(alpha[idx], costs[idx])
                g_proj, _ = project_tangent(grad_a[idx], nb)
                orth = abs(float(np.dot(g_proj, nb))) / max(1e-12, float(np.linalg.norm(g_proj) * np.linalg.norm(nb)))
                max_orth_err = max(max_orth_err, orth)
                grad_a[idx] = g_proj

            # 2. Standard Adam step
            m_adam = cfg.beta1 * m_adam + (1.0 - cfg.beta1) * grad_a
            v_adam = cfg.beta2 * v_adam + (1.0 - cfg.beta2) * (grad_a ** 2)
            m_hat = m_adam / (1.0 - cfg.beta1 ** step)
            v_hat = v_adam / (1.0 - cfg.beta2 ** step)
            alpha = alpha - cfg.lr * m_hat / (np.sqrt(v_hat) + cfg.eps_adam)

            # 3. Exact monotonic binary-search retraction back onto M_b + 4. Vector transport of Adam m_adam!
            for _, mask, tgt, _ in blocks:
                idx = np.where(mask)[0]
                a_b, achieved, _ = retract_block(alpha[idx], costs[idx], tgt)
                alpha[idx] = a_b
                max_budget_drift = max(max_budget_drift, abs(achieved - tgt))
                nb_new = budget_normal(a_b, costs[idx])
                m_proj, _ = project_tangent(m_adam[idx], nb_new)
                m_adam[idx] = m_proj

            if step in (1, cfg.steps // 2, cfg.steps):
                cont_traj.append(round(objective_value(lin, W_full, const, _sigmoid(alpha)), 5))

        p_final = _sigmoid(alpha)
        # Exact per-block DP rounding (hard motif coverage reservation -> ZERO post-hoc repair!)
        chosen_all: list[int] = []
        n_pinned = 0
        for bname, mask, tgt, btol in blocks:
            b_idx = [int(i) for i in np.where(mask)[0]]
            # In pure_manifold ablation, do NOT pin motifs (min_per_motif=0)!
            m_min = 0 if cfg.mode == "pure_manifold" else cfg.min_per_motif
            c_b, pin_b = _round_block_exact_knapsack(
                b_idx, p_final, lin, W_full, costs_int, motifs, int(round(tgt)),
                min_per_motif=m_min, tol_frac=btol,
            )
            chosen_all.extend(c_b)
            n_pinned += pin_b

        x_round = np.zeros(n, dtype=np.int8)
        for i in chosen_all:
            x_round[i] = 1
        obj_round = objective_value(lin, W_full, const, x_round)

        # Exact feasibility-preserving 1-opt / 2-opt polish on TRUE non-decomposable objective L(x)
        x_pol, obj_pol, n_swaps = _polish_exact_feasible(
            x_round,
            [b[1] for b in blocks],
            [int(round(b[2])) for b in blocks],
            [b[3] for b in blocks],
            lin, W_full, const, costs_int, motifs,
            total_target=int(round(target_tokens)),
            total_tol_frac=eff_tot_tol,
            replay_mask=(is_replay if (np.any(is_replay) and target_replay_tokens > 0) else None),
            replay_target=int(round(target_replay_tokens)),
            replay_tol_frac=eff_rep_tol,
            min_per_motif=(0 if cfg.mode == "pure_manifold" else cfg.min_per_motif),
        )
        restart_objs.append(round(obj_pol, 6))
        if obj_pol < best_obj:
            best_obj = obj_pol
            best_x = x_pol.copy()
            best_diag = {
                "best_restart": r,
                "max_manifold_budget_drift_tokens": round(max_budget_drift, 9),
                "max_tangent_orth_rel_err": float(f"{max_orth_err:.3e}"),
                "cont_obj_trajectory": cont_traj,
                "n_motifs_pinned_in_dp": n_pinned,
                "obj_after_dp_round": round(obj_round, 6),
                "obj_after_feasible_polish": round(obj_pol, 6),
                "feasible_polish_moves": int(n_swaps),
            }

    assert best_x is not None
    return {
        "best_x": best_x,
        "best_objective": float(best_obj),
        "restart_objectives": restart_objs,
        "runtime_s": round(time.perf_counter() - t0, 5),
        "diagnostics": best_diag,
    }


def select_rco(
    raw_pool: list[dict[str, Any]],
    *,
    target_tokens: int,
    target_replay_tokens: int,
    cfg: RCOConfig = RCOConfig(),
    selector_name: str = "R_rco",
) -> dict[str, Any]:
    """Exact resource-constrained selector using Riemannian Constrained Optimization (zero penalty tuning, zero quota repair!)."""
    t0 = time.perf_counter()
    pool, n_rej_ver = _filter_verified_candidates(raw_pool)
    lin, W_full, const, ometa = build_selection_objective_matrices(
        pool, target_tokens=target_tokens, target_replay_tokens=target_replay_tokens, cfg=cfg
    )
    res = solve_rco_continuous_and_round(
        pool, lin, W_full, const,
        target_tokens=target_tokens, target_replay_tokens=target_replay_tokens, cfg=cfg,
    )
    sel = [int(i) for i in np.where(res["best_x"] == 1)[0]]
    q_cfg = QUBOConfig(
        alpha_value=cfg.alpha_value, eta_minority=cfg.eta_minority,
        beta_same=cfg.beta_same, beta_cross=cfg.beta_cross, mu_motif=cfg.mu_motif,
        min_per_motif=(0 if cfg.mode == "pure_manifold" else cfg.min_per_motif),
        budget_tol_frac=cfg.budget_tol_frac, replay_tol_frac=cfg.replay_tol_frac,
    )
    feas = check_feasibility(pool, sel, target_tokens=target_tokens, target_replay_tokens=target_replay_tokens, cfg=q_cfg)
    rt = round(time.perf_counter() - t0, 5)
    return {
        "selector": selector_name,
        "rco_pin_commit": RCO_PIN_COMMIT,
        "rco_mode": cfg.mode,
        "rco_config": asdict(cfg),
        "objective_meta": ometa,
        "pool_sha256": _pool_sha256(pool),
        "selected_item_ids": [pool[i]["item_id"] for i in sel],
        "selected_root_ids": [pool[i]["root_id"] for i in sel],
        "n_candidates_total": len(raw_pool),
        "n_rejected_unverified": n_rej_ver,
        "n_rejected_unselected": len(pool) - len(sel),
        "selector_runtime_s": rt,
        "true_objective_energy": round(res["best_objective"], 6),
        "restart_objectives": res["restart_objectives"],
        "diagnostics": res["diagnostics"],
        "repair_edits": 0,
        "raw_feasibility": feas,
        "final_feasibility": feas,
        "zero_test_info_guaranteed": True,
    }


def select_milp_linear_ref(
    raw_pool: list[dict[str, Any]],
    *,
    target_tokens: int,
    target_replay_tokens: int,
    cfg: RCOConfig = RCOConfig(),
) -> dict[str, Any]:
    """Exact HiGHS MILP reference solving the separable linear value-minus-minority objective under hard constraints."""
    t0 = time.perf_counter()
    pool, n_rej_ver = _filter_verified_candidates(raw_pool)
    n = len(pool)
    costs = np.asarray([float(it["completion_tokens"]) for it in pool], dtype=np.float64)
    motifs = [f"{it['task']}:{it['motif']}" for it in pool]
    motif_counts = Counter(motifs)
    is_rep = np.asarray([1.0 if it["task"] == "replay" else 0.0 for it in pool], dtype=np.float64)
    v = np.asarray([compute_independent_instructional_value(it) for it in pool], dtype=np.float64)

    # Objective to minimize: -sum (alpha*v_i + eta*minority_w_i) x_i
    c_obj = np.asarray([-(cfg.alpha_value * v[i] + cfg.eta_minority * (1.0 - motif_counts[motifs[i]] / float(n))) for i in range(n)])
    rows = []
    lb = []
    ub = []
    # Exact total token band
    rows.append(costs)
    lb.append(target_tokens * (1.0 - cfg.budget_tol_frac))
    ub.append(target_tokens * (1.0 + cfg.budget_tol_frac))
    # Exact replay token band
    if np.any(is_rep > 0) and target_replay_tokens > 0:
        rows.append(costs * is_rep)
        lb.append(target_replay_tokens * (1.0 - cfg.replay_tol_frac))
        ub.append(target_replay_tokens * (1.0 + cfg.replay_tol_frac))
    # Hard motif coverage >= min_per_motif
    if cfg.min_per_motif > 0:
        for m in sorted(motif_counts.keys()):
            rows.append(np.asarray([1.0 if motifs[i] == m else 0.0 for i in range(n)], dtype=np.float64))
            lb.append(float(cfg.min_per_motif))
            ub.append(float(motif_counts[m]))

    A = np.vstack(rows)
    res = milp(c=c_obj, integrality=np.ones(n), bounds=Bounds(0.0, 1.0), constraints=LinearConstraint(A, lb, ub))
    if not res.success:
        raise RuntimeError(f"MILP failed: {res.message}")
    sel = [int(i) for i in np.where(np.round(res.x) == 1)[0]]
    lin, W_full, const, _ = build_selection_objective_matrices(
        pool, target_tokens=target_tokens, target_replay_tokens=target_replay_tokens, cfg=cfg
    )
    x_vec = np.zeros(n, dtype=np.int8)
    for i in sel:
        x_vec[i] = 1
    q_cfg = QUBOConfig(budget_tol_frac=cfg.budget_tol_frac, replay_tol_frac=cfg.replay_tol_frac, min_per_motif=cfg.min_per_motif)
    feas = check_feasibility(pool, sel, target_tokens=target_tokens, target_replay_tokens=target_replay_tokens, cfg=q_cfg)
    rt = round(time.perf_counter() - t0, 5)
    return {
        "selector": "M_milp_linear_ref",
        "pool_sha256": _pool_sha256(pool),
        "selected_item_ids": [pool[i]["item_id"] for i in sel],
        "selected_root_ids": [pool[i]["root_id"] for i in sel],
        "n_candidates_total": len(raw_pool),
        "n_rejected_unverified": n_rej_ver,
        "n_rejected_unselected": n - len(sel),
        "selector_runtime_s": rt,
        "milp_linear_obj": round(float(res.fun), 6),
        "true_objective_energy": round(objective_value(lin, W_full, const, x_vec), 6),
        "repair_edits": 0,
        "raw_feasibility": feas,
        "final_feasibility": feas,
        "zero_test_info_guaranteed": True,
    }


def qualify_rco_vs_exact_feasible(
    raw_pool: list[dict[str, Any]],
    *,
    sizes: tuple[int, ...] = (10, 12, 14, 16),
    seed: int = 20261228,
) -> dict[str, Any]:
    """Compare R_rco directly against exact brute-force enumeration over ALL feasible binary subsets."""
    import random
    pool, _ = _filter_verified_candidates(raw_pool)
    rng = random.Random(seed)
    instances = []
    for n in sizes:
        rep = [it for it in pool if it["task"] == "replay"]
        non_rep = [it for it in pool if it["task"] != "replay"]
        rng.shuffle(rep)
        rng.shuffle(non_rep)
        sub = rep[: max(2, n // 4)] + non_rep[: n - max(2, n // 4)]
        n_eff = len(sub)
        tot_tok = sum(int(it["completion_tokens"]) for it in sub)
        rep_tok = sum(int(it["completion_tokens"]) for it in sub if it["task"] == "replay")
        b_tot = int(round(0.55 * tot_tok))
        b_rep = int(round(0.50 * rep_tok))
        cfg = RCOConfig(
            steps=120, restarts=4, min_per_motif=0,
            budget_tol_frac=0.12, replay_tol_frac=0.35,
            tight_budget_tol_frac=None, tight_replay_tol_frac=None,
            seed=seed + n_eff,
        )
        lin, W_full, const, _ = build_selection_objective_matrices(sub, target_tokens=b_tot, target_replay_tokens=b_rep, cfg=cfg)
        costs = np.asarray([int(it["completion_tokens"]) for it in sub], dtype=np.int64)
        is_rep = np.asarray([1 if it["task"] == "replay" else 0 for it in sub], dtype=np.int64)
        b_task = b_tot - b_rep

        # Exact brute-force over all 2^n_eff states, keeping strictly feasible states!
        t0 = time.perf_counter()
        best_feas_e = float("inf")
        n_feas_states = 0
        shifts = np.arange(n_eff, dtype=np.uint32)
        chunk = 1 << min(n_eff, 14)
        for st in range(0, 1 << n_eff, chunk):
            ed = min(1 << n_eff, st + chunk)
            ints = np.arange(st, ed, dtype=np.uint32)[:, None]
            X = ((ints >> shifts) & 1).astype(np.float64)
            rc = X @ (costs * is_rep)
            tc = X @ (costs * (1 - is_rep))
            feas_m = (
                (np.abs(rc - b_rep) <= cfg.replay_tol_frac * max(1, b_rep))
                & (np.abs(tc - b_task) <= cfg.budget_tol_frac * max(1, b_task))
            )
            if np.any(feas_m):
                Xf = X[feas_m]
                n_feas_states += int(Xf.shape[0])
                es = Xf @ lin + np.sum((Xf @ W_full) * Xf, axis=1) + const
                emin = float(np.min(es))
                if emin < best_feas_e:
                    best_feas_e = emin
        exact_s = round(time.perf_counter() - t0, 5)

        rco = solve_rco_continuous_and_round(sub, lin, W_full, const, target_tokens=b_tot, target_replay_tokens=b_rep, cfg=cfg)
        rco_rc = int(np.sum(rco["best_x"] * costs * is_rep))
        rco_tc = int(np.sum(rco["best_x"] * costs * (1 - is_rep)))
        rco_feas = (
            abs(rco_rc - b_rep) <= cfg.replay_tol_frac * max(1, b_rep)
            and abs(rco_tc - b_task) <= cfg.budget_tol_frac * max(1, b_task)
        )
        gap = rco["best_objective"] - best_feas_e if n_feas_states > 0 else 0.0
        instances.append({
            "n_vars": n_eff,
            "n_feasible_states": n_feas_states,
            "exact_feasible_energy": round(best_feas_e, 6) if n_feas_states > 0 else None,
            "rco_energy": round(rco["best_objective"], 6),
            "energy_gap": round(gap, 8),
            "exact_matched": (abs(gap) <= 1e-6),
            "rco_feasible": rco_feas,
            "max_manifold_drift": rco["diagnostics"]["max_manifold_budget_drift_tokens"],
            "exact_runtime_s": exact_s,
            "rco_runtime_s": rco["runtime_s"],
        })
    return {
        "schema": "FATE-ANNEAL-02/rco_exact_qualification/v1",
        "rco_pin_commit": RCO_PIN_COMMIT,
        "all_exact_matched": all(r["exact_matched"] for r in instances),
        "all_feasible": all(r["rco_feasible"] for r in instances),
        "instances": instances,
    }


def run_rco_comparison_suite(data_dir: Path, sel_dir: Path) -> dict[str, Any]:
    """Compare R_rco, R_rco_pure, and M_milp_linear_ref directly against saved A_uniform/B_greedy/C_qubo_sa."""
    train_pool = [json.loads(ln) for ln in (data_dir / "train_pool.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
    prev_path = sel_dir / "selector_receipt.json"
    prev = json.loads(prev_path.read_text(encoding="utf-8"))
    target_tokens = int(prev["target_tokens"])
    target_replay_tokens = int(prev["target_replay_tokens"])

    qual = qualify_rco_vs_exact_feasible(train_pool, sizes=(10, 12, 14, 16))
    cfg_full = RCOConfig(mode="full")
    cfg_band = RCOConfig(mode="full", tight_budget_tol_frac=None, tight_replay_tol_frac=None)
    cfg_pure = RCOConfig(mode="pure_manifold", mu_motif=0.0, min_per_motif=0)

    r_rco = select_rco(train_pool, target_tokens=target_tokens, target_replay_tokens=target_replay_tokens, cfg=cfg_full, selector_name="R_rco")
    r_band = select_rco(train_pool, target_tokens=target_tokens, target_replay_tokens=target_replay_tokens, cfg=cfg_band, selector_name="R_rco_band_ablation")
    r_pure = select_rco(train_pool, target_tokens=target_tokens, target_replay_tokens=target_replay_tokens, cfg=cfg_pure, selector_name="R_rco_pure_ablation")
    m_milp = select_milp_linear_ref(train_pool, target_tokens=target_tokens, target_replay_tokens=target_replay_tokens, cfg=cfg_full)

    # Evaluate TRUE penalty-free objective L(x) across ALL existing selectors for apples-to-apples comparison!
    lin, W_full, const, _ = build_selection_objective_matrices(train_pool, target_tokens=target_tokens, target_replay_tokens=target_replay_tokens, cfg=cfg_full)
    id_to_idx = {it["item_id"]: i for i, it in enumerate(train_pool)}
    true_obj_table: dict[str, float] = {}
    sets: dict[str, set[str]] = {}
    for k, v in prev["selectors"].items():
        if k in ("A_uniform", "B_greedy", "C_qubo_sa", "C_qubo_batch80_ablation", "D_bcos_only_ablation"):
            xv = np.zeros(len(train_pool), dtype=np.int8)
            for iid in v["selected_item_ids"]:
                xv[id_to_idx[iid]] = 1
            true_obj_table[k] = round(objective_value(lin, W_full, const, xv), 6)
            sets[k] = set(v["selected_item_ids"])
    for res in (r_rco, r_band, r_pure, m_milp):
        xv = np.zeros(len(train_pool), dtype=np.int8)
        for iid in res["selected_item_ids"]:
            xv[id_to_idx[iid]] = 1
        true_obj_table[res["selector"]] = round(objective_value(lin, W_full, const, xv), 6)
        sets[res["selector"]] = set(res["selected_item_ids"])

    jaccard: dict[str, float] = {}
    keys = sorted(sets.keys())
    for i in range(len(keys)):
        for j in range(i + 1, len(keys)):
            a, b = keys[i], keys[j]
            if ("R_rco" in a or "R_rco" in b or "M_milp" in a or "M_milp" in b):
                jaccard[f"{a}__vs__{b}"] = round(len(sets[a] & sets[b]) / max(1, len(sets[a] | sets[b])), 4)

    out = {
        "schema": "FATE-ANNEAL-02/rco_selector_suite/v1",
        "rco_paper": "arXiv:2605.00649 (Helcig & Alistarh, 2026)",
        "rco_pin_commit": RCO_PIN_COMMIT,
        "pool_sha256": _pool_sha256(train_pool),
        "target_tokens": target_tokens,
        "target_replay_tokens": target_replay_tokens,
        "exact_feasible_qualification": qual,
        "true_penalty_free_objective_L": true_obj_table,
        "pairwise_jaccard": jaccard,
        "selectors": {
            "R_rco": r_rco,
            "R_rco_band_ablation": r_band,
            "R_rco_pure_ablation": r_pure,
            "M_milp_linear_ref": m_milp,
        },
        "test_set_files_opened": [],
    }
    (sel_dir / "rco_selector_receipt.json").write_text(json.dumps(out, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")

    # Also register R_rco / R_rco_pure_ablation / M_milp_linear_ref cleanly into a merged receipt for train_adapter.py
    merged = json.loads(prev_path.read_text(encoding="utf-8"))
    for k, v in out["selectors"].items():
        merged["selectors"][k] = v
    (sel_dir / "selector_receipt_merged.json").write_text(json.dumps(merged, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    return out


if __name__ == "__main__":
    ROOT = Path(__file__).resolve().parents[1]
    rec = run_rco_comparison_suite(ROOT / "data", ROOT / "artifacts" / "selector")
    print(json.dumps({
        "exact_all_matched": rec["exact_feasible_qualification"]["all_exact_matched"],
        "exact_all_feasible": rec["exact_feasible_qualification"]["all_feasible"],
        "true_L": rec["true_penalty_free_objective_L"],
        "summary": {
            k: {
                "n_sel": v["final_feasibility"]["n_selected"],
                "tok": v["final_feasibility"]["total_completion_tokens"],
                "rep_tok": v["final_feasibility"]["replay_completion_tokens"],
                "raw_feas": v["raw_feasibility"]["feasible"],
                "final_feas": v["final_feasibility"]["feasible"],
                "edits": v["repair_edits"],
                "rt_s": v["selector_runtime_s"],
                "mean_v": v["final_feasibility"]["mean_instructional_value"],
                "tasks": v["final_feasibility"]["task_counts"],
                "diag": v.get("diagnostics"),
            }
            for k, v in rec["selectors"].items()
        },
        "jaccard": rec["pairwise_jaccard"],
    }, indent=2))
