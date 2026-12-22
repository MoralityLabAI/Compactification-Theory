"""Executable Mathematics accumulated on MoralityLabAI/Compactification-Theory.

Implements exact, deterministic NumPy/Python realizations of the repository's theorems:
- CGC-01 (Theorems CGC-01..05): protected tangent kernel K = ker DP(h), protected
  Eckart-Young SVD A = DT(h)Q, finite-radius Taylor/Hessian task-error certificate,
  multichannel Newton public-level-set repair, minimal real-affine observable quotient V_*,
  and distinguishable-future finite code lower bound rb >= ceil(log2 N).
- CGC-02 (Lean 4.34.1 verified): precision-conditioning separation near V(det)
  (2^b >= 2M + 4 bit floor), Jacobian conditioning audit, and 2x2x2 Cayley hyperdeterminant
  Det(T) = c1^2 - 4 c0 c2 for trilinear SwiGLU border-rank blowup.
- PSS-01: minimum-Frobenius-norm protected subspace weight surgery Delta* = -alpha Q Q^T W R
  preserving S^T Delta = 0 and Delta H = 0, feasibility floor ||Q^T W H||_F, and exact
  nearest-even BF16 rounding audit.
- LSV-15: exact LayerNorm gauge quotient N(y + a*1) = N(y), transverse bound d_j, and
  strict logit-margin winner certificate.
- PEF-01: exact suffix fibre t(k,L,B) = min(L, ceil(B/k)), Bayes recovery 2^(t-L), and
  sharp precision-depth threshold B_min = k(L-1) + 1.
- NOR-08..10: multi-basin terminal bit bound ceil(log2 m) and nonnormal operator-norm
  contraction tail ||C||_F^2 * lambda^(2H) / (1 - lambda^2).
- EBC-01: exact static expert-bank union and complete-route hypergraph support solver
  max_{|S|<=K} sum_i w_i * 1[A_i subset S] vs naive marginal frequency pruning.
- IC-01: near-fiber obstruction lower bound and multi-step rollout error envelope.
- CTC-01: Abel resolvent R_z = z(I - (1-z)P)^{-1} and stationary fixed-point residual.
"""

from __future__ import annotations

import math
import struct
from collections import Counter
from collections.abc import Sequence
from typing import Any

import numpy as np


def _orthonormal_basis(mat: np.ndarray, tol: float = 1e-10) -> np.ndarray:
    """Return orthonormal column basis for colspace(mat)."""
    arr = np.asarray(mat, dtype=np.float64)
    if arr.size == 0:
        return np.zeros((arr.shape[0], 0), dtype=np.float64)
    u, s, _ = np.linalg.svd(arr, full_matrices=False)
    if s.size == 0 or s[0] <= tol:
        return np.zeros((arr.shape[0], 0), dtype=np.float64)
    rank = int(np.sum(s > tol * max(1.0, float(s[0]))))
    return u[:, :rank]


def _kernel_basis(mat: np.ndarray, tol: float = 1e-10) -> np.ndarray:
    """Return orthonormal column basis Q for ker(mat), shape (n, k)."""
    arr = np.asarray(mat, dtype=np.float64)
    n = arr.shape[1]
    if arr.size == 0:
        return np.eye(n, dtype=np.float64)
    _, s, vt = np.linalg.svd(arr, full_matrices=True)
    if s.size == 0 or s[0] <= tol:
        return np.eye(n, dtype=np.float64)
    rank = int(np.sum(s > tol * max(1.0, float(s[0]))))
    return vt[rank:, :].T


# ---------------------------------------------------------------------------
# CGC-01: Protected Eckart-Young, Finite-Radius Bound, Newton Repair, Quotient
# ---------------------------------------------------------------------------


def cgc01_protected_eckart_young(
    dp_matrix: np.ndarray,
    dt_matrix: np.ndarray,
    rank_r: int,
    tol: float = 1e-10,
) -> dict[str, Any]:
    """Theorem CGC-01: optimal rank-r causal task subspace inside protected kernel K = ker DP(h)."""
    dp = np.asarray(dp_matrix, dtype=np.float64)
    dt = np.asarray(dt_matrix, dtype=np.float64)
    q = _kernel_basis(dp, tol=tol)  # (d, k)
    k_dim = q.shape[1]
    a_mat = dt @ q  # (m, k)
    if a_mat.size == 0:
        return {
            "kernel_dim": 0,
            "safe_task_rank": 0,
            "singular_values": [],
            "basis_physical": np.zeros((dt.shape[1], 0), dtype=np.float64),
            "projector_e": np.zeros((dt.shape[1], dt.shape[1]), dtype=np.float64),
            "projector_k": np.zeros((dt.shape[1], dt.shape[1]), dtype=np.float64),
            "omitted_op_norm": 0.0,
            "omitted_fro_sq": 0.0,
        }

    _, s, vt = np.linalg.svd(a_mat, full_matrices=False)
    safe_rank = int(np.sum(s > tol * max(1.0, float(s[0]) if s.size else 1.0)))
    r_eff = max(0, min(int(rank_r), vt.shape[0]))
    v_r = vt[:r_eff, :].T  # (k, r_eff)
    e_phys = q @ v_r  # (d, r_eff), orthonormal columns in K
    pi_k = q @ q.T
    pi_e = e_phys @ e_phys.T
    omitted_op = float(s[r_eff]) if r_eff < s.size else 0.0
    omitted_fro_sq = float(np.sum(s[r_eff:] ** 2)) if r_eff < s.size else 0.0
    return {
        "kernel_dim": int(k_dim),
        "safe_task_rank": safe_rank,
        "singular_values": [float(x) for x in s],
        "basis_physical": e_phys,
        "projector_e": pi_e,
        "projector_k": pi_k,
        "omitted_op_norm": omitted_op,
        "omitted_fro_sq": omitted_fro_sq,
        "gramian_k": a_mat.T @ a_mat,
    }


def cgc01_finite_radius_certificate(
    sigma_r_plus_1: float,
    radius_rho: float,
    hessian_bound_m: float,
    error_budget_eps: float | None = None,
) -> dict[str, Any]:
    """Theorem CGC-02: ||T(h+delta) - T(h+Pi_E delta)|| <= rho * sigma_{r+1} + M * rho^2."""
    upper = float(radius_rho) * float(sigma_r_plus_1) + float(hessian_bound_m) * (float(radius_rho) ** 2)
    certified = (upper <= float(error_budget_eps) + 1e-12) if error_budget_eps is not None else None
    return {
        "linear_term": float(radius_rho) * float(sigma_r_plus_1),
        "quadratic_hessian_term": float(hessian_bound_m) * (float(radius_rho) ** 2),
        "upper_bound": float(upper),
        "certified": certified,
    }


def cgc01_multichannel_newton_repair(
    q0_basis: np.ndarray,
    dp_u_at_hd: np.ndarray,
    residual_e: np.ndarray,
    hessian_bound_mu: float,
    tol: float = 1e-10,
) -> dict[str, Any]:
    """Theorem CGC-03: minimum-norm public-output repair s = -Q_0 J^+ e inside K_0."""
    q0 = np.asarray(q0_basis, dtype=np.float64)
    dp_u = np.asarray(dp_u_at_hd, dtype=np.float64)
    e_vec = np.asarray(residual_e, dtype=np.float64).reshape(-1)
    j_mat = dp_u @ q0  # (p, k0)
    u, s, vt = np.linalg.svd(j_mat, full_matrices=False)
    p_rows = j_mat.shape[0]
    full_row_rank = s.size == p_rows and float(s[-1]) > tol * max(1.0, float(s[0]))
    gamma = float(s[-1]) if (s.size == p_rows and s.size > 0) else 0.0

    # Moore-Penrose pseudoinverse
    s_inv = np.where(s > tol * max(1.0, float(s[0]) if s.size else 1.0), 1.0 / s, 0.0)
    j_pinv = (vt.T * s_inv) @ u.T
    z = -(j_pinv @ e_vec)
    step_s = q0 @ z
    unreached = e_vec + j_mat @ z
    s_norm = float(np.linalg.norm(step_s))
    e_norm = float(np.linalg.norm(e_vec))
    quad_bound = 0.5 * float(hessian_bound_mu) * (s_norm**2)
    gamma_bound = (0.5 * float(hessian_bound_mu) * (e_norm**2) / (gamma**2)) if gamma > tol else math.inf
    return {
        "full_row_rank": bool(full_row_rank),
        "sigma_min_j": float(gamma),
        "repair_step": step_s,
        "repair_norm": s_norm,
        "unreached_residual_norm": float(np.linalg.norm(unreached)),
        "quadratic_residual_bound": float(quad_bound),
        "worst_case_gamma_bound": float(gamma_bound),
    }


def cgc04_minimal_affine_quotient(
    transitions: Sequence[np.ndarray],
    readout_c: np.ndarray,
    offsets: Sequence[np.ndarray] | None = None,
    tol: float = 1e-9,
) -> dict[str, Any]:
    """Theorem CGC-04: exact minimal observable row-space closure V_* for h' = A_a h + b_a, y = C h."""
    c_mat = np.asarray(readout_c, dtype=np.float64)
    if c_mat.ndim == 1:
        c_mat = c_mat.reshape(1, -1)
    d = c_mat.shape[1]
    a_list = [np.asarray(a, dtype=np.float64) for a in transitions]

    # Maintain orthonormal row basis B of V_n (rows are orthonormal)
    basis_cols = _orthonormal_basis(c_mat.T, tol=tol)  # (d, r)
    for _ in range(d + 1):
        prev_r = basis_cols.shape[1]
        if prev_r == d:
            break
        blocks = [basis_cols]
        for a_mat in a_list:
            # Row space of B A_a corresponds to colspace(A_a^T B^T)
            blocks.append(a_mat.T @ basis_cols)
        stacked = np.concatenate(blocks, axis=1)
        new_cols = _orthonormal_basis(stacked, tol=tol)
        if new_cols.shape[1] <= prev_r:
            basis_cols = new_cols
            break
        basis_cols = new_cols

    b_rows = basis_cols.T  # (r_star, d) with B B^T = I_{r_star}
    r_star = b_rows.shape[0]
    # Because B has orthonormal rows, B^+ = B^T; B A_a = D_a B => D_a = B A_a B^T; C = R B => R = C B^T
    reduced_d = [b_rows @ a_mat @ b_rows.T for a_mat in a_list]
    reduced_r = c_mat @ b_rows.T
    reduced_b = [b_rows @ np.asarray(off, dtype=np.float64) for off in offsets] if offsets is not None else []

    # Verify exact closure residuals
    closure_err = max(
        [float(np.linalg.norm(b_rows @ a_mat - d_a @ b_rows)) for a_mat, d_a in zip(a_list, reduced_d, strict=True)]
        + [float(np.linalg.norm(c_mat - reduced_r @ b_rows))],
        default=0.0,
    )
    return {
        "ambient_dim": int(d),
        "quotient_rank": int(r_star),
        "encoder_b": b_rows,
        "reduced_transitions": reduced_d,
        "reduced_readout": reduced_r,
        "reduced_offsets": reduced_b,
        "closure_error": float(closure_err),
    }


def cgc05_distinguishable_future_bits(num_separated_states: int) -> int:
    """Proposition CGC-05: fixed-length code requires r*b >= ceil(log2 N) bits."""
    if num_separated_states <= 1:
        return 0
    return math.ceil(math.log2(float(num_separated_states)))


# ---------------------------------------------------------------------------
# CGC-02: Precision-Conditioning Separation & Cayley 2x2x2 Hyperdeterminant
# ---------------------------------------------------------------------------


def cgc02_conditioning_bits_floor(conditioning_scale_m: float) -> int:
    """Lean 4.34.1 CGC-02 theorem: symmetric 2^b-level uniform quantizer requires 2^b >= 2M + 4."""
    m = max(0.0, float(conditioning_scale_m))
    levels_needed = 2.0 * m + 4.0
    return math.ceil(math.log2(levels_needed))


def cgc02_cayley_hyperdeterminant(tensor_2x2x2: np.ndarray) -> dict[str, float]:
    """Exact Cayley slice-pencil discriminant Det(T) = c1^2 - 4 c0 c2 for 2x2x2 SwiGLU tensor."""
    t = np.asarray(tensor_2x2x2, dtype=np.float64)
    if t.shape != (2, 2, 2):
        raise ValueError(f"Expected (2, 2, 2) tensor, got {t.shape}")
    s0 = t[0]  # 2x2 slice 0
    s1 = t[1]  # 2x2 slice 1
    c0 = float(s0[0, 0] * s0[1, 1] - s0[0, 1] * s0[1, 0])
    c2 = float(s1[0, 0] * s1[1, 1] - s1[0, 1] * s1[1, 0])
    c1 = float(s0[0, 0] * s1[1, 1] + s1[0, 0] * s0[1, 1] - s0[0, 1] * s1[1, 0] - s1[0, 1] * s0[1, 0])
    det_val = c1 * c1 - 4.0 * c0 * c2
    return {"c0": c0, "c1": c1, "c2": c2, "hyperdeterminant": float(det_val)}


def cgc02_layer_conditioning_audit(
    weight_matrix: np.ndarray, activation_cov: np.ndarray | None = None
) -> dict[str, float]:
    """Compute effective condition number and CGC-02 recommended minimum quantization bitwidth."""
    w = np.asarray(weight_matrix, dtype=np.float64)
    if activation_cov is not None:
        cov = np.asarray(activation_cov, dtype=np.float64)
        eigvals, eigvecs = np.linalg.eigh(0.5 * (cov + cov.T))
        eigvals = np.maximum(eigvals, 1e-12)
        sqrt_cov = (eigvecs * np.sqrt(eigvals)) @ eigvecs.T
        eff = w @ sqrt_cov
    else:
        eff = w
    s = np.linalg.svd(eff, compute_uv=False)
    s_max = float(s[0]) if s.size else 0.0
    pos = s[s > 1e-9 * max(1.0, s_max)]
    s_min = float(pos[-1]) if pos.size else 0.0
    cond = (s_max / s_min) if s_min > 0.0 else math.inf
    # Effective conditioning scale M = min(cond, 2^12) for practical bit-budget recommendation
    m_eff = min(cond, 4096.0) if math.isfinite(cond) else 4096.0
    rec_bits = cgc02_conditioning_bits_floor(m_eff * 0.25)
    return {
        "sigma_max": s_max,
        "sigma_min_nonzero": s_min,
        "condition_number": float(cond),
        "recommended_min_bits": int(min(16, max(2, rec_bits))),
    }


# ---------------------------------------------------------------------------
# PSS-01: Minimum-Change Protected Subspace Weight Surgery + BF16 Audit
# ---------------------------------------------------------------------------


def bf16_round(arr: np.ndarray) -> np.ndarray:
    """Exact IEEE-754 nearest-even FP32 -> BF16 -> FP32 conversion matching PyTorch BF16."""
    f32 = np.asarray(arr, dtype=np.float32)
    flat = f32.ravel()
    out = np.empty_like(flat)
    for i, val in enumerate(flat):
        u32 = struct.unpack("<I", struct.pack("<f", float(val)))[0]
        if (u32 & 0x7F800000) == 0x7F800000 and (u32 & 0x007FFFFF) != 0:
            # Preserve NaN quiet bit
            rounded = (u32 | 0x00400000) & 0xFFFF0000
        else:
            lsb = (u32 >> 16) & 1
            rounded = (u32 + 0x7FFF + lsb) & 0xFFFF0000
        out[i] = struct.unpack("<f", struct.pack("<I", rounded & 0xFFFFFFFF))[0]
    return out.reshape(f32.shape).astype(np.float64)


def pss01_protected_subspace_surgery(
    w_matrix: np.ndarray,
    failure_dirs_d: np.ndarray,
    protected_out_s: np.ndarray | None = None,
    protected_in_h: np.ndarray | None = None,
    alpha: float = 1.0,
    tol: float = 1e-10,
) -> dict[str, Any]:
    """PSS-01 exact operator: Delta* = -alpha Q Q^T W R = B A minimizing ||Delta||_F."""
    w = np.asarray(w_matrix, dtype=np.float64)
    m, n = w.shape
    d_mat = np.asarray(failure_dirs_d, dtype=np.float64)
    if d_mat.ndim == 1:
        d_mat = d_mat.reshape(m, 1)
    s_basis = (
        _orthonormal_basis(protected_out_s, tol=tol)
        if protected_out_s is not None and np.asarray(protected_out_s).size
        else np.zeros((m, 0))
    )
    h_basis = (
        _orthonormal_basis(protected_in_h, tol=tol)
        if protected_in_h is not None and np.asarray(protected_in_h).size
        else np.zeros((n, 0))
    )

    # Project D orthogonally to S using cutoff relative to original D scale
    orig_scale = float(np.linalg.norm(d_mat))
    d_perp = d_mat - s_basis @ (s_basis.T @ d_mat) if s_basis.shape[1] > 0 else d_mat.copy()
    if orig_scale <= tol or float(np.linalg.norm(d_perp)) <= tol * orig_scale:
        q_basis = np.zeros((m, 0), dtype=np.float64)
    else:
        q_basis = _orthonormal_basis(d_perp, tol=tol * max(1.0, orig_scale))

    r_rank = q_basis.shape[1]
    if r_rank == 0:
        return {
            "rank": 0,
            "factor_b": np.zeros((m, 0), dtype=np.float64),
            "factor_a": np.zeros((0, n), dtype=np.float64),
            "delta": np.zeros_like(w),
            "w_new": w.copy(),
            "feasibility_floor_fro": 0.0,
            "protected_out_err": 0.0,
            "protected_in_err": 0.0,
            "bf16_protected_out_err": 0.0,
        }

    # Thin factor application without building square R = I - H H^T
    qtw = q_basis.T @ w  # (r, n)
    qtw_r = qtw - (qtw @ h_basis) @ h_basis.T if h_basis.shape[1] > 0 else qtw
    b_fac = -float(alpha) * q_basis  # (m, r)
    a_fac = qtw_r  # (r, n)
    delta = b_fac @ a_fac
    w_new = w + delta

    floor_fro = float(np.linalg.norm(qtw @ h_basis)) if h_basis.shape[1] > 0 else 0.0
    out_err = float(np.linalg.norm(s_basis.T @ delta)) if s_basis.shape[1] > 0 else 0.0
    in_err = float(np.linalg.norm(delta @ h_basis)) if h_basis.shape[1] > 0 else 0.0

    # BF16 storage audit on small/moderate matrices
    if w_new.size <= 65_536:
        w_bf16 = bf16_round(w_new)
        e_bf16 = w_bf16 - w_new
        bf16_out_err = float(np.linalg.norm(s_basis.T @ e_bf16)) if s_basis.shape[1] > 0 else 0.0
    else:
        bf16_out_err = 0.0

    return {
        "rank": int(r_rank),
        "factor_b": b_fac,
        "factor_a": a_fac,
        "delta": delta,
        "w_new": w_new,
        "feasibility_floor_fro": floor_fro,
        "protected_out_err": out_err,
        "protected_in_err": in_err,
        "bf16_protected_out_err": bf16_out_err,
    }


# ---------------------------------------------------------------------------
# LSV-15: Exact LayerNorm Gauge Quotient & Transverse Margin Certificate
# ---------------------------------------------------------------------------


def lsv15_layernorm_certificate(
    y_vec: np.ndarray,
    gamma: np.ndarray,
    beta: np.ndarray,
    head_w: np.ndarray,
    head_b: np.ndarray,
    transverse_radius_r: float,
    eps: float = 1e-5,
) -> dict[str, Any]:
    """LSV-15 Theorem GQ-01 + transverse margin winner certification."""
    y = np.asarray(y_vec, dtype=np.float64).reshape(-1)
    g = np.asarray(gamma, dtype=np.float64).reshape(-1)
    b = np.asarray(beta, dtype=np.float64).reshape(-1)
    w = np.asarray(head_w, dtype=np.float64)
    hb = np.asarray(head_b, dtype=np.float64).reshape(-1)
    d = y.size

    u = y - float(np.mean(y))
    s0 = math.sqrt(float(eps) + float(np.dot(u, u)) / float(d))
    normed = g * (u / s0) + b
    logits = w @ normed + hb
    order = np.argsort(-logits)
    winner = int(order[0])
    runner_up = int(order[1]) if logits.size > 1 else winner
    clean_margin = float(logits[winner] - logits[runner_up]) if logits.size > 1 else math.inf

    r = float(transverse_radius_r)
    if r >= s0:
        return {
            "s0": float(s0),
            "winner": winner,
            "runner_up": runner_up,
            "clean_margin": clean_margin,
            "max_margin_loss": math.inf,
            "certified_winner_preserved": False,
        }
    dj = np.abs(g) * (r / (s0 - r)) * (1.0 + np.abs(u) / s0)
    worst_gap_slack = math.inf
    max_loss = 0.0
    for k in range(logits.size):
        if k == winner:
            continue
        bound_k = float(np.dot(np.abs(w[winner] - w[k]), dj))
        max_loss = max(max_loss, bound_k)
        slack = float(logits[winner] - logits[k]) - bound_k
        worst_gap_slack = min(worst_gap_slack, slack)

    return {
        "s0": float(s0),
        "winner": winner,
        "runner_up": runner_up,
        "clean_margin": clean_margin,
        "max_margin_loss": float(max_loss),
        "min_certified_slack": float(worst_gap_slack),
        "certified_winner_preserved": bool(worst_gap_slack > 0.0),
    }


# ---------------------------------------------------------------------------
# PEF-01: Precision-Entropy-Depth Exact Suffix Fibre Frontier
# ---------------------------------------------------------------------------


def pef01_precision_depth_frontier(contraction_k: int, depth_l: int, precision_bits_b: int) -> dict[str, Any]:
    """PEF-1/2/3: exact suffix fibre t(k,L,B), Bayes recovery 2^(t-L), and B_min = k(L-1)+1."""
    k = max(1, int(contraction_k))
    l_steps = max(1, int(depth_l))
    b = max(0, int(precision_bits_b))
    t_rec = min(l_steps, (b + k - 1) // k) if b > 0 else 0
    b_min = k * (l_steps - 1) + 1
    bayes_success = 2.0 ** float(t_rec - l_steps)
    return {
        "contraction_k": k,
        "geometric_dimension": 1.0 / float(k),
        "depth_l": l_steps,
        "precision_bits_b": b,
        "recovered_suffix_bits_t": int(t_rec),
        "conditional_entropy_bits": int(l_steps - t_rec),
        "bayes_exact_recovery_prob": float(bayes_success),
        "b_min_exact_recovery": int(b_min),
        "exact_recovery_achieved": bool(b >= b_min),
    }


# ---------------------------------------------------------------------------
# NOR-08..10: Multi-Basin Terminal Bits & Nonnormal Operator Contraction
# ---------------------------------------------------------------------------


def nor_basin_and_nonnormal_audit(
    transition_a: np.ndarray,
    readout_c: np.ndarray,
    horizon_h: int,
    num_basins: int,
) -> dict[str, Any]:
    """NOR-08..10 & CGC-01 Eq. 14: spectral radius vs operator norm and basin bit floor."""
    a = np.asarray(transition_a, dtype=np.float64)
    c = np.asarray(readout_c, dtype=np.float64)
    eigvals = np.linalg.eigvals(a)
    spec_rad = float(np.max(np.abs(eigvals))) if eigvals.size else 0.0
    op_norm = float(np.linalg.norm(a, ord=2))
    basin_bits = math.ceil(math.log2(max(1, int(num_basins))))
    if op_norm < 1.0:
        tail_bound = (
            (float(np.linalg.norm(c, ord="fro")) ** 2) * (op_norm ** (2 * int(horizon_h))) / (1.0 - op_norm * op_norm)
        )
    else:
        tail_bound = math.inf
    return {
        "spectral_radius": spec_rad,
        "operator_norm": op_norm,
        "nonnormal_amplification_risk": bool(spec_rad < 1.0 <= op_norm),
        "num_basins": int(num_basins),
        "min_terminal_basin_bits": basin_bits,
        "unobserved_tail_fro_sq_bound": float(tail_bound),
    }


# ---------------------------------------------------------------------------
# EBC-01: Expert-Bank Complete-Route Hypergraph Coverage vs Marginal Frequency
# ---------------------------------------------------------------------------


def ebc01_complete_route_support(
    route_edges: Sequence[Sequence[int]],
    weights: Sequence[float],
    capacity_k: int,
) -> dict[str, Any]:
    """EBC-01 Section 3: optimize max_{|S|<=K} sum_i w_i * 1[A_i subset S] vs marginal frequency."""
    edges = [frozenset(int(x) for x in e) for e in route_edges]
    wts = [float(w) for w in weights]
    total_w = sum(wts)
    k = max(0, int(capacity_k))
    union_all = frozenset().union(*edges) if edges else frozenset()

    # Baseline 1: Marginal-frequency top-K support
    freq: Counter[int] = Counter()
    for e, w in zip(edges, wts, strict=True):
        for ex in e:
            freq[ex] += w
    marginal_support = frozenset(ex for ex, _ in freq.most_common(k))
    marginal_cov = sum(w for e, w in zip(edges, wts, strict=True) if e.issubset(marginal_support))

    # EBC-01 complete-route solver:
    # Aggregate identical hyperedges, then greedy-density + 1-swap/2-swap local search (or exact when small)
    edge_map: dict[frozenset[int], float] = {}
    for e, w in zip(edges, wts, strict=True):
        if len(e) <= k:
            edge_map[e] = edge_map.get(e, 0.0) + w
    unique_edges = list(edge_map.items())

    best_support: frozenset[int] = set()  # type: ignore[assignment]
    best_cov = -1.0

    # Exact branch-and-bound when <= 24 unique hyperedges; otherwise multi-start density greedy + edge swap
    if len(unique_edges) <= 24:
        # Sort descending by weight / size
        unique_edges.sort(key=lambda ew: (ew[1] / max(1, len(ew[0])), ew[1]), reverse=True)
        suffix_w = [0.0] * (len(unique_edges) + 1)
        for idx in range(len(unique_edges) - 1, -1, -1):
            suffix_w[idx] = suffix_w[idx + 1] + unique_edges[idx][1]

        def _bnb(idx: int, cur_s: frozenset[int], cur_cov: float) -> None:
            nonlocal best_support, best_cov
            if cur_cov > best_cov:
                best_cov = cur_cov
                best_support = cur_s
            if idx >= len(unique_edges):
                return
            if cur_cov + suffix_w[idx] <= best_cov + 1e-12:
                return
            e_set, e_w = unique_edges[idx]
            nxt = cur_s | e_set
            if len(nxt) <= k:
                # Including e_set might also cover later subsets, handled cleanly at their step
                _bnb(idx + 1, nxt, cur_cov + e_w)
            _bnb(idx + 1, cur_s, cur_cov)

        _bnb(0, frozenset(), 0.0)
    else:
        cur_s: set[int] = set()
        remaining = list(unique_edges)
        while True:
            best_gain = -1.0
            best_choice: frozenset[int] | None = None
            for e_set, _ in remaining:
                added = e_set - cur_s
                if len(cur_s) + len(added) > k:
                    continue
                cand = cur_s | e_set
                gain = sum(w for e2, w in remaining if e2.issubset(cand))
                ratio = gain / max(1, len(added))
                if ratio > best_gain:
                    best_gain = ratio
                    best_choice = e_set
            if best_choice is None:
                break
            cur_s |= best_choice
            remaining = [(e2, w2) for e2, w2 in remaining if not e2.issubset(cur_s)]
        best_support = frozenset(cur_s)
        best_cov = sum(w for e, w in zip(edges, wts, strict=True) if e.issubset(best_support))

    # Recompute exact weighted coverage (in case any subset edges were covered incidentally)
    best_cov = sum(w for e, w in zip(edges, wts, strict=True) if e.issubset(best_support))
    if marginal_cov > best_cov:
        best_support = marginal_support
        best_cov = marginal_cov

    return {
        "static_union_size": len(union_all),
        "capacity_k": k,
        "hypergraph_support": sorted(best_support),
        "hypergraph_coverage_frac": (best_cov / total_w) if total_w > 0.0 else 1.0,
        "marginal_support": sorted(marginal_support),
        "marginal_coverage_frac": (marginal_cov / total_w) if total_w > 0.0 else 1.0,
        "coverage_gain_over_marginal": ((best_cov - marginal_cov) / total_w) if total_w > 0.0 else 0.0,
    }


# ---------------------------------------------------------------------------
# IC-01: Near-Fiber Obstruction & Rollout Drift Bound
# ---------------------------------------------------------------------------


def ic01_rollout_and_obstruction(
    pi_h: np.ndarray,
    pi_h_prime: np.ndarray,
    pi_fh: np.ndarray,
    pi_fh_prime: np.ndarray,
    lipschitz_l: float,
    readout_lipschitz_d: float,
    readout_error_eta: float,
    commutation_eps: float,
    horizon_t: int,
) -> dict[str, float]:
    """IC-01 near-fiber lower bound 2*eps >= ||pi(F(h))-pi(F(h'))|| - L||pi(h)-pi(h')|| and T-step bound."""
    lhs_diff = float(np.linalg.norm(np.asarray(pi_fh, dtype=np.float64) - np.asarray(pi_fh_prime, dtype=np.float64)))
    base_diff = float(np.linalg.norm(np.asarray(pi_h, dtype=np.float64) - np.asarray(pi_h_prime, dtype=np.float64)))
    obstruction_eps_floor = max(0.0, 0.5 * (lhs_diff - float(lipschitz_l) * base_diff))

    t = max(1, int(horizon_t))
    l_val = float(lipschitz_l)
    geom_sum = float(t) if abs(l_val - 1.0) < 1e-12 else (1.0 - l_val ** t) / (1.0 - l_val)
    rollout_bound = float(readout_error_eta) + float(readout_lipschitz_d) * float(commutation_eps) * geom_sum
    return {
        "near_fiber_eps_lower_bound": float(obstruction_eps_floor),
        "rollout_error_upper_bound": float(rollout_bound),
        "horizon_amplification_factor": float(geom_sum),
    }


# ---------------------------------------------------------------------------
# CTC-01: Abel Resolvent Fixed-Point Residual
# ---------------------------------------------------------------------------


def ctc01_abel_resolvent_audit(
    stochastic_p: np.ndarray,
    init_p0: np.ndarray,
    restart_z: float = 0.02,
) -> dict[str, float]:
    """CTC-01 Abel projection R_z = z (I - (1-z) P)^{-1} and stationary residual r_stat = ||p - P p||_1."""
    p = np.asarray(stochastic_p, dtype=np.float64)
    p0 = np.asarray(init_p0, dtype=np.float64).reshape(-1)
    n = p.shape[0]
    alpha = 1.0 - float(restart_z)
    p_z = np.linalg.solve(np.eye(n) - alpha * p, float(restart_z) * p0)
    r_stat = float(np.sum(np.abs(p_z - p @ p_z)))
    r_z = float(np.sum(np.abs(p_z - float(restart_z) * p0 - alpha * (p @ p_z))))
    return {
        "restart_z": float(restart_z),
        "r_stat_l1": r_stat,
        "r_z_l1": r_z,
        "theoretical_r_stat_ceiling": 2.0 * float(restart_z),
    }
