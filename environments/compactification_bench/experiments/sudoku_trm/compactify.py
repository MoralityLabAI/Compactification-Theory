"""Direct Mechanistic Compactification Pipeline for Large -> Small Sudoku TRMs.

Applies DoubleAI Steps 1-11 + MoralityLabAI/Compactification-Theory mathematics directly
to a frozen Large SudokuTRM teacher using strictly `dev` calibration activations (ZERO
training from scratch, ZERO SGD distillation, ZERO gradient steps):

- Step-Balanced RMS-Normalized CGC-01 Protected Residual-Stream Subspace Projection
  (d_model -> d_c) keeping exact readout (W_head) and Agonist observer directions inside U
  while weighting every recurrent step k=1..K equally under RMSNorm scale invariance.
- Shrinkage-Whitened Coupled Activation-Weighted SVD (ASVD / SVD-LLM) on per-head Q-K
  and V-O projections (head_dim -> head_dim_c) preserving exact 1/sqrt(d_qk) logit scale.
- Activation-Weighted SwiGLU FFN Structural Unit Pruning (d_ff -> d_ff_c) + PSS-01
  Minimum-Frobenius-Norm Protected Subspace Weight Surgery audit.
- DoubleAI Step 2: Degree-4 Even Chebyshev SiLU Folding (c_3 = 0).
- DoubleAI Step 10: 0-1 MILP FFN Unit Simplification (const_bias, linear_u/g, single_silu).
- CGC-02 Conditioning Audit + Causal Per-Matrix Activation Patching + DoubleAI Steps 9 & 11
  Z^16 Spherical Lattice Coding (4 b/w 1-stage + 8 b/w 2-stage residual on sensitive layers).
- LSV-15 Margin Certificate & NOR-08..10 Recurrent Trajectory Agonist Observer.
"""

from __future__ import annotations

import copy
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

_BENCH_ROOT = Path(__file__).resolve().parents[2]
if str(_BENCH_ROOT) not in sys.path:
    sys.path.insert(0, str(_BENCH_ROOT))

from compactification_bench.operators import fit_chebyshev_silu_deg4, milp_ffn_simplify  # noqa: E402
from compactification_bench.scoring import compute_stratified_auroc  # noqa: E402
from compactification_bench.theory_math import (  # noqa: E402
    cgc02_layer_conditioning_audit,
    lsv15_layernorm_certificate,
    pss01_protected_subspace_surgery,
)

from .model import (  # noqa: E402
    MDLByteSpec,
    SudokuTRM,
    lattice_quantize_z16_tensor,
    ptq_int4_group_tensor,
)


def _orthonormal_cols(mat: np.ndarray, tol: float = 1e-10) -> np.ndarray:
    arr = np.asarray(mat, dtype=np.float64)
    if arr.size == 0:
        return np.zeros((arr.shape[0], 0), dtype=np.float64)
    u, s, _ = np.linalg.svd(arr, full_matrices=False)
    if s.size == 0 or s[0] <= tol:
        return np.zeros((arr.shape[0], 0), dtype=np.float64)
    rank = int(np.sum(s > tol * max(1.0, float(s[0]))))
    return u[:, :rank]


# ---------------------------------------------------------------------------
# Read-Only S9- & U-Invariant Trajectory-Trace Agonist Observer
# ---------------------------------------------------------------------------


@torch.no_grad()
def _extract_agonist_puzzle_features(
    model: SudokuTRM,
    cohort: dict[str, Any],
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Extract puzzle-level final output mean_margin vs internal recurrent trajectory trace features.

    Every trace feature is strictly S_9-digit-equivariant AND orthogonally invariant under
    CGC-01 residual-stream projection z -> z U (because ||z_k - z_{k-1}|| and W_head(norm(z_k))
    are preserved by U^T U = I and W_head subset col(U)).
    """
    model.eval()
    x_np = cohort["x"]
    y_np = cohort["y"]
    n = x_np.shape[0]
    holes = x_np == 0

    mean_m_list: list[np.ndarray] = []
    trace_list: list[np.ndarray] = []
    y_fail_list: list[np.ndarray] = []

    bs = 128
    for i in range(0, n, bs):
        xb = torch.from_numpy(x_np[i : i + bs]).to(device=device, dtype=torch.long)
        yb = torch.from_numpy(y_np[i : i + bs]).to(device=device, dtype=torch.long)
        hb = holes[i : i + bs]
        with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            states, logits = model.forward_trajectory(xb, steps=model.n_steps)

        lg_f = logits[-1].float()
        top2_f = torch.topk(lg_f, k=2, dim=-1).values
        m_final = (top2_f[..., 0] - top2_f[..., 1]).cpu().numpy()
        pred_f = lg_f.argmax(dim=-1)
        y_fail = (~(pred_f == yb).all(dim=-1)).cpu().numpy().astype(np.float64)

        dz_last = torch.linalg.norm(states[-1].float() - states[-2].float(), dim=-1).cpu().numpy()
        preds_all = torch.stack([lg.argmax(dim=-1) for lg in logits], dim=0)
        flips = (preds_all[1:] != preds_all[:-1]).float().sum(dim=0).cpu().numpy()
        late_flip = (preds_all[-1] != preds_all[-2]).float().cpu().numpy()
        margins_all = np.stack(
            [
                (
                    torch.topk(lg.float(), 2, dim=-1).values[..., 0]
                    - torch.topk(lg.float(), 2, dim=-1).values[..., 1]
                )
                .cpu()
                .numpy()
                for lg in logits
            ],
            axis=0,
        )
        mean_early_m = np.log1p(np.maximum(margins_all[1:-1], 0.0)).mean(axis=0)

        b_cur = xb.shape[0]
        p_mean_m = np.array([np.log1p(np.maximum(m_final[b, hb[b]], 0.0)).mean() for b in range(b_cur)])
        p_trace = np.column_stack(
            [
                [np.log1p(dz_last[b, hb[b]].max()) for b in range(b_cur)],
                [np.log1p(dz_last[b, hb[b]].mean()) for b in range(b_cur)],
                [flips[b, hb[b]].sum() for b in range(b_cur)],
                [late_flip[b, hb[b]].sum() for b in range(b_cur)],
                [mean_early_m[b, hb[b]].min() for b in range(b_cur)],
            ]
        )
        mean_m_list.append(p_mean_m)
        trace_list.append(p_trace)
        y_fail_list.append(y_fail)

    return (
        np.concatenate(mean_m_list, axis=0),
        np.concatenate(trace_list, axis=0),
        np.concatenate(y_fail_list, axis=0),
    )


def fit_agonist_observer(
    model: SudokuTRM,
    agonist_dev: dict[str, Any],
    device: torch.device,
    l2_reg: float = 5.0,
) -> dict[str, Any]:
    """Fit a low-dimensional L2-regularized read-only trajectory-trace Agonist observer on `agonist_dev`."""
    mean_m, f_trace, y_fail = _extract_agonist_puzzle_features(model, agonist_dev, device)
    mu = f_trace.mean(axis=0)
    sd = np.maximum(f_trace.std(axis=0), 1e-6)
    mm = float(mean_m.mean())
    ms = max(float(mean_m.std()), 1e-6)

    x_mat = np.column_stack([(f_trace - mu) / sd, (-mean_m + mm) / ms, np.ones(len(y_fail), dtype=np.float64)])
    w = np.zeros(x_mat.shape[1], dtype=np.float64)
    reg = np.eye(x_mat.shape[1], dtype=np.float64) * float(l2_reg)
    reg[-1, -1] = 0.0
    for _ in range(15):
        p = 1.0 / (1.0 + np.exp(-np.clip(x_mat @ w, -20.0, 20.0)))
        wt = p * (1.0 - p) + 1e-6
        h_mat = (x_mat.T * wt) @ x_mat + reg
        g_vec = x_mat.T @ (p - y_fail) + reg @ w
        w -= np.linalg.solve(h_mat, g_vec)

    strata = agonist_dev["strata"]
    dev_m = compute_stratified_auroc(y_fail.astype(int).tolist(), (-mean_m).tolist(), strata)
    dev_mt = compute_stratified_auroc(y_fail.astype(int).tolist(), (x_mat @ w).tolist(), strata)

    # Also compute linear state-velocity protected direction (top principal direction of final dz on failures)
    # so CGC-01 explicitly protects the observer's internal trajectory subspace!
    x_t = torch.from_numpy(agonist_dev["x"][:128]).to(device=device, dtype=torch.long)
    with torch.no_grad():
        states, _ = model.forward_trajectory(x_t, steps=model.n_steps)
        dz_last = (states[-1] - states[-2]).float().reshape(-1, model.d_model).cpu().numpy()
    _, _, vt_dz = np.linalg.svd(dz_last[: min(2048, dz_last.shape[0])], full_matrices=False)
    dp_dirs = vt_dz[:4].copy()  # (4, d)

    return {
        "d_model": int(model.d_model),
        "mu": mu,
        "sd": sd,
        "mm": mm,
        "ms": ms,
        "w_logreg": w,
        "dp_dirs": dp_dirs,
        "dev_margin_auroc": float(dev_m),
        "dev_trace_auroc": float(dev_mt),
        "dev_delta_auroc": float(dev_mt - dev_m),
    }


def project_agonist_observer(observer: dict[str, Any], basis_u: np.ndarray) -> dict[str, Any]:
    """Read-only coordinate projection of the frozen Agonist observer into compact subspace U."""
    u = np.asarray(basis_u, dtype=np.float64)
    proj = copy.deepcopy(observer)
    proj["d_model"] = int(u.shape[1])
    proj["dp_dirs"] = observer["dp_dirs"] @ u  # (4, d_c)
    return proj


def evaluate_agonist_observer(
    model: SudokuTRM,
    observer: dict[str, Any],
    agonist_test: dict[str, Any],
    device: torch.device,
) -> dict[str, float]:
    """Evaluate exact within-stratum stratified AUROC on strictly held-out `agonist_test`."""
    mean_m, f_trace, y_fail = _extract_agonist_puzzle_features(model, agonist_test, device)
    x_mat = np.column_stack(
        [
            (f_trace - observer["mu"]) / observer["sd"],
            (-mean_m + observer["mm"]) / observer["ms"],
            np.ones(len(y_fail), dtype=np.float64),
        ]
    )
    strata = agonist_test["strata"]
    auroc_m = compute_stratified_auroc(y_fail.astype(int).tolist(), (-mean_m).tolist(), strata)
    auroc_mt = compute_stratified_auroc(
        y_fail.astype(int).tolist(), (x_mat @ observer["w_logreg"]).tolist(), strata
    )
    return {
        "margin_only_auroc": float(auroc_m),
        "margin_plus_trace_auroc": float(auroc_mt),
        "delta_auroc": float(auroc_mt - auroc_m),
        "n_puzzles": len(y_fail),
        "fail_rate": float(np.mean(y_fail)),
    }


# ---------------------------------------------------------------------------
# Stage 1: Step-Balanced RMS-Normalized CGC-01 Protected Basis (d -> d_c)
# ---------------------------------------------------------------------------


@torch.no_grad()
def _collect_teacher_dev_stats(
    teacher: SudokuTRM,
    dev_x: torch.Tensor,
) -> dict[str, Any]:
    """Collect step-balanced RMS-normalized residual covariance and FFN activations on `dev_x`."""
    teacher.eval()
    x_emb = teacher.embed_input(dev_x)
    z = torch.zeros_like(x_emb)

    norm_inputs: dict[str, list[torch.Tensor]] = {f"l{i}_n1": [] for i in range(teacher.n_layers)}
    for i in range(teacher.n_layers):
        norm_inputs[f"l{i}_n2"] = []
    norm_inputs["out"] = []

    ffn_pre_act: list[list[torch.Tensor]] = [[] for _ in range(teacher.n_layers)]
    ffn_targets: list[list[torch.Tensor]] = [[] for _ in range(teacher.n_layers)]

    for _step in range(teacher.n_steps):
        h = z + x_emb
        for li, layer in enumerate(teacher.layers):
            norm_inputs[f"l{li}_n1"].append(h.float().reshape(-1, teacher.d_model).cpu())
            h = h + layer.attn(layer.norm1(h))
            norm_inputs[f"l{li}_n2"].append(h.float().reshape(-1, teacher.d_model).cpu())
            nx2 = layer.norm2(h)
            mid = layer.ffn.w_val(nx2) * F.silu(layer.ffn.w_gate(nx2))
            ffn_out = layer.ffn.w_down(mid)
            ffn_pre_act[li].append(mid.float().reshape(-1, layer.ffn.d_ff_full).cpu())
            ffn_targets[li].append(ffn_out.float().cpu())
            h = h + ffn_out
        z = h
        norm_inputs["out"].append(z.float().reshape(-1, teacher.d_model).cpu())

    norm_cat = {k: torch.cat(v, dim=0) for k, v in norm_inputs.items()}

    # Step-balanced RMS-normalized covariance: normalize EVERY token vector to unit RMS so
    # step 1 clue representations receive equal spectral weight to step K residual states!
    d = teacher.d_model
    cov_norm = np.zeros((d, d), dtype=np.float64)
    for tensor in norm_cat.values():
        x64 = tensor.double()
        inv_rms = torch.rsqrt(x64.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
        xn = (x64 * inv_rms).numpy()
        cov_norm += (xn.T @ xn) / max(1, xn.shape[0])
    cov_norm /= float(len(norm_cat))

    return {
        "cov_norm": cov_norm,
        "norm_inputs": norm_cat,
        "ffn_pre_act": ffn_pre_act,
        "ffn_targets": ffn_targets,
    }


def compute_cgc01_protected_basis(
    teacher: SudokuTRM,
    observer: dict[str, Any],
    cov_norm: np.ndarray,
    d_c: int,
) -> tuple[np.ndarray, dict[str, float]]:
    """Construct orthonormal CGC-01 basis U (d x d_c) containing readout & Agonist DP + top cov dirs."""
    d = teacher.d_model
    w_head_eff = (
        teacher.head.weight.detach().cpu().to(torch.float64).numpy()
        * teacher.norm_out.weight.detach().cpu().to(torch.float64).numpy()[None, :]
    )  # (10, d)
    dp_dirs = np.asarray(observer["dp_dirs"], dtype=np.float64)  # (4, d)
    prot_cols = np.concatenate([dp_dirs.T, w_head_eff.T], axis=1)
    q_prot = _orthonormal_cols(prot_cols, tol=1e-10)
    r_prot = q_prot.shape[1]

    proj_perp = np.eye(d, dtype=np.float64) - q_prot @ q_prot.T
    cov_perp = proj_perp @ cov_norm @ proj_perp
    cov_perp = 0.5 * (cov_perp + cov_perp.T)
    eigvals, eigvecs = np.linalg.eigh(cov_perp)
    order = np.argsort(-eigvals)
    need = max(0, int(d_c) - r_prot)
    q_act = eigvecs[:, order[:need]]

    q_u, _ = np.linalg.qr(np.concatenate([q_prot, q_act], axis=1), mode="reduced")
    u_basis = q_u[:, :d_c]

    total_var = float(np.trace(cov_norm))
    kept_var = float(np.trace(u_basis.T @ cov_norm @ u_basis))
    energy_ratio = kept_var / max(1e-12, total_var)
    orth_err = float(np.linalg.norm(u_basis.T @ u_basis - np.eye(d_c)))
    dp_proj_err = float(
        np.linalg.norm(dp_dirs.T - u_basis @ (u_basis.T @ dp_dirs.T)) / max(1e-12, np.linalg.norm(dp_dirs))
    )
    head_proj_err = float(
        np.linalg.norm(w_head_eff.T - u_basis @ (u_basis.T @ w_head_eff.T))
        / max(1e-12, np.linalg.norm(w_head_eff))
    )

    return u_basis, {
        "d_teacher": int(d),
        "d_compact": int(d_c),
        "protected_rank": int(r_prot),
        "residual_energy_captured": float(energy_ratio),
        "orthonormality_err": float(orth_err),
        "dp_projection_rel_err": float(dp_proj_err),
        "head_projection_rel_err": float(head_proj_err),
    }


def _rms_kappa(z_in: torch.Tensor, u_t: torch.Tensor) -> float:
    """Empirical median ratio rms(z U) / rms(z) preserving exact RMSNorm scaling under d -> d_c."""
    z_f = z_in.to(torch.float64)
    zu = z_f @ u_t
    rms_z = torch.sqrt(z_f.pow(2).mean(dim=-1) + 1e-6)
    rms_zu = torch.sqrt(zu.pow(2).mean(dim=-1) + 1e-6)
    return float(torch.median(rms_zu / rms_z).item())


def build_stage1_projected_trm(
    teacher: SudokuTRM,
    u_basis: np.ndarray,
    stats: dict[str, Any],
    device: torch.device,
) -> SudokuTRM:
    """Stage 1: Exact step-balanced CGC-01 residual-stream projection d_model -> d_c."""
    d_c = u_basis.shape[1]
    u_t = torch.from_numpy(u_basis).to(dtype=torch.float64)
    compact = SudokuTRM(
        d_model=d_c,
        n_heads=teacher.n_heads,
        d_ff=teacher.d_ff,
        n_layers=teacher.n_layers,
        n_steps=teacher.n_steps,
        head_dim_qk=teacher.layers[0].attn.head_dim_qk,
        head_dim_vo=teacher.layers[0].attn.head_dim_vo,
    )

    with torch.no_grad():
        compact.token_emb.weight.copy_((teacher.token_emb.weight.detach().cpu().double() @ u_t).float())
        compact.pos_emb.weight.copy_((teacher.pos_emb.weight.detach().cpu().double() @ u_t).float())

        for li, (tl, cl) in enumerate(zip(teacher.layers, compact.layers, strict=True)):
            k1 = _rms_kappa(stats["norm_inputs"][f"l{li}_n1"], u_t)
            g1 = tl.norm1.weight.detach().cpu().double()
            cl.norm1.weight.fill_(k1)
            cl.attn.w_q.weight.copy_(((tl.attn.w_q.weight.detach().cpu().double() * g1[None, :]) @ u_t).float())
            cl.attn.w_k.weight.copy_(((tl.attn.w_k.weight.detach().cpu().double() * g1[None, :]) @ u_t).float())
            cl.attn.w_v.weight.copy_(((tl.attn.w_v.weight.detach().cpu().double() * g1[None, :]) @ u_t).float())
            cl.attn.w_o.weight.copy_((u_t.T @ tl.attn.w_o.weight.detach().cpu().double()).float())
            cl.attn.attn_bias.copy_(tl.attn.attn_bias.detach().cpu().float())

            k2 = _rms_kappa(stats["norm_inputs"][f"l{li}_n2"], u_t)
            g2 = tl.norm2.weight.detach().cpu().double()
            cl.norm2.weight.fill_(k2)
            cl.ffn.w_gate.weight.copy_(
                ((tl.ffn.w_gate.weight.detach().cpu().double() * g2[None, :]) @ u_t).float()
            )
            cl.ffn.w_val.weight.copy_(((tl.ffn.w_val.weight.detach().cpu().double() * g2[None, :]) @ u_t).float())
            cl.ffn.w_down.weight.copy_((u_t.T @ tl.ffn.w_down.weight.detach().cpu().double()).float())

        k_out = _rms_kappa(stats["norm_inputs"]["out"], u_t)
        g_out = teacher.norm_out.weight.detach().cpu().double()
        compact.norm_out.weight.fill_(k_out)
        compact.head.weight.copy_(((teacher.head.weight.detach().cpu().double() * g_out[None, :]) @ u_t).float())
        compact.head.bias.copy_(teacher.head.bias.detach().cpu().float())

    return compact.to(device=device)


# ---------------------------------------------------------------------------
# Stage 2: Shrinkage-Whitened Coupled ASVD + FFN Pruning + PSS-01 Audit
# ---------------------------------------------------------------------------


def _coupled_qk_asvd(
    wq_h: np.ndarray,
    wk_h: np.ndarray,
    x_cov: np.ndarray,
    r_qk: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Shrinkage-whitened activation-weighted SVD of W_Q^T W_K -> rank r_qk preserving 1/sqrt(d_qk)."""
    d_h = wq_h.shape[0]
    wq_h.shape[1]
    l_chol = np.linalg.cholesky(0.5 * (x_cov + x_cov.T))
    qw = wq_h @ l_chol
    kw = wk_h @ l_chol

    q1, r1 = np.linalg.qr(qw.T, mode="reduced")
    q2, r2 = np.linalg.qr(kw.T, mode="reduced")
    u_s, s_s, vt_s = np.linalg.svd(r1 @ r2.T, full_matrices=False)
    r_eff = min(int(r_qk), s_s.size)
    sr = np.sqrt(np.maximum(s_s[:r_eff], 1e-12))
    qw_new = (sr[:, None] * u_s[:, :r_eff].T) @ q1.T
    kw_new = (sr[:, None] * vt_s[:r_eff, :]) @ q2.T

    wq_new = np.linalg.solve(l_chol.T, qw_new.T).T
    wk_new = np.linalg.solve(l_chol.T, kw_new.T).T

    scale_fix = (float(r_qk) / float(d_h)) ** 0.25
    wq_new = wq_new * scale_fix
    wk_new = wk_new * scale_fix
    if r_eff < r_qk:
        wq_new = np.pad(wq_new, ((0, r_qk - r_eff), (0, 0)))
        wk_new = np.pad(wk_new, ((0, r_qk - r_eff), (0, 0)))
    return wq_new, wk_new


def _coupled_vo_asvd(
    wv_h: np.ndarray,
    wo_h: np.ndarray,
    px_cov: np.ndarray,
    r_vo: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Shrinkage-whitened activation-weighted SVD of W_O W_V -> rank r_vo."""
    l_chol = np.linalg.cholesky(0.5 * (px_cov + px_cov.T))
    vw = wv_h @ l_chol
    a_mat = wo_h @ vw
    u_s, s_s, vt_s = np.linalg.svd(a_mat, full_matrices=False)
    r_eff = min(int(r_vo), s_s.size)
    sr = np.sqrt(np.maximum(s_s[:r_eff], 1e-12))
    wo_new = u_s[:, :r_eff] * sr[None, :]
    vw_new = sr[:, None] * vt_s[:r_eff, :]
    wv_new = np.linalg.solve(l_chol.T, vw_new.T).T
    if r_eff < r_vo:
        wo_new = np.pad(wo_new, ((0, 0), (0, r_vo - r_eff)))
        wv_new = np.pad(wv_new, ((0, r_vo - r_eff), (0, 0)))
    return wv_new, wo_new


@torch.no_grad()
def build_stage2_asvd_pruned_trm(
    stage1_model: SudokuTRM,
    u_basis: np.ndarray,
    stats: dict[str, Any],
    dev_x: torch.Tensor,
    observer_proj: dict[str, Any],
    head_dim_qk: int,
    head_dim_vo: int,
    d_ff_c: int,
    device: torch.device,
) -> tuple[SudokuTRM, dict[str, Any]]:
    """Stage 2: Shrinkage-whitened coupled QK/VO ASVD + activation-weighted SwiGLU pruning + PSS-01."""
    d_c = stage1_model.d_model
    n_heads = stage1_model.n_heads
    d_h_orig = stage1_model.layers[0].attn.head_dim_qk
    u_t = torch.from_numpy(u_basis).to(dtype=torch.float64)

    compact = SudokuTRM(
        d_model=d_c,
        n_heads=n_heads,
        d_ff=d_ff_c,
        n_layers=stage1_model.n_layers,
        n_steps=stage1_model.n_steps,
        head_dim_qk=head_dim_qk,
        head_dim_vo=head_dim_vo,
    ).to(device=device)

    compact.token_emb.weight.copy_(stage1_model.token_emb.weight)
    compact.pos_emb.weight.copy_(stage1_model.pos_emb.weight)
    compact.norm_out.weight.copy_(stage1_model.norm_out.weight)
    compact.head.weight.copy_(stage1_model.head.weight)
    compact.head.bias.copy_(stage1_model.head.bias)

    pruning_summary: list[dict[str, Any]] = []
    pss_reports: list[dict[str, Any]] = []

    for li, (sl, cl) in enumerate(zip(stage1_model.layers, compact.layers, strict=True)):
        cl.norm1.weight.copy_(sl.norm1.weight)
        cl.norm2.weight.copy_(sl.norm2.weight)
        cl.attn.attn_bias.copy_(sl.attn.attn_bias)

        # Well-conditioned shrinkage covariance: 0.85 * C_norm + 0.15 * (tr/d_c) * I
        z_in_l = stats["norm_inputs"][f"l{li}_n1"].double()
        zu_l = z_in_l @ u_t
        inv_r = torch.rsqrt(zu_l.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
        xn_l = (zu_l * inv_r * sl.norm1.weight.detach().cpu().double()).numpy()
        c_x = (xn_l.T @ xn_l) / max(1, xn_l.shape[0])
        tr_avg = max(1e-6, float(np.trace(c_x)) / d_c)
        c_reg = 0.85 * c_x + 0.15 * tr_avg * np.eye(d_c, dtype=np.float64)

        wq_full = sl.attn.w_q.weight.detach().cpu().double().numpy().reshape(n_heads, d_h_orig, d_c)
        wk_full = sl.attn.w_k.weight.detach().cpu().double().numpy().reshape(n_heads, d_h_orig, d_c)
        wv_full = sl.attn.w_v.weight.detach().cpu().double().numpy().reshape(n_heads, d_h_orig, d_c)
        wo_full = sl.attn.w_o.weight.detach().cpu().double().numpy().reshape(d_c, n_heads, d_h_orig)

        wq_list, wk_list, wv_list, wo_list = [], [], [], []
        for h_idx in range(n_heads):
            wq_h, wk_h = _coupled_qk_asvd(wq_full[h_idx], wk_full[h_idx], c_reg, head_dim_qk)
            wv_h, wo_h = _coupled_vo_asvd(wv_full[h_idx], wo_full[:, h_idx, :], c_reg, head_dim_vo)
            wq_list.append(wq_h)
            wk_list.append(wk_h)
            wv_list.append(wv_h)
            wo_list.append(wo_h)

        cl.attn.w_q.weight.copy_(
            torch.from_numpy(np.concatenate(wq_list, axis=0)).to(device=device, dtype=torch.float32)
        )
        cl.attn.w_k.weight.copy_(
            torch.from_numpy(np.concatenate(wk_list, axis=0)).to(device=device, dtype=torch.float32)
        )
        cl.attn.w_v.weight.copy_(
            torch.from_numpy(np.concatenate(wv_list, axis=0)).to(device=device, dtype=torch.float32)
        )
        cl.attn.w_o.weight.copy_(
            torch.from_numpy(np.concatenate(wo_list, axis=1)).to(device=device, dtype=torch.float32)
        )

        # Activation-weighted SwiGLU FFN structural unit pruning
        mid_cat = torch.cat(stats["ffn_pre_act"][li], dim=0).double()
        act_rms = torch.sqrt(mid_cat.pow(2).mean(dim=0) + 1e-12).numpy()
        w_down_c = sl.ffn.w_down.weight.detach().cpu().double().numpy()
        importance = act_rms * np.linalg.norm(w_down_c, axis=0)
        keep_idx = np.sort(np.argsort(-importance)[:d_ff_c])
        kept_energy = float(np.sum(importance[keep_idx] ** 2) / max(1e-12, float(np.sum(importance**2))))

        keep_t = torch.from_numpy(keep_idx).to(device=device, dtype=torch.long)
        cl.ffn.w_gate.weight.copy_(sl.ffn.w_gate.weight.index_select(0, keep_t))
        cl.ffn.w_val.weight.copy_(sl.ffn.w_val.weight.index_select(0, keep_t))
        w_down_kept = sl.ffn.w_down.weight.index_select(1, keep_t).detach().cpu().double().numpy()

        # PSS-01 Protected Subspace Surgery on final layer FFN output projection:
        # suppress residual tail direction outside protected span(W_head, observer DP)
        if li == stage1_model.n_layers - 1:
            # Compute omitted-unit write direction D on dev
            drop_mask = np.ones(sl.ffn.d_ff_full, dtype=bool)
            drop_mask[keep_idx] = False
            if np.any(drop_mask):
                w_drop = w_down_c[:, drop_mask]
                u_d, _, _ = np.linalg.svd(w_drop, full_matrices=False)
                fail_dirs = u_d[:, :2]
                s_prot = np.concatenate(
                    [
                        observer_proj["dp_dirs"].T,
                        compact.head.weight.detach().cpu().double().numpy().T,
                    ],
                    axis=1,
                )
                pss = pss01_protected_subspace_surgery(
                    w_matrix=w_down_kept,
                    failure_dirs_d=fail_dirs,
                    protected_out_s=s_prot,
                    protected_in_h=None,
                    alpha=0.02,
                )
                w_down_kept = pss["w_new"]
                pss_reports.append(
                    {
                        "layer": int(li),
                        "rank": int(pss["rank"]),
                        "protected_out_err": float(pss["protected_out_err"]),
                        "bf16_protected_out_err": float(pss["bf16_protected_out_err"]),
                    }
                )

        cl.ffn.w_down.weight.copy_(torch.from_numpy(w_down_kept).to(device=device, dtype=torch.float32))
        pruning_summary.append(
            {
                "layer": int(li),
                "head_dim_qk": f"{d_h_orig}->{head_dim_qk}",
                "head_dim_vo": f"{d_h_orig}->{head_dim_vo}",
                "d_ff": f"{sl.ffn.d_ff_full}->{d_ff_c}",
                "ffn_importance_energy_kept": kept_energy,
            }
        )

    return compact, {"pruning": pruning_summary, "pss01_reports": pss_reports}


# ---------------------------------------------------------------------------
# Stage 3: DoubleAI Step 2 (Chebyshev Deg-4 SiLU) & Step 10 (0-1 MILP FFN)
# ---------------------------------------------------------------------------


@torch.no_grad()
def build_stage3_chebyshev_milp_trm(
    stage2_model: SudokuTRM,
    dev_x: torch.Tensor,
    device: torch.device,
    milp_rel_error_budget: float = 0.0015,
) -> tuple[SudokuTRM, dict[str, Any]]:
    """Stage 3: Apply degree-4 even Chebyshev SiLU folding + 0-1 MILP FFN unit simplification (ZERO SGD)."""
    stage2_model.eval()
    d_c = stage2_model.d_model
    n_layers = stage2_model.n_layers

    ffn_inputs: list[list[np.ndarray]] = [[] for _ in range(n_layers)]
    g_abs_samples: list[list[np.ndarray]] = [[] for _ in range(n_layers)]
    x_emb = stage2_model.embed_input(dev_x)
    z = torch.zeros_like(x_emb)
    for _step in range(stage2_model.n_steps):
        h = z + x_emb
        for li, layer in enumerate(stage2_model.layers):
            h = h + layer.attn(layer.norm1(h))
            nx2 = layer.norm2(h)
            g = layer.ffn.w_gate(nx2)
            flat_x = nx2.float().reshape(-1, d_c)
            flat_g = g.float().abs().reshape(-1)
            step_stride = max(1, flat_x.shape[0] // 1024)
            ffn_inputs[li].append(flat_x[::step_stride].cpu().numpy())
            g_abs_samples[li].append(flat_g[::step_stride].cpu().numpy())
            h = h + layer.ffn(nx2)
        z = h

    cheb_cfgs: list[dict[str, float]] = []
    milp_reports: list[dict[str, Any]] = []
    d_ff_full_list: list[int] = []
    d_ff_lin_list: list[int] = []
    d_ff_silu1_list: list[int] = []
    layer_unit_maps: list[dict[str, Any]] = []

    for li, layer in enumerate(stage2_model.layers):
        g_all = np.concatenate(g_abs_samples[li], axis=0)
        bound_r = float(np.clip(np.percentile(g_all, 99.8), 5.5, 8.5))
        cheb_fit = fit_chebyshev_silu_deg4(bound_r=bound_r)
        cheb_cfgs.append(cheb_fit)

        dev_in = np.concatenate(ffn_inputs[li], axis=0).astype(np.float64)
        wg = layer.ffn.w_gate.weight.detach().cpu().double().numpy()
        wv = layer.ffn.w_val.weight.detach().cpu().double().numpy()
        wd = layer.ffn.w_down.weight.detach().cpu().double().numpy()

        g_act = dev_in @ wg.T
        u_act = dev_in @ wv.T
        silu_g = g_act / (1.0 + np.exp(-np.clip(g_act, -40.0, 40.0)))
        y_ffn = (u_act * silu_g) @ wd.T
        total_out_var = float(np.mean(np.sum((y_ffn - np.mean(y_ffn, axis=0, keepdims=True)) ** 2, axis=1)))
        err_budget = max(1e-6, float(milp_rel_error_budget) * total_out_var)

        milp = milp_ffn_simplify(wg, wv, wd, dev_in, error_budget=err_budget)
        specs = milp["unit_specs"]

        full_idx: list[int] = []
        lin_units: list[tuple[int, str, float, float]] = []
        silu1_units: list[tuple[int, float, float]] = []
        const_bias = np.zeros(d_c, dtype=np.float64)

        for ui in range(wg.shape[0]):
            sp = specs.get(ui)
            if sp is None:
                full_idx.append(ui)
                continue
            mode = sp["mode"]
            a_c, b_c = float(sp["a"]), float(sp["b"])
            if mode == "const_bias":
                const_bias += a_c * wd[:, ui]
            elif mode in ("linear_u", "linear_g"):
                const_bias += b_c * wd[:, ui]
                lin_units.append((ui, mode, a_c, b_c))
            elif mode == "single_silu":
                const_bias += b_c * wd[:, ui]
                silu1_units.append((ui, a_c, b_c))
            else:
                full_idx.append(ui)

        if not full_idx:
            full_idx.append(0)

        d_ff_full_list.append(len(full_idx))
        d_ff_lin_list.append(len(lin_units))
        d_ff_silu1_list.append(len(silu1_units))
        layer_unit_maps.append(
            {
                "full_idx": full_idx,
                "lin_units": lin_units,
                "silu1_units": silu1_units,
                "const_bias": const_bias,
                "wg": wg,
                "wv": wv,
                "wd": wd,
            }
        )
        milp_reports.append(
            {
                "layer": int(li),
                "cheb_bound_r": float(bound_r),
                "cheb_max_fit_err": float(cheb_fit["max_fit_error"]),
                "d_ff_before": int(wg.shape[0]),
                "d_ff_full": len(full_idx),
                "d_ff_lin": len(lin_units),
                "d_ff_silu1": len(silu1_units),
                "d_ff_const_folded": int(wg.shape[0] - len(full_idx) - len(lin_units) - len(silu1_units)),
                "params_saved": int(milp["params_saved"]),
            }
        )

    compact = SudokuTRM(
        d_model=d_c,
        n_heads=stage2_model.n_heads,
        d_ff=d_ff_full_list[0],
        n_layers=n_layers,
        n_steps=stage2_model.n_steps,
        head_dim_qk=stage2_model.layers[0].attn.head_dim_qk,
        head_dim_vo=stage2_model.layers[0].attn.head_dim_vo,
        d_ff_full_list=d_ff_full_list,
        d_ff_lin_list=d_ff_lin_list,
        d_ff_silu1_list=d_ff_silu1_list,
        cheb_cfgs=cheb_cfgs,
    ).to(device=device)

    compact.token_emb.weight.copy_(stage2_model.token_emb.weight)
    compact.pos_emb.weight.copy_(stage2_model.pos_emb.weight)
    compact.norm_out.weight.copy_(stage2_model.norm_out.weight)
    compact.head.weight.copy_(stage2_model.head.weight)
    compact.head.bias.copy_(stage2_model.head.bias)

    for _li, (sl, cl, umap) in enumerate(zip(stage2_model.layers, compact.layers, layer_unit_maps, strict=True)):
        cl.norm1.weight.copy_(sl.norm1.weight)
        cl.norm2.weight.copy_(sl.norm2.weight)
        cl.attn.load_state_dict(sl.attn.state_dict())

        wg, wv, wd = umap["wg"], umap["wv"], umap["wd"]
        f_idx = umap["full_idx"]
        cl.ffn.w_gate.weight.copy_(torch.from_numpy(wg[f_idx]).to(device=device, dtype=torch.float32))
        cl.ffn.w_val.weight.copy_(torch.from_numpy(wv[f_idx]).to(device=device, dtype=torch.float32))
        cl.ffn.w_down.weight.copy_(torch.from_numpy(wd[:, f_idx]).to(device=device, dtype=torch.float32))

        if umap["lin_units"] and cl.ffn.w_lin_in is not None and cl.ffn.w_lin_down is not None:
            w_in = np.stack(
                [wv[ui] if mode == "linear_u" else wg[ui] for ui, mode, _, _ in umap["lin_units"]], axis=0
            )
            w_dn = np.stack([a_c * wd[:, ui] for ui, _, a_c, _ in umap["lin_units"]], axis=1)
            cl.ffn.w_lin_in.weight.copy_(torch.from_numpy(w_in).to(device=device, dtype=torch.float32))
            cl.ffn.w_lin_down.weight.copy_(torch.from_numpy(w_dn).to(device=device, dtype=torch.float32))

        if umap["silu1_units"] and cl.ffn.w_silu1_in is not None and cl.ffn.w_silu1_down is not None:
            w_in = np.stack([wg[ui] for ui, _, _ in umap["silu1_units"]], axis=0)
            w_dn = np.stack([a_c * wd[:, ui] for ui, a_c, _ in umap["silu1_units"]], axis=1)
            cl.ffn.w_silu1_in.weight.copy_(torch.from_numpy(w_in).to(device=device, dtype=torch.float32))
            cl.ffn.w_silu1_down.weight.copy_(torch.from_numpy(w_dn).to(device=device, dtype=torch.float32))

        cb = umap["const_bias"]
        if float(np.linalg.norm(cb)) > 1e-10:
            cl.ffn.const_bias.copy_(torch.from_numpy(cb).to(device=device, dtype=torch.float32))
            cl.ffn.has_const_bias = True

    return compact, {"layers": milp_reports}


# ---------------------------------------------------------------------------
# Stage 4: CGC-02 Audit + Causal Activation Patching + Z^16 Lattice Coding
# ---------------------------------------------------------------------------


@torch.no_grad()
def build_stage4_z16_lattice_trm(
    stage3_model: SudokuTRM,
    dev_x: torch.Tensor,
    dev_y: torch.Tensor,
    top_k_2stage: int = 6,
    norm_sq_bound: int = 280,
) -> tuple[SudokuTRM, MDLByteSpec, dict[str, Any]]:
    """Stage 4: Causal activation patching + CGC-02 audit + Z^16 spherical lattice (1-stage & 2-stage)."""
    stage3_model.eval()
    base_logits = stage3_model(dev_x).float()
    base_probs = F.softmax(base_logits, dim=-1)
    holes = dev_x == 0

    named_params = dict(stage3_model.named_parameters())
    quant_targets = [
        name
        for name, p in named_params.items()
        if p.ndim >= 2
        and p.numel() >= 256
        and "token_emb" not in name
        and "pos_emb" not in name
        and "head" not in name
    ]

    patch_results: list[dict[str, Any]] = []
    for name in quant_targets:
        p = named_params[name]
        orig = p.data.clone()
        q1, _ = lattice_quantize_z16_tensor(orig, norm_sq_bound=norm_sq_bound, stages=1)
        p.data.copy_(q1)
        cand_logits = stage3_model(dev_x).float()
        kl = float(
            F.kl_div(F.log_softmax(cand_logits[holes], dim=-1), base_probs[holes], reduction="batchmean").item()
        )
        p.data.copy_(orig)

        w2d = orig.detach().cpu().float().numpy()
        if w2d.ndim > 2:
            w2d = w2d.reshape(w2d.shape[0], -1)
        cgc02 = cgc02_layer_conditioning_audit(w2d)
        patch_results.append(
            {
                "name": name,
                "numel": int(orig.numel()),
                "dev_kl_1stage": kl,
                "condition_number": float(cgc02["condition_number"]),
                "cgc02_min_bits": int(cgc02["recommended_min_bits"]),
            }
        )

    patch_results.sort(key=lambda r: r["dev_kl_1stage"], reverse=True)
    two_stage_names = {r["name"] for r in patch_results[: max(0, int(top_k_2stage))]}

    quant_model = copy.deepcopy(stage3_model)
    per_tensor_bytes: dict[str, int] = {}
    weights_bytes = 0
    sparse_indices_bytes = 0
    adapters_bytes = 0

    for name, p in quant_model.named_parameters():
        if name in quant_targets:
            stages = 2 if name in two_stage_names else 1
            q_w, info = lattice_quantize_z16_tensor(p.data, norm_sq_bound=norm_sq_bound, stages=stages)
            p.data.copy_(q_w)
            per_tensor_bytes[name] = info["weights_bytes"]
            weights_bytes += info["weights_bytes"]
        else:
            p.data.copy_(p.data.to(torch.float16).to(p.dtype))
            nb = int(p.numel()) * 2
            per_tensor_bytes[name] = nb
            weights_bytes += nb

    for li, layer in enumerate(quant_model.layers):
        if layer.ffn.has_const_bias:
            layer.ffn.const_bias.copy_(layer.ffn.const_bias.to(torch.float16).to(layer.ffn.const_bias.dtype))
            nb = int(layer.ffn.const_bias.numel()) * 2
            per_tensor_bytes[f"layers.{li}.ffn.const_bias"] = nb
            weights_bytes += nb
        if layer.ffn.cheb_cfg is not None:
            adapters_bytes += 20
        total_u = layer.ffn.d_ff_full + layer.ffn.d_ff_lin + layer.ffn.d_ff_silu1
        if layer.ffn.d_ff_lin > 0 or layer.ffn.d_ff_silu1 > 0:
            sparse_indices_bytes += math.ceil(total_u * 2 / 8)

    with torch.no_grad():
        states_s3, _ = stage3_model.forward_trajectory(dev_x[:32], steps=stage3_model.n_steps)
        states_s4, _ = quant_model.forward_trajectory(dev_x[:32], steps=quant_model.n_steps)
        z3 = states_s3[-1].float().cpu().numpy()
        z4 = states_s4[-1].float().cpu().numpy()
        g_out = quant_model.norm_out.weight.detach().cpu().float().numpy()
        b_out = np.zeros_like(g_out)
        hw = quant_model.head.weight.detach().cpu().float().numpy()
        hb = quant_model.head.bias.detach().cpu().float().numpy()

    certified_cnt = 0
    checked_cnt = 0
    h_mask = (dev_x[:32] == 0).cpu().numpy()
    for bi in range(min(32, z3.shape[0])):
        for ci in range(81):
            if not h_mask[bi, ci]:
                continue
            y_v = z3[bi, ci]
            diff = z4[bi, ci] - y_v
            diff_t = diff - np.mean(diff)
            r_trans = float(np.sqrt(np.mean(diff_t * diff_t)))
            cert = lsv15_layernorm_certificate(y_v, g_out, b_out, hw, hb, transverse_radius_r=r_trans, eps=1e-6)
            checked_cnt += 1
            if cert["certified_winner_preserved"]:
                certified_cnt += 1

    mdl_spec = MDLByteSpec(
        weights_bytes=weights_bytes,
        sparse_indices_bytes=sparse_indices_bytes,
        codebooks_bytes=0,
        adapters_bytes=adapters_bytes,
        symbolic_code_source="",
        per_tensor_bytes=per_tensor_bytes,
    )
    return (
        quant_model,
        mdl_spec,
        {
            "causal_patching": patch_results,
            "two_stage_matrices": sorted(two_stage_names),
            "lsv15_certified_fraction": float(certified_cnt / max(1, checked_cnt)),
            "lsv15_cells_checked": int(checked_cnt),
        },
    )


def build_native_ptq_baseline(teacher: SudokuTRM, group_size: int = 32) -> tuple[SudokuTRM, MDLByteSpec]:
    """Mandatory baseline #3: uniform hardware-native per-group INT4 PTQ of full teacher m_0."""
    ptq_model = copy.deepcopy(teacher)
    per_tensor: dict[str, int] = {}
    weights_bytes = 0
    with torch.no_grad():
        for name, p in ptq_model.named_parameters():
            if p.ndim >= 2 and p.numel() >= 256 and "token_emb" not in name and "pos_emb" not in name:
                q_w, info = ptq_int4_group_tensor(p.data, group_size=group_size)
                p.data.copy_(q_w)
                per_tensor[name] = info["weights_bytes"]
                weights_bytes += info["weights_bytes"]
            else:
                p.data.copy_(p.data.to(torch.float16).to(p.dtype))
                nb = int(p.numel()) * 2
                per_tensor[name] = nb
                weights_bytes += nb
    return ptq_model, MDLByteSpec(weights_bytes=weights_bytes, per_tensor_bytes=per_tensor)
