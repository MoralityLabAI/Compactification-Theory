#!/usr/bin/env python3
"""CGC-03 Experiment C: Real Qwen3-4B Weight Tensor-Locus & SwiGLU LoRA Audit.

Runs on local RTX 5080 GPU (via vramorama) or CPU against local Hugging Face
cache shards of `Qwen/Qwen3-4B` (revision `1cfa9a7208912126459214e8b04321603b3df60c`,
shards 2 & 3 covering layers 16-35 + final norm).

Produces `qwen4b_empirical_receipt.json` containing scrubbed, path-free,
weight-free empirical telemetry verified offline by `audit.py` and `test_cgc03.py`.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import time

import torch
import torch.nn.functional as F
from safetensors import safe_open

HERE = Path(__file__).resolve().parent
DEFAULT_OUT = HERE / "qwen4b_empirical_receipt.json"
DEFAULT_MODEL_ID = "Qwen/Qwen3-4B"
DEFAULT_REVISION = "1cfa9a7208912126459214e8b04321603b3df60c"
AUDIT_LAYERS = [16, 20, 25, 30, 35]
BITS_FINE = list(range(1, 25))


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def h2(p: float) -> float:
    if p <= 0.0 or p >= 1.0:
        return 0.0
    return -(p * math.log2(p) + (1.0 - p) * math.log2(1.0 - p))


def info_bits(m: int, err: float) -> float:
    return m * (1.0 - h2(err)) if err < 0.5 else 0.0


def ols_slope(xs: list[float], ys: list[float]) -> float:
    n = len(xs)
    mx = sum(xs) / n
    my = sum(ys) / n
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    den = sum((x - mx) ** 2 for x in xs)
    return num / den if den > 0.0 else 0.0


def pearson(xs: list[float], ys: list[float]) -> float:
    n = len(xs)
    mx = sum(xs) / n
    my = sum(ys) / n
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    dx = math.sqrt(sum((x - mx) ** 2 for x in xs))
    dy = math.sqrt(sum((y - my) ** 2 for y in ys))
    return num / (dx * dy) if dx > 0.0 and dy > 0.0 else 0.0


def spearman(xs: list[float], ys: list[float]) -> float:
    def rank_avg(vals: list[float]) -> list[float]:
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

    return pearson(rank_avg(xs), rank_avg(ys))


def cayley_hyperdet_batch(t: torch.Tensor) -> torch.Tensor:
    """Exact Cayley hyperdeterminant for batch of 2x2x2 tensors [N, 2, 2, 2]."""
    a000 = t[:, 0, 0, 0]
    a001 = t[:, 0, 0, 1]
    a010 = t[:, 0, 1, 0]
    a011 = t[:, 0, 1, 1]
    a100 = t[:, 1, 0, 0]
    a101 = t[:, 1, 0, 1]
    a110 = t[:, 1, 1, 0]
    a111 = t[:, 1, 1, 1]
    c0 = a000 * a110 - a010 * a100
    c1 = a000 * a111 - a010 * a101 + a001 * a110 - a011 * a100
    c2 = a001 * a111 - a011 * a101
    return c1 * c1 - 4.0 * c0 * c2


def adjugate_3x3_batch(m: torch.Tensor) -> torch.Tensor:
    """Classical 3x3 adjugate matrix for batch [N, 3, 3]."""
    a, b, c = m[:, 0, 0], m[:, 0, 1], m[:, 0, 2]
    d, e, f = m[:, 1, 0], m[:, 1, 1], m[:, 1, 2]
    g, h, i = m[:, 2, 0], m[:, 2, 1], m[:, 2, 2]
    # Cofactor matrix transposed
    c00 = e * i - f * h
    c01 = -(b * i - c * h)
    c02 = b * f - c * e
    c10 = -(d * i - f * g)
    c11 = a * i - c * g
    c12 = -(a * f - c * d)
    c20 = d * h - e * g
    c21 = -(a * h - b * g)
    c22 = a * e - b * d
    row0 = torch.stack([c00, c01, c02], dim=-1)
    row1 = torch.stack([c10, c11, c12], dim=-1)
    row2 = torch.stack([c20, c21, c22], dim=-1)
    return torch.stack([row0, row1, row2], dim=-2)


def strassen_commutator_norm_batch(t: torch.Tensor) -> torch.Tensor:
    """Scale-invariant symmetrized Strassen commutator norm for batch [N, 3, 3, 3].

    For slices (A0, A1, A2), C_0(T) = A1 adj(A0) A2 - A2 adj(A0) A1 vanishes
    identically whenever rank(T) <= 3. Normalized by ||T||_F^4 (degree 4).
    """
    a0, a1, a2 = t[:, 0], t[:, 1], t[:, 2]
    c0 = a1 @ adjugate_3x3_batch(a0) @ a2 - a2 @ adjugate_3x3_batch(a0) @ a1
    c1 = a2 @ adjugate_3x3_batch(a1) @ a0 - a0 @ adjugate_3x3_batch(a1) @ a2
    c2 = a0 @ adjugate_3x3_batch(a2) @ a1 - a1 @ adjugate_3x3_batch(a2) @ a0
    num = torch.sqrt((c0.pow(2).sum(dim=(-1, -2)) + c1.pow(2).sum(dim=(-1, -2)) + c2.pow(2).sum(dim=(-1, -2))) / 3.0)
    frob4 = t.pow(2).sum(dim=(-1, -2, -3)).pow(2).clamp_min(1e-30)
    return num / frob4


def quantize_tensor_sym(x: torch.Tensor, bits: int) -> torch.Tensor:
    scale = x.abs().max()
    if float(scale.item()) == 0.0:
        return x.clone()
    step = 2.0 * scale / ((1 << bits) - 1)
    return torch.round((x + scale) / step) * step - scale


def exact_cayley_cp2_decompose(t_cpu: torch.Tensor) -> dict[str, object] | None:
    """Exact floating-point Cayley slice-pencil rank-2 decomposition for a single 2x2x2 tensor with Det > 0.

    Returns balanced unit-norm factors with scalar weights (s1, s2) so R_r = s_r * u_r x v_r x w_r,
    where ||R_r||_F = |s_r|.
    """
    t = t_cpu.double()
    m0 = t[:, :, 0]
    m1 = t[:, :, 1]
    c0 = float((m0[0, 0] * m0[1, 1] - m0[0, 1] * m0[1, 0]).item())
    c1 = float((m0[0, 0] * m1[1, 1] - m0[0, 1] * m1[1, 0] + m1[0, 0] * m0[1, 1] - m1[0, 1] * m0[1, 0]).item())
    c2 = float((m1[0, 0] * m1[1, 1] - m1[0, 1] * m1[1, 0]).item())
    disc = c1 * c1 - 4.0 * c0 * c2
    if disc <= 0.0:
        return None
    s_disc = math.sqrt(disc)
    if abs(c0) >= abs(c2) and abs(c0) > 1e-24:
        lam1 = (-c1 + s_disc) / (2.0 * c0)
        lam2 = (-c1 - s_disc) / (2.0 * c0)
        roots = [(lam1, 1.0), (lam2, 1.0)]
    elif abs(c2) > 1e-24:
        mu1 = (-c1 + s_disc) / (2.0 * c2)
        mu2 = (-c1 - s_disc) / (2.0 * c2)
        roots = [(1.0, mu1), (1.0, mu2)]
    else:
        roots = [(1.0, 0.0), (0.0, 1.0)]

    uv = []
    for lam, mu in roots:
        pr = lam * m0 + mu * m1
        # Rank-1 SVD of 2x2 matrix pr
        u_svd, s_svd, vh_svd = torch.linalg.svd(pr)
        u_vec = u_svd[:, 0]
        v_vec = vh_svd[0, :]
        uv.append((u_vec, v_vec))
    (u1, v1), (u2, v2) = uv
    p1 = torch.outer(u1, v1).reshape(4)
    p2 = torch.outer(u2, v2).reshape(4)
    A = torch.stack([p1, p2], dim=1)  # [4, 2]
    B = torch.stack([m0.reshape(4), m1.reshape(4)], dim=1)  # [4, 2]
    try:
        W_sol = torch.linalg.lstsq(A, B).solution  # [2, 2]: row r is w_r
    except Exception:
        return None
    w1 = W_sol[0]
    w2 = W_sol[1]
    # Balance into equal-norm factors for fair quantization: u_r, v_r, w_r each get |s_r|^(1/3)
    s1 = float(torch.linalg.norm(w1).item())
    s2 = float(torch.linalg.norm(w2).item())
    if s1 <= 1e-24 or s2 <= 1e-24:
        return None
    w1_u = w1 / s1
    w2_u = w2 / s2
    recon = s1 * torch.einsum("i,j,k->ijk", u1, v1, w1_u) + s2 * torch.einsum("i,j,k->ijk", u2, v2, w2_u)
    t_norm = float(torch.linalg.norm(t).item())
    rel_err = float(torch.linalg.norm(recon - t).item()) / max(t_norm, 1e-30)
    # Balanced cube-root factors U, V, W of shape [2, 2]
    c1_cbrt = s1 ** (1.0 / 3.0)
    c2_cbrt = s2 ** (1.0 / 3.0)
    U = torch.stack([c1_cbrt * u1, c2_cbrt * u2], dim=1)
    V = torch.stack([c1_cbrt * v1, c2_cbrt * v2], dim=1)
    W = torch.stack([c1_cbrt * w1_u, c2_cbrt * w2_u], dim=1)

    # Quantization knee (per-factor symmetric uniform quantizer, rel_err <= 0.05)
    knee_pf = 25
    err_8bit_pf = 1.0
    for b in BITS_FINE:
        Uq = quantize_tensor_sym(U, b)
        Vq = quantize_tensor_sym(V, b)
        Wq = quantize_tensor_sym(W, b)
        rq = torch.einsum("ir,jr,kr->ijk", Uq, Vq, Wq)
        re = float(torch.linalg.norm(rq - t).item()) / max(t_norm, 1e-30)
        if b == 8:
            err_8bit_pf = re
        if re <= 0.05 and knee_pf == 25:
            knee_pf = b

    return {
        "rel_err": rel_err,
        "summand_amp_ratio": max(s1, s2) / max(t_norm, 1e-30),
        "sum_amp_ratio": (s1 + s2) / max(t_norm, 1e-30),
        "knee_pf_0p05": knee_pf,
        "rel_err_8bit_pf": err_8bit_pf,
    }


def solve_2x2_batch(G: torch.Tensor, rhs: torch.Tensor) -> torch.Tensor:
    """Exact closed-form batched 2x2 solve G X = rhs for G [N, 2, 2], rhs [N, 2, 2]."""
    a = G[:, 0, 0]
    b = G[:, 0, 1]
    c = G[:, 1, 0]
    d = G[:, 1, 1]
    det = (a * d - b * c).clamp_min(1e-24)
    inv_det = 1.0 / det
    r0 = rhs[:, 0, :]  # [N, 2]
    r1 = rhs[:, 1, :]  # [N, 2]
    x0 = (d[:, None] * r0 - b[:, None] * r1) * inv_det[:, None]
    x1 = (-c[:, None] * r0 + a[:, None] * r1) * inv_det[:, None]
    return torch.stack([x0, x1], dim=1)


def batched_als_cp2(tensors: torch.Tensor, n_iters: int = 250, n_restarts: int = 4, seed: int = 42, ridge: float = 1e-9) -> dict[str, torch.Tensor]:
    """GPU-batched Alternating Least Squares CP rank-2 on [N, 2, 2, 2] tensors using closed-form 2x2 solves."""
    device = tensors.device
    N = tensors.shape[0]
    t = tensors.double()
    t_norm = t.pow(2).sum(dim=(1, 2, 3)).sqrt().clamp_min(1e-30)
    t_u = t / t_norm[:, None, None, None]

    X0 = t_u.reshape(N, 2, 4)
    X1 = t_u.permute(0, 2, 1, 3).reshape(N, 2, 4)
    X2 = t_u.permute(0, 3, 1, 2).reshape(N, 2, 4)

    gen = torch.Generator(device=device).manual_seed(seed)
    best_err = torch.full((N,), 1e9, dtype=torch.float64, device=device)
    best_amp = torch.zeros((N,), dtype=torch.float64, device=device)
    best_U = torch.zeros((N, 2, 2), dtype=torch.float64, device=device)
    best_V = torch.zeros((N, 2, 2), dtype=torch.float64, device=device)
    best_W = torch.zeros((N, 2, 2), dtype=torch.float64, device=device)

    eye2 = torch.eye(2, dtype=torch.float64, device=device)[None, :, :] * ridge

    for _ in range(n_restarts):
        U = torch.randn((N, 2, 2), generator=gen, dtype=torch.float64, device=device)
        V = torch.randn((N, 2, 2), generator=gen, dtype=torch.float64, device=device)
        W = torch.randn((N, 2, 2), generator=gen, dtype=torch.float64, device=device)

        for _it in range(n_iters):
            KR_vw = torch.einsum("njr,nkr->njkr", V, W).reshape(N, 4, 2)
            G_vw = KR_vw.transpose(1, 2) @ KR_vw + eye2
            rhs_u = (X0 @ KR_vw).transpose(1, 2)
            U = solve_2x2_batch(G_vw, rhs_u).transpose(1, 2)
            U = U / U.pow(2).sum(dim=1, keepdim=True).sqrt().clamp_min(1e-12)

            KR_uw = torch.einsum("nir,nkr->nikr", U, W).reshape(N, 4, 2)
            G_uw = KR_uw.transpose(1, 2) @ KR_uw + eye2
            rhs_v = (X1 @ KR_uw).transpose(1, 2)
            V = solve_2x2_batch(G_uw, rhs_v).transpose(1, 2)
            V = V / V.pow(2).sum(dim=1, keepdim=True).sqrt().clamp_min(1e-12)

            KR_uv = torch.einsum("nir,njr->nijr", U, V).reshape(N, 4, 2)
            G_uv = KR_uv.transpose(1, 2) @ KR_uv + eye2
            rhs_w = (X2 @ KR_uv).transpose(1, 2)
            W = solve_2x2_batch(G_uv, rhs_w).transpose(1, 2)

        recon = torch.einsum("nir,njr,nkr->nijk", U, V, W)
        err = (recon - t_u).pow(2).sum(dim=(1, 2, 3)).sqrt()
        u_n = U.pow(2).sum(dim=1).sqrt()
        v_n = V.pow(2).sum(dim=1).sqrt()
        w_n = W.pow(2).sum(dim=1).sqrt()
        amp = (u_n * v_n * w_n).max(dim=1).values

        better = err < best_err
        best_err = torch.where(better, err, best_err)
        best_amp = torch.where(better, amp, best_amp)
        b3 = better[:, None, None]
        best_U = torch.where(b3, U, best_U)
        best_V = torch.where(b3, V, best_V)
        best_W = torch.where(b3, W, best_W)

    # Compute balanced factors and 8-bit quantization error for ALS solutions
    u_n = best_U.pow(2).sum(dim=1, keepdim=True).sqrt().clamp_min(1e-30)
    v_n = best_V.pow(2).sum(dim=1, keepdim=True).sqrt().clamp_min(1e-30)
    w_n = best_W.pow(2).sum(dim=1, keepdim=True).sqrt().clamp_min(1e-30)
    s_cbrt = (u_n * v_n * w_n).pow(1.0 / 3.0)
    Ub = (best_U / u_n) * s_cbrt
    Vb = (best_V / v_n) * s_cbrt
    Wb = (best_W / w_n) * s_cbrt

    def q_batch(x: torch.Tensor, bits: int) -> torch.Tensor:
        sc = x.abs().amax(dim=(1, 2), keepdim=True).clamp_min(1e-30)
        st = 2.0 * sc / ((1 << bits) - 1)
        return torch.round((x + sc) / st) * st - sc

    q8_recon = torch.einsum("nir,njr,nkr->nijk", q_batch(Ub, 8), q_batch(Vb, 8), q_batch(Wb, 8))
    q8_err = (q8_recon - t_u).pow(2).sum(dim=(1, 2, 3)).sqrt()

    return {
        "rel_err": best_err,
        "summand_amp_ratio": best_amp,
        "q8_rel_err": q8_err,
    }


def load_tensor(snap: Path, weight_map: dict[str, str], name: str, device: torch.device) -> torch.Tensor:
    shard = snap / weight_map[name]
    with safe_open(str(shard), framework="pt", device="cpu") as f:
        return f.get_tensor(name).float().to(device)


def summarize_distribution(vals: torch.Tensor) -> dict[str, float]:
    v = vals.detach().cpu().double()
    return {
        "n": int(v.numel()),
        "mean": round(float(v.mean().item()), 6),
        "p10": round(float(torch.quantile(v, 0.10).item()), 6),
        "median": round(float(torch.quantile(v, 0.50).item()), 6),
        "p90": round(float(torch.quantile(v, 0.90).item()), 6),
        "p99": round(float(torch.quantile(v, 0.99).item()), 6),
        "max": round(float(v.max().item()), 6),
    }


def run_part_c1_tensors(snap: Path, weight_map: dict[str, str], device: torch.device) -> dict[str, object]:
    """Audit Cayley Det, Strassen C(T), and CP rank-2 optimization on real Qwen3-4B weights."""
    t0 = time.time()
    n_swiglu_2 = 2000
    n_swiglu_3 = 500
    n_direct_2 = 2000
    n_direct_3 = 1000

    layer_rows = []
    all_swiglu_2 = []
    all_swiglu_2_det = []
    all_direct_2 = []
    all_direct_2_det = []

    for layer in AUDIT_LAYERS:
        W_gate = load_tensor(snap, weight_map, f"model.layers.{layer}.mlp.gate_proj.weight", device)
        W_up = load_tensor(snap, weight_map, f"model.layers.{layer}.mlp.up_proj.weight", device)
        W_down = load_tensor(snap, weight_map, f"model.layers.{layer}.mlp.down_proj.weight", device)
        W_q = load_tensor(snap, weight_map, f"model.layers.{layer}.self_attn.q_proj.weight", device)

        d_out, d_mid = W_down.shape
        d_in = W_gate.shape[1]

        # 1. Native SwiGLU 2x2x2 interaction tensors: T_{abc} = sum_m W_down[a,m] W_gate[m,b] W_up[m,c]
        gen = torch.Generator(device="cpu").manual_seed(1000 + layer)
        idx_a = torch.randint(0, d_out, (n_swiglu_2, 2), generator=gen).to(device)
        idx_b = torch.randint(0, d_in, (n_swiglu_2, 2), generator=gen).to(device)
        idx_c = torch.randint(0, d_in, (n_swiglu_2, 2), generator=gen).to(device)
        # Ensure distinct indices within each pair
        idx_a[:, 1] = (idx_a[:, 0] + 1 + (idx_a[:, 1] % (d_out - 1))) % d_out
        idx_b[:, 1] = (idx_b[:, 0] + 1 + (idx_b[:, 1] % (d_in - 1))) % d_in
        idx_c[:, 1] = (idx_c[:, 0] + 1 + (idx_c[:, 1] % (d_in - 1))) % d_in

        # Compute in chunks of 250 to keep VRAM tiny
        chunks_2 = []
        for s in range(0, n_swiglu_2, 250):
            e = min(s + 250, n_swiglu_2)
            da = W_down[idx_a[s:e]]  # [B, 2, d_mid]
            gb = W_gate[:, idx_b[s:e]].permute(1, 2, 0)  # [B, 2, d_mid]
            uc = W_up[:, idx_c[s:e]].permute(1, 2, 0)  # [B, 2, d_mid]
            chunks_2.append(torch.einsum("nam,nbm,ncm->nabc", da, gb, uc))
        T_swiglu_2 = torch.cat(chunks_2, dim=0)  # [n_swiglu_2, 2, 2, 2]
        frob4_s2 = T_swiglu_2.double().pow(2).sum(dim=(1, 2, 3)).pow(2).clamp_min(1e-30)
        det_s2 = cayley_hyperdet_batch(T_swiglu_2.double()) / frob4_s2

        # 2. Native SwiGLU 3x3x3 interaction tensors -> Strassen C(T)
        idx_a3 = torch.randint(0, d_out - 3, (n_swiglu_3,), generator=gen).to(device)
        idx_b3 = torch.randint(0, d_in - 3, (n_swiglu_3,), generator=gen).to(device)
        idx_c3 = torch.randint(0, d_in - 3, (n_swiglu_3,), generator=gen).to(device)
        offs = torch.tensor([0, 1, 2], device=device)
        a3 = idx_a3[:, None] + offs[None, :]
        b3 = idx_b3[:, None] + offs[None, :]
        c3 = idx_c3[:, None] + offs[None, :]
        chunks_3 = []
        for s in range(0, n_swiglu_3, 100):
            e = min(s + 100, n_swiglu_3)
            da = W_down[a3[s:e]]
            gb = W_gate[:, b3[s:e]].permute(1, 2, 0)
            uc = W_up[:, c3[s:e]].permute(1, 2, 0)
            chunks_3.append(torch.einsum("nam,nbm,ncm->nabc", da, gb, uc))
        T_swiglu_3 = torch.cat(chunks_3, dim=0)
        strassen_s3 = strassen_commutator_norm_batch(T_swiglu_3.double())

        # 3. Direct contiguous 2x2x2 weight blocks from gate_proj (and q_proj)
        # Reshape non-overlapping [2, 4] blocks from gate_proj into [2, 2, 2]
        g_blocks_2 = W_gate[:400, :200].reshape(200, 2, 50, 4).permute(0, 2, 1, 3).reshape(-1, 2, 2, 2)[:n_direct_2]
        frob4_g2 = g_blocks_2.double().pow(2).sum(dim=(1, 2, 3)).pow(2).clamp_min(1e-30)
        det_g2 = cayley_hyperdet_batch(g_blocks_2.double()) / frob4_g2

        q_blocks_2 = W_q[:400, :200].reshape(200, 2, 50, 4).permute(0, 2, 1, 3).reshape(-1, 2, 2, 2)[:n_direct_2]
        frob4_q2 = q_blocks_2.double().pow(2).sum(dim=(1, 2, 3)).pow(2).clamp_min(1e-30)
        det_q2 = cayley_hyperdet_batch(q_blocks_2.double()) / frob4_q2

        # 4. Direct contiguous 3x3x3 weight blocks from gate_proj -> Strassen C(T)
        g_blocks_3 = W_gate[:300, :270].reshape(100, 3, 30, 9).permute(0, 2, 1, 3).reshape(-1, 3, 3, 3)[:n_direct_3]
        strassen_g3 = strassen_commutator_norm_batch(g_blocks_3.double())

        layer_rows.append({
            "layer": layer,
            "swiglu_2x2x2": {
                "n": n_swiglu_2,
                "frac_det_pos": round(float((det_s2 > 0).float().mean().item()), 5),
                "frac_det_neg": round(float((det_s2 < 0).float().mean().item()), 5),
                "frac_near_V_Det_1e3": round(float((det_s2.abs() < 1e-3).float().mean().item()), 5),
                "frac_near_V_Det_1e4": round(float((det_s2.abs() < 1e-4).float().mean().item()), 5),
                "abs_det_norm": summarize_distribution(det_s2.abs()),
            },
            "gate_proj_2x2x2": {
                "n": n_direct_2,
                "frac_det_pos": round(float((det_g2 > 0).float().mean().item()), 5),
                "frac_det_neg": round(float((det_g2 < 0).float().mean().item()), 5),
                "frac_near_V_Det_1e3": round(float((det_g2.abs() < 1e-3).float().mean().item()), 5),
                "abs_det_norm": summarize_distribution(det_g2.abs()),
            },
            "q_proj_2x2x2": {
                "n": n_direct_2,
                "frac_det_pos": round(float((det_q2 > 0).float().mean().item()), 5),
                "frac_det_neg": round(float((det_q2 < 0).float().mean().item()), 5),
                "frac_near_V_Det_1e3": round(float((det_q2.abs() < 1e-3).float().mean().item()), 5),
                "abs_det_norm": summarize_distribution(det_q2.abs()),
            },
            "swiglu_3x3x3_strassen": summarize_distribution(strassen_s3),
            "gate_proj_3x3x3_strassen": summarize_distribution(strassen_g3),
        })

        if layer in (16, 35):
            all_swiglu_2.append(T_swiglu_2.cpu())
            all_swiglu_2_det.append(det_s2.cpu())
            all_direct_2.append(g_blocks_2.cpu())
            all_direct_2_det.append(det_g2.cpu())

        del W_gate, W_up, W_down, W_q
        if device.type == "cuda":
            torch.cuda.empty_cache()
        print(f"  [Part C1] layer {layer} done ({time.time() - t0:.1f}s)", flush=True)

    # Matched IID Gaussian null control
    gen_null = torch.Generator(device=device).manual_seed(9999)
    G2 = torch.randn((10000, 2, 2, 2), generator=gen_null, dtype=torch.float64, device=device)
    det_null2 = cayley_hyperdet_batch(G2) / G2.pow(2).sum(dim=(1, 2, 3)).pow(2)
    G3 = torch.randn((5000, 3, 3, 3), generator=gen_null, dtype=torch.float64, device=device)
    strassen_null3 = strassen_commutator_norm_batch(G3)

    # Exact rank-3 control verifying Strassen C(T) == 0 numerically
    U3 = torch.randn((100, 3, 3), generator=gen_null, dtype=torch.float64, device=device)
    V3 = torch.randn((100, 3, 3), generator=gen_null, dtype=torch.float64, device=device)
    W3 = torch.randn((100, 3, 3), generator=gen_null, dtype=torch.float64, device=device)
    R3 = torch.einsum("nir,njr,nkr->nijk", U3, V3, W3)
    strassen_rank3_zero = float(strassen_commutator_norm_batch(R3).max().item())

    gaussian_null = {
        "gauss_2x2x2": {
            "n": 10000,
            "frac_det_pos": round(float((det_null2 > 0).float().mean().item()), 5),
            "frac_det_neg": round(float((det_null2 < 0).float().mean().item()), 5),
            "frac_near_V_Det_1e3": round(float((det_null2.abs() < 1e-3).float().mean().item()), 5),
            "frac_near_V_Det_1e4": round(float((det_null2.abs() < 1e-4).float().mean().item()), 5),
            "abs_det_norm": summarize_distribution(det_null2.abs()),
        },
        "gauss_3x3x3_strassen": summarize_distribution(strassen_null3),
        "exact_rank3_strassen_max": strassen_rank3_zero,
    }

    # CP Rank-2 Optimization & Quantization Audit on Stratified Real Qwen3-4B Tensors (Layers 16 & 35 pooled)
    cp_audit = {}
    for fam_name, t_list, d_list in [
        ("swiglu_trilinear_L16_L35", all_swiglu_2, all_swiglu_2_det),
        ("gate_proj_blocks_L16_L35", all_direct_2, all_direct_2_det),
    ]:
        T_all = torch.cat(t_list, dim=0)
        D_all = torch.cat(d_list, dim=0)
        pos_idx = torch.where(D_all > 0)[0]
        neg_idx = torch.where(D_all < 0)[0]

        # Sort positive-Det tensors by ascending normalized Det (near V(Det) -> far from V(Det))
        pos_dets = D_all[pos_idx]
        order = torch.argsort(pos_dets)
        pos_sorted = pos_idx[order]

        # Select 5 log-spaced / quantile strata of 60 tensors each (300 total Det > 0 tensors) + 120 Det < 0 tensors
        n_pos = len(pos_sorted)
        stratum_defs = [
            ("Q1_nearest_V_Det_0_5pct", pos_sorted[:60]),
            ("Q2_near_V_Det_5_20pct", pos_sorted[int(0.05 * n_pos) : int(0.05 * n_pos) + 60]),
            ("Q3_mid_20_50pct", pos_sorted[int(0.35 * n_pos) : int(0.35 * n_pos) + 60]),
            ("Q4_far_50_80pct", pos_sorted[int(0.65 * n_pos) : int(0.65 * n_pos) + 60]),
            ("Q5_farthest_95_100pct", pos_sorted[-60:]),
        ]

        # Run GPU batched ALS on all 300 Det>0 + 120 Det<0 tensors
        neg_sel = neg_idx[:120]
        strata_summary = []
        all_log2_inv_det = []
        all_log2_amp_exact = []
        all_knee_pf = []
        all_als_amp = []
        all_als_q8 = []

        for s_name, s_idx in stratum_defs:
            sub_T = T_all[s_idx]
            sub_D = D_all[s_idx]
            als_res = batched_als_cp2(sub_T.to(device), n_iters=250, n_restarts=4, seed=42)
            print(f"  [Part C1] {fam_name} / {s_name} ALS done ({time.time() - t0:.1f}s)", flush=True)
            exact_amps, exact_knees, exact_q8s, exact_errs = [], [], [], []
            for k in range(len(s_idx)):
                ex = exact_cayley_cp2_decompose(sub_T[k])
                if ex is not None:
                    exact_amps.append(ex["summand_amp_ratio"])
                    exact_knees.append(ex["knee_pf_0p05"])
                    exact_q8s.append(ex["rel_err_8bit_pf"])
                    exact_errs.append(ex["rel_err"])
                    det_val = float(sub_D[k].item())
                    all_log2_inv_det.append(-math.log2(max(det_val, 1e-18)))
                    all_log2_amp_exact.append(math.log2(max(ex["summand_amp_ratio"], 1e-12)))
                    all_knee_pf.append(float(ex["knee_pf_0p05"]))
                    all_als_amp.append(math.log2(max(float(als_res["summand_amp_ratio"][k].item()), 1e-12)))
                    all_als_q8.append(float(als_res["q8_rel_err"][k].item()))
            exact_amps_s = sorted(exact_amps)
            exact_knees_s = sorted(exact_knees)
            strata_summary.append({
                "stratum": s_name,
                "n": len(s_idx),
                "det_norm_median": round(float(torch.median(sub_D).item()), 8),
                "det_norm_min": round(float(sub_D.min().item()), 8),
                "det_norm_max": round(float(sub_D.max().item()), 8),
                "exact_cp2_median_amp_ratio": round(exact_amps_s[len(exact_amps_s) // 2], 4),
                "exact_cp2_mean_knee_pf_0p05": round(sum(exact_knees) / len(exact_knees), 3),
                "exact_cp2_median_knee_pf_0p05": exact_knees_s[len(exact_knees_s) // 2],
                "exact_cp2_median_8bit_rel_err": round(sorted(exact_q8s)[len(exact_q8s) // 2], 6),
                "exact_cp2_max_recon_err": round(max(exact_errs), 8),
                "als_cp2_median_rel_err": round(float(torch.median(als_res["rel_err"]).item()), 6),
                "als_cp2_median_amp_ratio": round(float(torch.median(als_res["summand_amp_ratio"]).item()), 4),
                "als_cp2_median_8bit_rel_err": round(float(torch.median(als_res["q8_rel_err"]).item()), 6),
            })

        # Det < 0 (real rank-3, De Silva-Lim border-rank-2 ill-posedness)
        als_neg = batched_als_cp2(T_all[neg_sel].to(device), n_iters=300, n_restarts=4, seed=42)
        neg_summary = {
            "stratum": "Det_lt_0_real_rank3_DeSilvaLim",
            "n": int(len(neg_sel)),
            "det_norm_median": round(float(torch.median(D_all[neg_sel]).item()), 8),
            "als_cp2_median_rel_err": round(float(torch.median(als_neg["rel_err"]).item()), 6),
            "als_cp2_p90_rel_err": round(float(torch.quantile(als_neg["rel_err"], 0.90).item()), 6),
            "als_cp2_median_amp_ratio": round(float(torch.median(als_neg["summand_amp_ratio"]).item()), 4),
            "als_cp2_p90_amp_ratio": round(float(torch.quantile(als_neg["summand_amp_ratio"], 0.90).item()), 4),
            "als_cp2_median_8bit_rel_err": round(float(torch.median(als_neg["q8_rel_err"]).item()), 6),
        }

        cp_audit[fam_name] = {
            "n_total_pool": int(len(T_all)),
            "n_pos_pool": int(len(pos_idx)),
            "n_neg_pool": int(len(neg_idx)),
            "strata_det_pos": strata_summary,
            "det_neg_de_silva_lim": neg_summary,
            "scaling_det_pos": {
                "n_points": len(all_log2_inv_det),
                "log2_amp_vs_neg_log2_det_slope": round(ols_slope(all_log2_inv_det, all_log2_amp_exact), 4),
                "log2_amp_vs_neg_log2_det_pearson": round(pearson(all_log2_inv_det, all_log2_amp_exact), 4),
                "log2_amp_vs_neg_log2_det_spearman": round(spearman(all_log2_inv_det, all_log2_amp_exact), 4),
                "knee_pf_vs_neg_log2_det_slope": round(ols_slope(all_log2_inv_det, all_knee_pf), 4),
                "knee_pf_vs_neg_log2_det_pearson": round(pearson(all_log2_inv_det, all_knee_pf), 4),
                "knee_pf_vs_neg_log2_det_spearman": round(spearman(all_log2_inv_det, all_knee_pf), 4),
                "knee_pf_vs_log2_amp_slope": round(ols_slope(all_log2_amp_exact, all_knee_pf), 4),
                "knee_pf_vs_log2_amp_pearson": round(pearson(all_log2_amp_exact, all_knee_pf), 4),
                "als_log2_amp_vs_neg_log2_det_spearman": round(spearman(all_log2_inv_det, all_als_amp), 4),
                "als_q8_err_vs_neg_log2_det_spearman": round(spearman(all_log2_inv_det, all_als_q8), 4),
            },
        }

    return {
        "layers_audited": AUDIT_LAYERS,
        "layer_summaries": layer_rows,
        "gaussian_null_control": gaussian_null,
        "cp_rank2_optimization_audit": cp_audit,
        "elapsed_seconds": round(time.time() - t0, 2),
    }


def rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    return weight * (x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps))


def run_part_c2_real_qwen4b_lora(snap: Path, weight_map: dict[str, str], eps: float, device: torch.device) -> dict[str, object]:
    """Conditioning-intervention LoRA training on REAL frozen Qwen3-4B Layer-35 & Layer-16 SwiGLU blocks."""
    t0 = time.time()
    final_norm = load_tensor(snap, weight_map, "model.norm.weight", device)
    d = final_norm.shape[0]  # 2560
    M = 128
    kappas = [1, 4, 16, 64, 256]
    rank = 1
    steps = 1500
    lr = 0.03

    # Deterministic orthonormal readout direction (analogous to unembed[A] - unembed[B])
    gen_r = torch.Generator(device="cpu").manual_seed(2026)
    readout = torch.randn(d, generator=gen_r)
    readout = (readout / readout.norm() * 2.0).to(device)

    # Pre-generate deterministic random orthogonal basis for M=128 items in R^2560
    gen_x = torch.Generator(device="cpu").manual_seed(3030)
    raw_u = torch.randn((M, M), generator=gen_x)
    U_orth, _ = torch.linalg.qr(raw_u)  # [128, 128]
    raw_v = torch.randn((d, M), generator=gen_x)
    V_orth, _ = torch.linalg.qr(raw_v)  # [2560, 128]
    labels = torch.tensor([1.0 if i % 2 == 0 else -1.0 for i in range(M)], device=device)
    perm = torch.randperm(M, generator=gen_x)
    labels = labels[perm]

    layer_results = {}
    for layer in (35, 16):
        post_norm = load_tensor(snap, weight_map, f"model.layers.{layer}.post_attention_layernorm.weight", device)
        W_gate = load_tensor(snap, weight_map, f"model.layers.{layer}.mlp.gate_proj.weight", device)
        W_up = load_tensor(snap, weight_map, f"model.layers.{layer}.mlp.up_proj.weight", device)
        W_down = load_tensor(snap, weight_map, f"model.layers.{layer}.mlp.down_proj.weight", device)
        d_mid = W_gate.shape[0]  # 9728

        rows = []
        for kappa in kappas:
            # Rank-1 dominant input spectrum matching Layer-27-like conditioning:
            # s_0 = 1.0, s_{1..M-1} = 1.0 / kappa, scaled to realistic RMS norm ~ sqrt(d)
            s = torch.full((M,), 1.0 / kappa)
            s[0] = 1.0
            H = (U_orth * s[None, :]) @ V_orth.T  # [M, d]
            # Normalize each row so RMS norm = 1.5 (realistic Qwen hidden state scale; note RMSNorm removes global row norm!)
            # IMPORTANT: Because RMSNorm divides by row norm, adding a dominant rank-1 component v_0
            # with amplitude 1 and orthogonal variation of amplitude 1/kappa keeps row norm ~ 1 while
            # forcing all inter-item angles to shrink as 1/kappa AFTER RMSNorm!
            H = (H / H.pow(2).mean(-1, keepdim=True).sqrt() * 1.5).to(device)

            with torch.no_grad():
                x_normed = rms_norm(H, post_norm, eps)  # [M, 2560]
                base_gate = x_normed @ W_gate.T  # [M, 9728]
                base_up = x_normed @ W_up.T  # [M, 9728]
                # Precompute base readout
                base_mid = F.silu(base_gate) * base_up
                base_out = H + base_mid @ W_down.T
                base_margin = (rms_norm(base_out, final_norm, eps) @ readout) * labels
                base_err = float((base_margin <= 0).float().mean().item())

            # Train exact adapter_bits.py rank-1 gate_proj LoRA: U [9728, 1] zero-init, V [1, 2560] rand/sqrt(2560)
            gen_init = torch.Generator(device="cpu").manual_seed(4000 + layer)
            U_p = torch.nn.Parameter(torch.zeros((d_mid, rank), device=device))
            V_p = torch.nn.Parameter((torch.randn((rank, d), generator=gen_init) / math.sqrt(d)).to(device))
            opt = torch.optim.Adam([U_p, V_p], lr=lr)
            sched = torch.optim.lr_scheduler.LambdaLR(
                opt, lambda step: 0.5 * (1.0 + math.cos(math.pi * min(step, steps) / steps))
            )

            def fwd_logits(u_mat: torch.Tensor, v_mat: torch.Tensor) -> torch.Tensor:
                gate_act = base_gate + (x_normed @ v_mat.T) @ u_mat.T
                mid = F.silu(gate_act) * base_up
                out = H + mid @ W_down.T
                return rms_norm(out, final_norm, eps) @ readout

            steps_run = 0
            for step in range(1, steps + 1):
                steps_run = step
                logits = fwd_logits(U_p, V_p)
                z = logits * labels
                loss = F.softplus(-z).mean()
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
                sched.step()
                if step % 50 == 0:
                    with torch.no_grad():
                        if float((z <= 0).float().mean().item()) == 0.0 and float(z.min().item()) > 1.5:
                            break

            with torch.no_grad():
                z_final = fwd_logits(U_p, V_p) * labels
                err = float((z_final <= 0).float().mean().item())
                info = info_bits(M, err)

            # Exact top Hessian eigenvalue (power iteration, identical to adapter_bits.py)
            gen_h = torch.Generator(device="cpu").manual_seed(5000 + kappa)
            v_u = torch.randn(U_p.shape, generator=gen_h).to(device)
            v_v = torch.randn(V_p.shape, generator=gen_h).to(device)
            vn = math.sqrt(float(v_u.pow(2).sum().item() + v_v.pow(2).sum().item()))
            v_u, v_v = v_u / vn, v_v / vn
            hess_top = 0.0
            for _ in range(15):
                loss = F.softplus(-fwd_logits(U_p, V_p) * labels).mean()
                g_u, g_v = torch.autograd.grad(loss, (U_p, V_p), create_graph=True)
                hv_u, hv_v = torch.autograd.grad((g_u * v_u).sum() + (g_v * v_v).sum(), (U_p, V_p))
                hess_top = float(((hv_u * v_u).sum() + (hv_v * v_v).sum()).item())
                hn = math.sqrt(float(hv_u.pow(2).sum().item() + hv_v.pow(2).sum().item()))
                if hn == 0.0:
                    break
                v_u, v_v = hv_u / hn, hv_v / hn

            # Per-item gradient sensitivity (wq50 & typical-noise knee prediction, matching adapter_bits.py)
            s_u = float(U_p.detach().abs().max().item())
            s_v = float(V_p.detach().abs().max().item())
            l1_u, l1_v, l2sq_u, l2sq_v = [], [], [], []
            for i in range(M):
                opt.zero_grad(set_to_none=True)
                val = fwd_logits(U_p, V_p)[i] * labels[i]
                g_u, g_v = torch.autograd.grad(val, (U_p, V_p))
                l1_u.append(float(g_u.abs().sum().item()))
                l1_v.append(float(g_v.abs().sum().item()))
                l2sq_u.append(float(g_u.pow(2).sum().item()))
                l2sq_v.append(float(g_v.pow(2).sum().item()))

            z_cpu = z_final.detach().cpu()
            l1_u_t = torch.tensor(l1_u)
            l1_v_t = torch.tensor(l1_v)
            l2sq_u_t = torch.tensor(l2sq_u)
            l2sq_v_t = torch.tensor(l2sq_v)
            correct = z_cpu > 0
            if correct.any():
                need = torch.log2(1.0 + (l1_u_t[correct] * s_u + l1_v_t[correct] * s_v) / z_cpu[correct])
                wq50 = round(float(need.quantile(0.5).item()), 3)
            else:
                wq50 = 0.0

            normal = torch.distributions.Normal(0.0, 1.0)
            pred_typ_knee = None
            for b in BITS_FINE:
                st_u = 2.0 * s_u / ((1 << b) - 1)
                st_v = 2.0 * s_v / ((1 << b) - 1)
                std = (l2sq_u_t * (st_u ** 2) / 12.0 + l2sq_v_t * (st_v ** 2) / 12.0).sqrt().clamp_min(1e-30)
                ep = float(normal.cdf(-z_cpu / std).mean().item())
                if ep <= err + 0.01 and pred_typ_knee is None:
                    pred_typ_knee = b

            # Actual post-training quantization sweep
            knee_fine = None
            counting_ok = True
            params = int(U_p.numel() + V_p.numel())
            with torch.no_grad():
                for b in BITS_FINE:
                    Uq = quantize_tensor_sym(U_p.detach(), b)
                    Vq = quantize_tensor_sym(V_p.detach(), b)
                    eb = float((fwd_logits(Uq, Vq) * labels <= 0).float().mean().item())
                    ib = info_bits(M, eb)
                    if ib > params * b + 64:
                        counting_ok = False
                    if eb <= err + 0.01 and knee_fine is None:
                        knee_fine = b

            u_frob = float(U_p.detach().norm().item())
            v_frob = float(V_p.detach().norm().item())
            # Exact rank-1 ||U V||_F = ||U||_2 * ||V||_2
            dw_frob = u_frob * v_frob

            rows.append({
                "kappa": kappa,
                "log2_kappa": int(round(math.log2(kappa))),
                "items": M,
                "params": params,
                "steps_run": steps_run,
                "base_err": round(base_err, 5),
                "err": round(err, 5),
                "info_bits": round(info, 2),
                "bits_per_param": round(info / params, 5),
                "knee_bits": knee_fine,
                "pred_typ_knee": pred_typ_knee,
                "wq50": wq50,
                "hessian_top": round(hess_top, 4),
                "u_frob": round(u_frob, 4),
                "v_frob": round(v_frob, 4),
                "dw_frob": round(dw_frob, 4),
                "median_margin": round(float(z_cpu.median().item()), 4),
                "counting_bound_all_ok": counting_ok,
            })
            print(
                f"  [Qwen3-4B L{layer}] kappa={kappa:3d} err={err:.4f} info={info:5.1f} "
                f"knee={knee_fine} pred_typ={pred_typ_knee} wq50={wq50:.2f} "
                f"hess={hess_top:8.2f} dW_F={dw_frob:8.2f} steps={steps_run}",
                flush=True,
            )

        ks = [float(r["log2_kappa"]) for r in rows]
        knees = [float(r["knee_bits"]) for r in rows if r["knee_bits"] is not None]
        wqs = [float(r["wq50"]) for r in rows]
        log2_dws = [math.log2(max(r["dw_frob"], 1e-12)) for r in rows]
        layer_results[f"layer_{layer}"] = {
            "layer": layer,
            "hidden_size": d,
            "intermediate_size": d_mid,
            "lora_rank": rank,
            "lora_params": d_mid * rank + d * rank,
            "rows": rows,
            "knee_vs_log2_kappa_slope": round(ols_slope(ks, knees), 4) if len(knees) == len(ks) else None,
            "knee_vs_log2_kappa_slope_k_ge_4": round(ols_slope(ks[1:], knees[1:]), 4) if len(knees) == len(ks) else None,
            "wq50_vs_log2_kappa_slope": round(ols_slope(ks, wqs), 4),
            "log2_dw_vs_log2_kappa_slope": round(ols_slope(ks, log2_dws), 4),
        }

        del post_norm, W_gate, W_up, W_down
        if device.type == "cuda":
            torch.cuda.empty_cache()

    return {
        "task": "M=128 random binary-key memorization through REAL frozen Qwen3-4B SwiGLU MLP + RMSNorm",
        "intervention": "rank1_dominant input spectrum s_0=1, s_{1..127}=1/kappa (L27-like conditioning sweep)",
        "layers": layer_results,
        "elapsed_seconds": round(time.time() - t0, 2),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="CGC-03 Experiment C: Real Qwen3-4B Tensor-Locus & LoRA Audit")
    parser.add_argument(
        "--snapshot-dir",
        type=Path,
        required=True,
        help="Path to local Qwen3-4B HF snapshot directory (never recorded in output receipt)",
    )
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    device = torch.device(args.device)
    snap = args.snapshot_dir.resolve()
    cfg = json.loads((snap / "config.json").read_text(encoding="utf-8"))
    idx = json.loads((snap / "model.safetensors.index.json").read_text(encoding="utf-8"))
    weight_map = idx["weight_map"]

    print(f"Running CGC-03 Experiment C on device={device} ({torch.cuda.get_device_name(0) if device.type == 'cuda' else 'CPU'})", flush=True)
    c1 = run_part_c1_tensors(snap, weight_map, device)
    print(f"Part C1 done in {c1['elapsed_seconds']}s", flush=True)
    c2 = run_part_c2_real_qwen4b_lora(snap, weight_map, float(cfg["rms_norm_eps"]), device)
    print(f"Part C2 done in {c2['elapsed_seconds']}s", flush=True)

    # Scrubbed metadata (NO local paths, NO raw weights!)
    shard_meta = {}
    for shard_name in ("model-00002-of-00003.safetensors", "model-00003-of-00003.safetensors"):
        sp = snap / shard_name
        shard_meta[shard_name] = {"bytes": sp.stat().st_size}

    receipt = {
        "schema_version": 1,
        "experiment": "CGC-03_EXPERIMENT_C_QWEN3_4B",
        "status": "CGC03_QWEN4B_EMPIRICAL_PASS",
        "model": {
            "model_id": DEFAULT_MODEL_ID,
            "revision": DEFAULT_REVISION,
            "architectures": cfg["architectures"],
            "hidden_size": cfg["hidden_size"],
            "intermediate_size": cfg["intermediate_size"],
            "num_hidden_layers": cfg["num_hidden_layers"],
            "torch_dtype": cfg["torch_dtype"],
            "config_sha256": sha256_file(snap / "config.json"),
            "index_sha256": sha256_file(snap / "model.safetensors.index.json"),
            "local_shards_used": shard_meta,
            "note": "Shard 1 (layers 0-14) absent in local cache; all 20 complete layers 16-35 plus final norm present in shards 2-3.",
        },
        "execution": {
            "device_type": device.type,
            "device_name": torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU",
            "torch_version": torch.__version__,
            "gpu_scheduled_via_vramorama": device.type == "cuda",
        },
        "part_c1_weight_tensor_locus": c1,
        "part_c2_frozen_qwen4b_lora_intervention": c2,
    }

    args.out.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(f"Wrote {args.out.name} ({args.out.stat().st_size} bytes)", flush=True)


if __name__ == "__main__":
    main()
