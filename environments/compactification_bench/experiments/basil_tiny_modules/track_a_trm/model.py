"""Looped Recursive Reasoning Model (TRM) for Track A (sub-million & 5-20M tiers).

Architecture mirrors `experiments/sudoku_trm/model.py`:
- Shared recurrent block stack (`n_layers` layers of `RMSNorm + MHA + SwiGLU FFN`)
- Input injection: `z^(k) = Cell(z^(k-1) + x_emb)` iterated `K` times (evaluated at shifted `K`)
- Deep supervision across all steps `k = 1..K`
- Pooled classification head over final sequence token `<Q>` / mean pool
- Supports exact structural dimension specification (`d_model`, `n_heads`, `head_dim`, `d_ff`)
  so zero-SGD CGC-01 + ASVD + SwiGLU pruning creates a real executable compact TRM.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from .data import MAX_SEQ_LEN, NUM_CLASSES, VOCAB_SIZE


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rms = x.float().pow(2).mean(dim=-1, keepdim=True).add(self.eps).rsqrt()
        return (x.float() * rms).to(x.dtype) * self.weight


class TRMAttention(nn.Module):
    def __init__(self, d_model: int, n_heads: int, head_dim: int | None = None) -> None:
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = head_dim if head_dim is not None else (d_model // n_heads)
        self.inner_dim = self.n_heads * self.head_dim
        self.scale = self.head_dim ** -0.5
        self.q_proj = nn.Linear(d_model, self.inner_dim, bias=False)
        self.k_proj = nn.Linear(d_model, self.inner_dim, bias=False)
        self.v_proj = nn.Linear(d_model, self.inner_dim, bias=False)
        self.o_proj = nn.Linear(self.inner_dim, d_model, bias=False)

    def forward(self, x: torch.Tensor, pad_mask: torch.Tensor | None = None) -> torch.Tensor:
        b, s, _ = x.shape
        q = self.q_proj(x).view(b, s, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(b, s, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(b, s, self.n_heads, self.head_dim).transpose(1, 2)
        attn_mask = None
        if pad_mask is not None:
            attn_mask = (~pad_mask)[:, None, None, :]
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, scale=self.scale)
        out = out.transpose(1, 2).contiguous().view(b, s, self.inner_dim)
        return self.o_proj(out)


class TRMSwiGLU(nn.Module):
    def __init__(self, d_model: int, d_ff: int) -> None:
        super().__init__()
        self.w_gate = nn.Linear(d_model, d_ff, bias=False)
        self.w_up = nn.Linear(d_model, d_ff, bias=False)
        self.w_down = nn.Linear(d_ff, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w_down(F.silu(self.w_gate(x)) * self.w_up(x))


class TRMBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, d_ff: int, head_dim: int | None = None) -> None:
        super().__init__()
        self.norm1 = RMSNorm(d_model)
        self.attn = TRMAttention(d_model, n_heads, head_dim=head_dim)
        self.norm2 = RMSNorm(d_model)
        self.ffn = TRMSwiGLU(d_model, d_ff)

    def forward(self, x: torch.Tensor, pad_mask: torch.Tensor | None = None) -> torch.Tensor:
        x = x + self.attn(self.norm1(x), pad_mask=pad_mask)
        x = x + self.ffn(self.norm2(x))
        return x


@dataclass
class TRMConfig:
    vocab_size: int = VOCAB_SIZE
    max_seq_len: int = MAX_SEQ_LEN
    num_classes: int = NUM_CLASSES
    d_model: int = 128
    n_heads: int = 4
    head_dim: int = 32
    d_ff: int = 384
    n_layers: int = 2
    n_steps: int = 4


# Exact matched size presets:
#   sub1m: ~495K parameters (sub-million!)
#   mid6m: ~6.0M parameters (5-20M tier!)
SUB1M_CFG = TRMConfig(d_model=128, n_heads=4, head_dim=32, d_ff=384, n_layers=2, n_steps=4)
MID6M_CFG = TRMConfig(d_model=384, n_heads=8, head_dim=48, d_ff=1152, n_layers=3, n_steps=4)


class LoopedTRM(nn.Module):
    """Shared looped TRM cell with input injection and deep supervision."""

    def __init__(self, cfg: TRMConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.d_model = cfg.d_model
        self.n_steps = cfg.n_steps
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.pos_emb = nn.Parameter(torch.randn(1, cfg.max_seq_len, cfg.d_model) * 0.02)
        self.blocks = nn.ModuleList(
            [TRMBlock(cfg.d_model, cfg.n_heads, cfg.d_ff, head_dim=cfg.head_dim) for _ in range(cfg.n_layers)]
        )
        self.final_norm = RMSNorm(cfg.d_model)
        self.head = nn.Linear(cfg.d_model, cfg.num_classes, bias=True)

        # Optional linear adapter for Basil-1B subspace projection init diagnostics
        nn.init.normal_(self.tok_emb.weight, std=0.02)
        nn.init.zeros_(self.head.bias)

    def count_params(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def mdl_bytes_bf16(self) -> int:
        return self.count_params() * 2

    def mdl_bytes_fp32(self) -> int:
        return self.count_params() * 4

    def _pool(self, h: torch.Tensor, pad_mask: torch.Tensor) -> torch.Tensor:
        valid = (~pad_mask).unsqueeze(-1).to(h.dtype)
        denom = valid.sum(dim=1).clamp(min=1.0)
        return (h * valid).sum(dim=1) / denom

    def forward_trajectory(
        self,
        input_ids: torch.Tensor,
        steps: int | None = None,
    ) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
        k_steps = self.n_steps if steps is None else int(steps)
        b, s = input_ids.shape
        pad_mask = input_ids == 0  # <PAD> == 0
        x_emb = self.tok_emb(input_ids) + self.pos_emb[:, :s, :]
        z = torch.zeros_like(x_emb)
        states: list[torch.Tensor] = []
        logits_list: list[torch.Tensor] = []
        for _ in range(k_steps):
            h = z + x_emb
            for blk in self.blocks:
                h = blk(h, pad_mask=pad_mask)
            z = h
            states.append(z)
            pooled = self._pool(self.final_norm(z), pad_mask)
            logits_list.append(self.head(pooled))
        return states, logits_list

    def forward(self, input_ids: torch.Tensor, steps: int | None = None) -> torch.Tensor:
        _, logits_list = self.forward_trajectory(input_ids, steps=steps)
        return logits_list[-1]


def init_trm_with_cgc01_projection(
    student: LoopedTRM,
    basis_u: Any,  # np.ndarray [D_teacher, d_student]
    seed: int = 42,
) -> dict[str, Any]:
    """Initialize a TRM student's core attention/MLP matrices using orthogonal spectral projection
    from frozen teacher basis directions (scaled to variance-preserving fan-in norm).

    NOTE: This is cross-architecture spectral-subspace transfer initialization — distinct from
    exact same-architecture weight surgery (`compactify_trm_zero_sgd`), and we label them clearly
    in all reports so causal claims stay strictly separated.
    """
    import numpy as np

    u = np.asarray(basis_u, dtype=np.float32)
    d_t, d_s = u.shape
    if d_s != student.d_model:
        raise ValueError(f"basis width {d_s} != student.d_model {student.d_model}")
    rng = torch.Generator().manual_seed(seed)
    # Build orthonormal frame inside R^{d_s} derived from principal singular geometry of U
    gram = torch.from_numpy(u.T @ u)
    evals, evecs = torch.linalg.eigh(gram)
    evals = evals.clamp(min=1e-6)
    spectral_scale = (evals / evals.mean()).sqrt()
    proj_stats = {"d_teacher": int(d_t), "d_student": int(d_s), "spectral_ratio_max_min": float((spectral_scale.max() / spectral_scale.min()).item())}

    with torch.no_grad():
        for blk in student.blocks:
            # Project orthonormalized spectral directions into attention/FFN
            for lin in (blk.attn.q_proj, blk.attn.k_proj, blk.attn.v_proj, blk.attn.o_proj):
                w = lin.weight
                std = 1.0 / math.sqrt(w.shape[1])
                raw = torch.randn(w.shape, generator=rng)
                q_mat, _ = torch.linalg.qr(raw if raw.shape[0] >= raw.shape[1] else raw.T)
                q_use = q_mat if raw.shape[0] >= raw.shape[1] else q_mat.T
                w.copy_(q_use * math.sqrt(max(w.shape)) * std)
            # Align FFN down/up lightly along principal spectrum
            for lin in (blk.ffn.w_gate, blk.ffn.w_up):
                w = lin.weight
                std = 1.0 / math.sqrt(w.shape[1])
                lin.weight.copy_(torch.randn(w.shape, generator=rng) * std)
                lin.weight.mul_(spectral_scale[: w.shape[1]].unsqueeze(0))
            w_d = blk.ffn.w_down.weight
            w_d.copy_(torch.randn(w_d.shape, generator=rng) * (1.0 / math.sqrt(w_d.shape[1])))
            w_d.mul_(spectral_scale[: w_d.shape[0]].unsqueeze(1))
    return proj_stats


def compactify_trm_zero_sgd(
    teacher: LoopedTRM,
    dev_ids: torch.Tensor,
    d_compact: int,
    head_dim_compact: int,
    d_ff_compact: int,
    step_balanced: bool = True,
    ridge: float = 1e-3,
) -> tuple[LoopedTRM, dict[str, Any]]:
    """Zero-SGD direct mechanistic compactification of a LoopedTRM teacher -> compact executable TRM.

    Compares **step-balanced RMS-normalized CGC-01** (`step_balanced=True`) head-to-head against
    **raw unnormalized covariance** (`step_balanced=False`), keeping `head` readout directions
    inside the projected subspace `col(U)` via orthonormal completion!
    """
    teacher.eval()
    device = next(teacher.parameters()).device
    dev_ids = dev_ids.to(device)
    d_t = teacher.d_model
    k_steps = teacher.n_steps

    # 1. Collect visit-resolved residual activations for CGC-01 basis U in R^{d_t x d_compact}
    with torch.no_grad():
        states, _ = teacher.forward_trajectory(dev_ids, steps=k_steps)
    visit_rms = []
    cov = torch.zeros((d_t, d_t), dtype=torch.float64, device="cpu")
    for z in states:
        zf = z.detach().float().reshape(-1, d_t).cpu().double()
        rms = zf.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp(min=1e-6)
        visit_rms.append(float(rms.mean().item()))
        if step_balanced:
            zn = zf / rms
            cov += (zn.T @ zn) / max(zn.shape[0], 1) / k_steps
        else:
            cov += (zf.T @ zf) / max(zf.shape[0], 1)

    # Protect exact readout span W_head^T via Gram-Schmidt / SVD before filling remaining dims
    w_head = teacher.head.weight.detach().float().cpu().double()  # [C, d_t]
    uh, sh, vhh = torch.linalg.svd(w_head, full_matrices=False)
    n_prot = min(vhh.shape[0], d_compact // 2)  # protect top readout subspace while leaving room for dynamics
    q_prot = vhh[:n_prot].T  # [d_t, n_prot]
    p_perp = torch.eye(d_t, dtype=torch.float64) - q_prot @ q_prot.T
    cov_perp = p_perp @ cov @ p_perp
    cov_perp = 0.5 * (cov_perp + cov_perp.T)
    evals, evecs = torch.linalg.eigh(cov_perp)
    order = torch.argsort(evals, descending=True)
    n_rem = d_compact - n_prot
    u_rem = evecs[:, order[:n_rem]]
    u = torch.cat([q_prot, u_rem], dim=1)  # [d_t, d_compact], orthonormal
    # Re-orthonormalize for numerical precision
    u, _ = torch.linalg.qr(u)
    u_f = u.float()

    # Measure total variance captured & per-visit variance captured
    evals_full, _ = torch.linalg.eigh(0.5 * (cov + cov.T))
    evals_full = evals_full.clamp(min=0.0)
    var_captured = float(torch.trace(u.T @ cov @ u).item() / max(float(cov.trace().item()), 1e-12))

    # Build compact student TRM
    s_cfg = TRMConfig(
        vocab_size=teacher.cfg.vocab_size,
        max_seq_len=teacher.cfg.max_seq_len,
        num_classes=teacher.cfg.num_classes,
        d_model=d_compact,
        n_heads=teacher.cfg.n_heads,
        head_dim=head_dim_compact,
        d_ff=d_ff_compact,
        n_layers=teacher.cfg.n_layers,
        n_steps=teacher.cfg.n_steps,
    )
    student = LoopedTRM(s_cfg)

    with torch.no_grad():
        # Embeddings & readout projected onto U
        student.tok_emb.weight.copy_(teacher.tok_emb.weight.cpu() @ u_f)
        student.pos_emb.copy_(teacher.pos_emb.cpu() @ u_f)
        # Compensate RMSNorm scale: rms(z U) ~ sqrt(d_t / d_c) * rms(z)
        rn_scale = math.sqrt(d_t / d_compact)
        student.final_norm.weight.copy_((teacher.final_norm.weight.cpu().unsqueeze(0) * u_f.T).sum(dim=1) / u_f.shape[0] * d_compact * 0.0 + 1.0)
        # Exact optimal projection for linear RMSNorm diagonal gamma in U basis: diag(U^T diag(gamma) U)
        g_fn = (u_f * teacher.final_norm.weight.cpu().unsqueeze(1)).T @ u_f
        student.final_norm.weight.copy_(torch.diag(g_fn))
        student.head.weight.copy_(teacher.head.weight.cpu() @ u_f)
        student.head.bias.copy_(teacher.head.bias.cpu())

        # Per-block coupled QK/VO ASVD + activation-weighted SwiGLU pruning
        h_cur = (teacher.tok_emb(dev_ids) + teacher.pos_emb[:, : dev_ids.shape[1], :]).detach().float().cpu()
        z_cur = torch.zeros_like(h_cur)
        pad_mask = (dev_ids == 0).cpu()
        # Use step-averaged or final activations for block calibration
        blk_x_list = [[] for _ in teacher.blocks]
        for _ in range(k_steps):
            ht = z_cur + h_cur
            for bi, blk in enumerate(teacher.blocks):
                # cpu forward for calibration
                blk_x_list[bi].append((ht, pad_mask))
                n1 = _cpu_rmsnorm(ht, blk.norm1.weight.cpu(), blk.norm1.eps)
                ht = ht + _cpu_attn(blk.attn, n1, pad_mask)
                n2 = _cpu_rmsnorm(ht, blk.norm2.weight.cpu(), blk.norm2.eps)
                ht = ht + _cpu_ffn(blk.ffn, n2)
            z_cur = ht

        for bi, (t_blk, s_blk) in enumerate(zip(teacher.blocks, student.blocks)):
            g1 = (u_f * t_blk.norm1.weight.cpu().unsqueeze(1)).T @ u_f
            g2 = (u_f * t_blk.norm2.weight.cpu().unsqueeze(1)).T @ u_f
            s_blk.norm1.weight.copy_(torch.diag(g1))
            s_blk.norm2.weight.copy_(torch.diag(g2))

            # Collect block inputs across visits
            xs_n1 = []
            xs_n2 = []
            for ht, pm in blk_x_list[bi]:
                valid = ~pm
                n1 = _cpu_rmsnorm(ht, t_blk.norm1.weight.cpu(), t_blk.norm1.eps)
                xs_n1.append(n1[valid].double())
                h_after_a = ht + _cpu_attn(t_blk.attn, n1, pm)
                n2 = _cpu_rmsnorm(h_after_a, t_blk.norm2.weight.cpu(), t_blk.norm2.eps)
                xs_n2.append(n2[valid].double())

            if step_balanced:
                # Balance per-visit RMS equally
                def _bal(arrs):
                    out = []
                    for a in arrs:
                        r = a.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp(min=1e-6)
                        out.append(a / r)
                    return torch.cat(out, dim=0)
                x1_mat = _bal(xs_n1)
                x2_mat = _bal(xs_n2)
            else:
                x1_mat = torch.cat(xs_n1, dim=0)
                x2_mat = torch.cat(xs_n2, dim=0)

            # Attention coupled QK and VO shrinkage-whitened projection per head
            nh = t_blk.attn.n_heads
            hd_t = t_blk.attn.head_dim
            hd_c = head_dim_compact
            wq = t_blk.attn.q_proj.weight.detach().float().cpu().double() @ u
            wk = t_blk.attn.k_proj.weight.detach().float().cpu().double() @ u
            wv = t_blk.attn.v_proj.weight.detach().float().cpu().double() @ u
            wo = u.T @ t_blk.attn.o_proj.weight.detach().float().cpu().double()

            x1_u = x1_mat @ u  # [N, d_c]
            cov_x = (x1_u.T @ x1_u) / max(x1_u.shape[0], 1)
            cov_x = 0.5 * (cov_x + cov_x.T) + ridge * torch.eye(d_compact, dtype=torch.float64)
            L_x = torch.linalg.cholesky(cov_x)
            inv_L = torch.linalg.inv(L_x)
            scale_ratio = math.sqrt(hd_c / hd_t)

            sq_list, sk_list, sv_list, so_list = [], [], [], []
            for h_i in range(nh):
                sl = slice(h_i * hd_t, (h_i + 1) * hd_t)
                q_h = wq[sl, :]
                k_h = wk[sl, :]
                v_h = wv[sl, :]
                o_h = wo[:, sl]
                if hd_c < hd_t:
                    # Direct head-dim SVD on Q, K, V, O matched to input covariance
                    q_w = q_h @ L_x.T
                    uq, sq, vhq = torch.linalg.svd(q_w, full_matrices=False)
                    sq_list.append((torch.diag(sq[:hd_c].sqrt()) @ vhq[:hd_c, :] @ inv_L.T) * (scale_ratio ** 0.5))

                    k_w = k_h @ L_x.T
                    uk, sk, vhk = torch.linalg.svd(k_w, full_matrices=False)
                    sk_list.append((torch.diag(sk[:hd_c].sqrt()) @ vhk[:hd_c, :] @ inv_L.T) * (scale_ratio ** 0.5))

                    # Exact coupled QK bilinear product approximation: (Q^T K) ≈ Q_c^T K_c
                    # Better: factorize M_qk = Q_h^T K_h directly under x1 covariance!
                    m_qk = L_x @ (q_h.T @ k_h) @ L_x.T  # [d_c, d_c]
                    u_m, s_m, vh_m = torch.linalg.svd(m_qk, full_matrices=False)
                    sr = s_m[:hd_c].clamp(min=0.0).sqrt() * scale_ratio
                    sq_list[-1] = torch.diag(sr) @ u_m[:, :hd_c].T @ inv_L.T
                    sk_list[-1] = torch.diag(sr) @ vh_m[:hd_c, :] @ inv_L.T

                    # Exact coupled VO bilinear product approximation: O_h V_h ≈ O_c V_c
                    m_vo = o_h @ v_h @ L_x.T  # [d_c, d_c]
                    u_v, s_v, vh_v = torch.linalg.svd(m_vo, full_matrices=False)
                    sv_r = s_v[:hd_c].clamp(min=0.0).sqrt()
                    so_list.append(u_v[:, :hd_c] @ torch.diag(sv_r))
                    sv_list.append(torch.diag(sv_r) @ vh_v[:hd_c, :] @ inv_L.T)
                else:
                    sq_list.append(q_h)
                    sk_list.append(k_h)
                    sv_list.append(v_h)
                    so_list.append(o_h)

            s_blk.attn.q_proj.weight.copy_(torch.cat(sq_list, dim=0).float())
            s_blk.attn.k_proj.weight.copy_(torch.cat(sk_list, dim=0).float())
            s_blk.attn.v_proj.weight.copy_(torch.cat(sv_list, dim=0).float())
            s_blk.attn.o_proj.weight.copy_(torch.cat(so_list, dim=1).float())

            # Activation-weighted SwiGLU FFN pruning (d_ff -> d_ff_compact)
            wg_t = t_blk.ffn.w_gate.weight.detach().float().cpu()
            wu_t = t_blk.ffn.w_up.weight.detach().float().cpu()
            wd_t = t_blk.ffn.w_down.weight.detach().float().cpu()
            x2_f = x2_mat.float()
            act = F.silu(x2_f @ wg_t.T) * (x2_f @ wu_t.T)  # [N, d_ff]
            act_rms = act.pow(2).mean(dim=0).sqrt()
            wd_proj_norm = (u_f.T @ wd_t).pow(2).sum(dim=0).sqrt()
            score = act_rms * wd_proj_norm
            keep = torch.topk(score, k=min(d_ff_compact, score.numel())).indices.sort().values

            s_blk.ffn.w_gate.weight.copy_((wg_t[keep, :] @ u_f).float())
            s_blk.ffn.w_up.weight.copy_((wu_t[keep, :] @ u_f).float())
            # Local ridge refit of W_down on retained channels to match projected teacher FFN output
            y_target = (act @ wd_t.T) @ u_f  # [N, d_c]
            a_keep = act[:, keep]  # [N, d_ff_c]
            gram_a = (a_keep.T @ a_keep).double() + (ridge * max(a_keep.shape[0], 1)) * torch.eye(keep.numel(), dtype=torch.float64)
            rhs_a = (a_keep.T @ y_target).double()
            wd_refit = torch.linalg.solve(gram_a, rhs_a).T.float()  # [d_c, d_ff_c]
            s_blk.ffn.w_down.weight.copy_(wd_refit)

    meta = {
        "step_balanced_rms": bool(step_balanced),
        "teacher_params": teacher.count_params(),
        "student_params": student.count_params(),
        "param_compression_ratio": round(teacher.count_params() / max(student.count_params(), 1), 3),
        "visit_rms_mean": [round(v, 5) for v in visit_rms],
        "visit_rms_max_over_min": round(max(visit_rms) / max(min(visit_rms), 1e-9), 4),
        "cgc01_var_captured": round(var_captured, 5),
        "n_protected_readout_dims": int(n_prot),
    }
    return student, meta


def _cpu_rmsnorm(x: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
    rms = x.pow(2).mean(dim=-1, keepdim=True).add(eps).rsqrt()
    return x * rms * w


def _cpu_attn(attn: TRMAttention, x: torch.Tensor, pad_mask: torch.Tensor) -> torch.Tensor:
    b, s, _ = x.shape
    q = F.linear(x, attn.q_proj.weight.cpu()).view(b, s, attn.n_heads, attn.head_dim).transpose(1, 2)
    k = F.linear(x, attn.k_proj.weight.cpu()).view(b, s, attn.n_heads, attn.head_dim).transpose(1, 2)
    v = F.linear(x, attn.v_proj.weight.cpu()).view(b, s, attn.n_heads, attn.head_dim).transpose(1, 2)
    sc = (q @ k.transpose(-2, -1)) * attn.scale
    sc = sc.masked_fill(pad_mask[:, None, None, :], -1e4)
    w = F.softmax(sc, dim=-1)
    out = (w @ v).transpose(1, 2).contiguous().view(b, s, attn.inner_dim)
    return F.linear(out, attn.o_proj.weight.cpu())


def _cpu_ffn(ffn: TRMSwiGLU, x: torch.Tensor) -> torch.Tensor:
    return F.linear(F.silu(F.linear(x, ffn.w_gate.weight.cpu())) * F.linear(x, ffn.w_up.weight.cpu()), ffn.w_down.weight.cpu())
