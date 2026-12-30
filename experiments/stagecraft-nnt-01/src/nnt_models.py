"""Shared-block NNT vs Serial TRM vs Disconnected-Cell models with exact FLOP/memory accounting.

Directly adapts Hamdi & Sasano (Dec 2026), "Neural Network of Transformers" (2612.nnt):
  - All three arms share ONE Pre-LN relational Transformer block B_theta (exact parameter compaction!)
    operating over the exact same graph sequence length L:
      1. serial_trm:       1 persistent state z traversing C * T sequential visits of B_theta.
      2. nnt_disconnected: C persistent cells (2x4=8 or 4x4=16) traversing T ticks of B_theta
                           with ZERO inter-cell communication (pure recurrence/ensemble control!).
      3. nnt_lowrank:      C persistent cells arranged in a 2D torus grid (rows x cols) traversing
                           T ticks of B_theta, exchanging messages across grid neighbors via
                           factored low-rank linear maps m_i = sum_{j in N(i)} w_ij * U_r(V_r(z_j))
                           with gated residual injection z_i <- LN(z_i + tanh(alpha) * m_i).

Exact FLOPs, parameter counts, and projected 5 GB VRAM activation budgets for 2x4, 4x4, and 8x8 grids
are computed directly by `compute_cost_ledger()`.
"""
from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from .stagecraft_nnt_data import K_FIXED, NODE_FEAT_DIM, NUM_EDGE_TYPES


def build_2d_torus_neighbors(rows: int, cols: int) -> list[list[int]]:
    """Return 4-neighbor (up/down/left/right) torus adjacency list for a rows x cols NNT grid."""
    adj: list[list[int]] = []
    for r in range(rows):
        for c in range(cols):
            nbs = {
                ((r - 1) % rows) * cols + c,
                ((r + 1) % rows) * cols + c,
                r * cols + ((c - 1) % cols),
                r * cols + ((c + 1) % cols),
            }
            nbs.discard(r * cols + c)
            adj.append(sorted(nbs))
    return adj


class RelationalSelfAttention(nn.Module):
    def __init__(self, d_model: int, n_heads: int, num_edge_types: int = NUM_EDGE_TYPES) -> None:
        super().__init__()
        assert d_model % n_heads == 0
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.out = nn.Linear(d_model, d_model, bias=False)
        self.edge_bias = nn.Embedding(num_edge_types, n_heads)

    def forward(self, x: torch.Tensor, edge_type: torch.Tensor, valid_mask: torch.Tensor) -> torch.Tensor:
        # x: [N, L, D], edge_type: [N, L, L], valid_mask: [N, L]
        n_b, seq_l, d = x.shape
        qkv = self.qkv(x).view(n_b, seq_l, 3, self.n_heads, self.d_head).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.d_head)
        bias = self.edge_bias(edge_type).permute(0, 3, 1, 2)  # [N, H, L, L]
        scores = scores + bias
        key_pad = (~valid_mask)[:, None, None, :]
        scores = scores.masked_fill(key_pad, -1e9)
        attn = F.softmax(scores, dim=-1)
        out = torch.matmul(attn, v).transpose(1, 2).contiguous().view(n_b, seq_l, d)
        return self.out(out)


class SharedTransformerBlock(nn.Module):
    """Single shared Transformer block reused across every cell and every tick."""

    def __init__(self, d_model: int, n_heads: int, ff_mult: int = 4, residual_scale: float = 1.0) -> None:
        super().__init__()
        self.residual_scale = float(residual_scale)
        self.ln1 = nn.LayerNorm(d_model)
        self.attn = RelationalSelfAttention(d_model, n_heads)
        self.ln2 = nn.LayerNorm(d_model)
        self.ff1 = nn.Linear(d_model, ff_mult * d_model, bias=False)
        self.ff2 = nn.Linear(ff_mult * d_model, d_model, bias=False)

    def forward(self, z: torch.Tensor, edge_type: torch.Tensor, valid_mask: torch.Tensor) -> torch.Tensor:
        z = z + self.residual_scale * self.attn(self.ln1(z), edge_type, valid_mask)
        z = z + self.residual_scale * self.ff2(F.gelu(self.ff1(self.ln2(z))))
        return z


class LowRankGridComm(nn.Module):
    """Factored low-rank (or full-rank dense) inter-cell linear communication over a 2D torus/grid of C cells.

    Setting ``comm_rank = 0`` disables communication completely (disconnected ablation!).
    Setting ``comm_rank = -1`` uses full-rank dense ``d_model -> d_model`` message projection.
    """

    def __init__(self, rows: int, cols: int, d_model: int, comm_rank: int) -> None:
        super().__init__()
        self.rows = rows
        self.cols = cols
        self.n_cells = rows * cols
        self.d_model = d_model
        self.comm_rank = comm_rank
        self.adj = build_2d_torus_neighbors(rows, cols)
        mask = torch.zeros(self.n_cells, self.n_cells, dtype=torch.float32)
        for i, nbs in enumerate(self.adj):
            if nbs:
                for j in nbs:
                    mask[i, j] = 1.0 / len(nbs)
        self.register_buffer("adj_mask", mask)

        self.v_down: nn.Linear | None = None
        self.u_up: nn.Linear | None = None
        self.dense_proj: nn.Linear | None = None
        if comm_rank > 0:
            self.v_down = nn.Linear(d_model, comm_rank, bias=False)
            self.u_up = nn.Linear(comm_rank, d_model, bias=False)
            self.edge_logits = nn.Parameter(torch.zeros(self.n_cells, self.n_cells))
            self.gate = nn.Parameter(torch.full((self.n_cells, 1, 1), 0.25))
            self.ln_comm = nn.LayerNorm(d_model)
        elif comm_rank < 0:
            self.dense_proj = nn.Linear(d_model, d_model, bias=False)
            self.edge_logits = nn.Parameter(torch.zeros(self.n_cells, self.n_cells))
            self.gate = nn.Parameter(torch.full((self.n_cells, 1, 1), 0.25))
            self.ln_comm = nn.LayerNorm(d_model)

    def forward(self, z_cells: torch.Tensor) -> torch.Tensor:
        if self.comm_rank == 0:
            return z_cells
        raw_w = self.edge_logits.masked_fill(self.adj_mask <= 0.0, -1e9)
        w_mix = F.softmax(raw_w, dim=-1)  # [C, C]
        if self.comm_rank > 0 and self.v_down is not None and self.u_up is not None:
            low = self.v_down(z_cells)  # [B, C, L, r]
            mixed_low = torch.einsum("ij,bjlr->bilr", w_mix, low)
            msg = self.u_up(mixed_low)
        elif self.dense_proj is not None:
            proj = self.dense_proj(z_cells)  # [B, C, L, D]
            msg = torch.einsum("ij,bjld->bild", w_mix, proj)
        else:
            return z_cells
        return self.ln_comm(z_cells + torch.tanh(self.gate)[None, :, :, :] * msg)


class StagecraftTopologyModel(nn.Module):
    """Unified wrapper supporting serial_trm, nnt_disconnected, and nnt_lowrank at matched FLOPs."""

    def __init__(
        self,
        *,
        arch: str,  # "serial_trm" | "nnt_disconnected" | "nnt_lowrank"
        d_model: int = 64,
        n_heads: int = 4,
        ff_mult: int = 4,
        rows: int = 2,
        cols: int = 4,
        ticks: int = 2,
        comm_rank: int = 8,
        residual_scale: float = 1.0,
        k_classes: int = K_FIXED,
    ) -> None:
        super().__init__()
        self.arch = arch
        self.d_model = d_model
        self.n_heads = n_heads
        self.ff_mult = ff_mult
        self.k_classes = k_classes
        self.residual_scale = residual_scale
        if arch == "serial_trm":
            self.rows, self.cols = 1, 1
            self.n_cells = 1
            self.ticks = rows * cols * ticks  # Exact matched C * T calls to B_theta!
            eff_rank = 0
        elif arch == "nnt_disconnected":
            self.rows, self.cols = rows, cols
            self.n_cells = rows * cols
            self.ticks = ticks
            eff_rank = 0
        elif arch in ("nnt_lowrank", "nnt_dense"):
            self.rows, self.cols = rows, cols
            self.n_cells = rows * cols
            self.ticks = ticks
            eff_rank = -1 if arch == "nnt_dense" else comm_rank
        else:
            raise ValueError(f"Unknown arch: {arch!r}")

        self.in_proj = nn.Linear(NODE_FEAT_DIM, d_model)
        self.cell_emb = nn.Parameter(torch.randn(1, self.n_cells, 1, d_model) * 0.02)
        self.shared_block = SharedTransformerBlock(d_model, n_heads, ff_mult=ff_mult, residual_scale=residual_scale)
        self.comm = LowRankGridComm(self.rows, self.cols, d_model, eff_rank)
        self.readout_norm = nn.LayerNorm(d_model)
        self.gate_head = nn.Linear(d_model, k_classes)
        self.unsat_head = nn.Linear(d_model, 2)

    def _readout(self, z_cells: torch.Tensor, valid_mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        pooled_cells = self.readout_norm(z_cells.mean(dim=1))
        gate_logits = self.gate_head(pooled_cells)
        mf = valid_mask.float().unsqueeze(-1)
        g_vec = (pooled_cells * mf).sum(dim=1) / mf.sum(dim=1).clamp_min(1.0)
        unsat_logits = self.unsat_head(g_vec)
        return gate_logits, unsat_logits

    def forward(
        self,
        x: torch.Tensor,
        edge_type: torch.Tensor,
        valid_mask: torch.Tensor,
        *,
        sup_ticks: tuple[int, ...] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor] | list[tuple[torch.Tensor, torch.Tensor]]:
        b, seq_l, _ = x.shape
        x_emb = self.in_proj(x)
        z_cells = x_emb.unsqueeze(1).expand(b, self.n_cells, seq_l, self.d_model) + self.cell_emb
        edge_rep = edge_type.unsqueeze(1).expand(b, self.n_cells, seq_l, seq_l).reshape(b * self.n_cells, seq_l, seq_l)
        mask_rep = valid_mask.unsqueeze(1).expand(b, self.n_cells, seq_l).reshape(b * self.n_cells, seq_l)
        x_inj = x_emb.unsqueeze(1)
        outs: list[tuple[torch.Tensor, torch.Tensor]] = []

        for t_idx in range(1, self.ticks + 1):
            z_in = (z_cells + x_inj).reshape(b * self.n_cells, seq_l, self.d_model)
            z_out = self.shared_block(z_in, edge_rep, mask_rep).view(b, self.n_cells, seq_l, self.d_model)
            z_cells = self.comm(z_out)
            if sup_ticks is not None and t_idx in sup_ticks:
                outs.append(self._readout(z_cells, valid_mask))

        if sup_ticks is not None:
            if not outs or self.ticks not in sup_ticks:
                outs.append(self._readout(z_cells, valid_mask))
            return outs
        return self._readout(z_cells, valid_mask)


def compute_cost_ledger(
    model: StagecraftTopologyModel,
    *,
    seq_len: int = 24,
    batch_size: int = 16,
    dtype_bytes: int = 2,
) -> dict[str, Any]:
    """Exact theoretical FLOPs, parameter counts, and persistent cell-state memory."""
    d = model.d_model
    ff = model.ff_mult * d
    total_block_calls = model.n_cells * model.ticks

    # One SharedTransformerBlock call FLOPs (2 * MACs) for length L:
    # qkv(3d^2) + out(d^2) + ff1(d*ff) + ff2(ff*d) + attention QK^T/AV (2*L*d)
    block_flops_per_call = 2 * seq_len * (4 * d * d + 2 * d * ff + 2 * seq_len * d)
    block_flops = total_block_calls * block_flops_per_call

    r = model.comm.comm_rank
    if r > 0:
        comm_flops_per_tick = 2 * model.n_cells * seq_len * (2 * d * r + 4 * r)
        comm_flops = model.ticks * comm_flops_per_tick
    elif r < 0:
        comm_flops_per_tick = 2 * model.n_cells * seq_len * (d * d + 4 * d)
        comm_flops = model.ticks * comm_flops_per_tick
    else:
        comm_flops = 0

    shared_params = sum(p.numel() for p in model.shared_block.parameters())
    comm_params = sum(p.numel() for p in model.comm.parameters())
    total_params = sum(p.numel() for p in model.parameters())
    state_act_bytes = batch_size * model.n_cells * seq_len * d * dtype_bytes

    return {
        "arch": model.arch,
        "grid": f"{model.rows}x{model.cols}",
        "n_cells": model.n_cells,
        "ticks": model.ticks,
        "total_block_calls": total_block_calls,
        "comm_rank": r,
        "shared_block_params": shared_params,
        "comm_params": comm_params,
        "total_params": total_params,
        "block_flops_per_sample": block_flops,
        "comm_flops_per_sample": comm_flops,
        "total_flops_per_sample": block_flops + comm_flops,
        "comm_flop_overhead_pct": round(100.0 * comm_flops / max(1, block_flops), 3),
        "persistent_state_mib_bf16": round(state_act_bytes / (1024**2), 4),
    }


def project_5gb_vram_table(*, d_model: int = 512, seq_len: int = 256, batch_size: int = 4, comm_rank: int = 16) -> list[dict[str, Any]]:
    """Compare activation memory scaling for 1x1 serial, 2x4 (8), 4x4 (16), and 8x8 (64) grids."""
    rows = []
    for name, r_g, c_g, t in (("serial_1x1", 1, 1, 64), ("nnt_2x4", 2, 4, 8), ("nnt_4x4", 4, 4, 4), ("nnt_8x8", 8, 8, 1)):
        c = r_g * c_g
        # BF16 persistent cell states + approx block checkpointed activations per tick
        state_mib = batch_size * c * seq_len * d_model * 2 / (1024**2)
        # During synchronous forward (all C cells processed in parallel batch B*C, 12*d FFN/attn acts if uncheckpointed):
        tick_act_mib = batch_size * c * seq_len * (16 * d_model) * 2 / (1024**2)
        comm_params = (2 * d_model * comm_rank + c * c) if c > 1 else 0
        rows.append({
            "config": name,
            "cells": c,
            "ticks": t,
            "block_calls": c * t,
            "persistent_state_mib_bf16": round(state_mib, 2),
            "sync_tick_act_mib_bf16": round(tick_act_mib, 2),
            "lowrank_comm_params": comm_params,
            "fits_5gb_with_overhead": (state_mib + tick_act_mib) < 3500.0,
        })
    return rows
