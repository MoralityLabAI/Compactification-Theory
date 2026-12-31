"""STAGECRAFT-NNT-02 shared-block models: symmetric stabilization, layered/torus comm, cell-role & top-row readout.

Key upgrades over NNT-01:
  1. Symmetric `residual_scale` (default 1/sqrt(2)) and deep supervision (`sup_ticks`) available identically
     across ALL arms (serial_trm, nnt_disconnected, nnt_lowrank).
  2. Supports BOTH 2D torus (`grid_mode="torus"`) and Hamdi & Sasano (2612.nnt)-inspired directed layered grid
     (`grid_mode="layered"` — upward inter-row feed + lateral intra-row neighbor exchange via learned low-rank maps).
  3. Three readout modes (`readout_mode`):
       - "mean":     symmetric mean across all C cells (NNT-01 baseline).
       - "top_row":  mean over the top row of cells (2612.nnt style).
       - "cell_role": learned asymmetric per-cell mixing weights + role projections (breaks cell symmetry!).
  4. Unified attention backend supporting both graph `edge_type` bias (Stagecraft) and relative-position bias (algo tasks).
  5. Accurate `compute_cost_ledger` naming (`persistent_state_mib` + `dtype_bytes`).
"""
from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F


def build_grid_adjacency(rows: int, cols: int, grid_mode: str) -> list[list[int]]:
    """Return adjacency list `adj[dst]` = list of source cells feeding `dst`."""
    adj: list[list[int]] = []
    for r in range(rows):
        for c in range(cols):
            nbs: set[int] = set()
            if grid_mode == "torus":
                nbs.add(((r - 1) % rows) * cols + c)
                nbs.add(((r + 1) % rows) * cols + c)
                nbs.add(r * cols + ((c - 1) % cols))
                nbs.add(r * cols + ((c + 1) % cols))
            elif grid_mode == "layered":
                # Feed from row below (all cols in row r-1? Keep sparse local + wrap col to stay low-bandwidth)
                if r > 0:
                    nbs.add((r - 1) * cols + c)
                    nbs.add((r - 1) * cols + ((c - 1) % cols))
                    nbs.add((r - 1) * cols + ((c + 1) % cols))
                # Lateral neighbors within the same layer (ring)
                if cols > 1:
                    nbs.add(r * cols + ((c - 1) % cols))
                    nbs.add(r * cols + ((c + 1) % cols))
                # Top-to-bottom feedback loop only on lowest row for recurrent multi-tick depth
                if r == 0 and rows > 1:
                    nbs.add((rows - 1) * cols + c)
            else:
                raise ValueError(f"Unknown grid_mode: {grid_mode!r}")
            nbs.discard(r * cols + c)
            adj.append(sorted(nbs))
    return adj


class RelationalSelfAttention(nn.Module):
    def __init__(self, d_model: int, n_heads: int, num_bias_types: int) -> None:
        super().__init__()
        assert d_model % n_heads == 0
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.out = nn.Linear(d_model, d_model, bias=False)
        self.edge_bias = nn.Embedding(num_bias_types, n_heads)

    def forward(self, x: torch.Tensor, bias_type: torch.Tensor, valid_mask: torch.Tensor) -> torch.Tensor:
        n_b, seq_l, d = x.shape
        qkv = self.qkv(x).view(n_b, seq_l, 3, self.n_heads, self.d_head).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.d_head)
        scores = scores + self.edge_bias(bias_type).permute(0, 3, 1, 2)
        scores = scores.masked_fill((~valid_mask)[:, None, None, :], -1e9)
        attn = F.softmax(scores, dim=-1)
        out = torch.matmul(attn, v).transpose(1, 2).contiguous().view(n_b, seq_l, d)
        return self.out(out)


class SharedTransformerBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, num_bias_types: int, ff_mult: int = 4, residual_scale: float = 0.7071) -> None:
        super().__init__()
        self.residual_scale = float(residual_scale)
        self.ln1 = nn.LayerNorm(d_model)
        self.attn = RelationalSelfAttention(d_model, n_heads, num_bias_types)
        self.ln2 = nn.LayerNorm(d_model)
        self.ff1 = nn.Linear(d_model, ff_mult * d_model, bias=False)
        self.ff2 = nn.Linear(ff_mult * d_model, d_model, bias=False)

    def forward(self, z: torch.Tensor, bias_type: torch.Tensor, valid_mask: torch.Tensor) -> torch.Tensor:
        z = z + self.residual_scale * self.attn(self.ln1(z), bias_type, valid_mask)
        z = z + self.residual_scale * self.ff2(F.gelu(self.ff1(self.ln2(z))))
        return z


class GridComm(nn.Module):
    """Low-rank (r>0), full-rank dense (r=-1), or disconnected (r=0) inter-cell communication."""

    def __init__(self, rows: int, cols: int, d_model: int, comm_rank: int, grid_mode: str = "layered") -> None:
        super().__init__()
        self.rows = rows
        self.cols = cols
        self.n_cells = rows * cols
        self.d_model = d_model
        self.comm_rank = comm_rank
        self.grid_mode = grid_mode
        self.adj = build_grid_adjacency(rows, cols, grid_mode)
        mask = torch.zeros(self.n_cells, self.n_cells, dtype=torch.float32)
        for dst, nbs in enumerate(self.adj):
            for src in nbs:
                mask[dst, src] = 1.0
        self.register_buffer("adj_mask", mask)
        self.avg_degree = float(sum(len(nbs) for nbs in self.adj) / max(1, self.n_cells))

        self.v_down: nn.Linear | None = None
        self.u_up: nn.Linear | None = None
        self.dense_proj: nn.Linear | None = None
        if comm_rank > 0:
            self.v_down = nn.Linear(d_model, comm_rank, bias=False)
            self.u_up = nn.Linear(comm_rank, d_model, bias=False)
            self.edge_logits = nn.Parameter(torch.zeros(self.n_cells, self.n_cells))
            self.gate = nn.Parameter(torch.full((self.n_cells, 1, 1), 0.35))
            self.ln_comm = nn.LayerNorm(d_model)
        elif comm_rank < 0:
            self.dense_proj = nn.Linear(d_model, d_model, bias=False)
            self.edge_logits = nn.Parameter(torch.zeros(self.n_cells, self.n_cells))
            self.gate = nn.Parameter(torch.full((self.n_cells, 1, 1), 0.35))
            self.ln_comm = nn.LayerNorm(d_model)

    def forward(self, z_cells: torch.Tensor) -> torch.Tensor:
        if self.comm_rank == 0 or self.n_cells == 1:
            return z_cells
        raw_w = self.edge_logits.masked_fill(self.adj_mask <= 0.0, -1e9)
        w_mix = F.softmax(raw_w, dim=-1)
        if self.comm_rank > 0 and self.v_down is not None and self.u_up is not None:
            low = self.v_down(z_cells)
            mixed_low = torch.einsum("ij,bjlr->bilr", w_mix, low)
            msg = self.u_up(mixed_low)
        elif self.dense_proj is not None:
            proj = self.dense_proj(z_cells)
            msg = torch.einsum("ij,bjld->bild", w_mix, proj)
        else:
            return z_cells
        return self.ln_comm(z_cells + torch.tanh(self.gate)[None, :, :, :] * msg)


class CellReadoutMixer(nn.Module):
    """Breaks symmetry across cells via mean, top_row (2612.nnt), or learned cell_role readout."""

    def __init__(self, rows: int, cols: int, d_model: int, readout_mode: str) -> None:
        super().__init__()
        self.rows = rows
        self.cols = cols
        self.n_cells = rows * cols
        self.readout_mode = readout_mode
        self.norm = nn.LayerNorm(d_model)
        if readout_mode == "cell_role":
            # Asymmetric per-cell role scale & bias + learned softmax gate per hidden dim over cells!
            self.cell_logits = nn.Parameter(torch.linspace(-0.5, 0.5, self.n_cells).unsqueeze(-1).expand(self.n_cells, d_model).clone())
            self.role_proj = nn.Linear(d_model, d_model, bias=False)
            self.role_norm = nn.LayerNorm(d_model)
        elif readout_mode not in ("mean", "top_row"):
            raise ValueError(f"Unknown readout_mode: {readout_mode!r}")

    def forward(self, z_cells: torch.Tensor) -> torch.Tensor:
        # z_cells: [B, C, L, D] -> [B, L, D]
        if self.readout_mode == "mean" or self.n_cells == 1:
            return self.norm(z_cells.mean(dim=1))
        if self.readout_mode == "top_row":
            top = z_cells[:, -self.cols :, :, :]
            return self.norm(top.mean(dim=1))
        # cell_role: learned per-cell, per-feature routing weights break symmetric ensemble collapse
        w = F.softmax(self.cell_logits, dim=0)  # [C, D]
        mixed = torch.einsum("bcld,cd->bld", z_cells, w)
        return self.role_norm(mixed + 0.5 * self.role_proj(self.norm(mixed)))


class NNT02Model(nn.Module):
    """Unified shared-block model for Stagecraft graphs and algorithmic length-generalization tasks."""

    def __init__(
        self,
        *,
        in_dim: int,
        num_bias_types: int,
        out_classes: int,
        arch: str,  # "serial_trm" | "nnt_disconnected" | "nnt_lowrank" | "nnt_dense"
        d_model: int = 96,
        n_heads: int = 4,
        ff_mult: int = 4,
        rows: int = 2,
        cols: int = 4,
        ticks: int = 4,
        comm_rank: int = 16,
        grid_mode: str = "layered",
        readout_mode: str = "cell_role",
        residual_scale: float = 0.7071,
        has_global_head: bool = False,
        global_classes: int = 2,
    ) -> None:
        super().__init__()
        self.arch = arch
        self.d_model = d_model
        self.n_heads = n_heads
        self.ff_mult = ff_mult
        self.grid_mode = grid_mode
        self.readout_mode = readout_mode
        self.residual_scale = residual_scale
        self.has_global_head = has_global_head

        if arch == "serial_trm":
            self.rows, self.cols = 1, 1
            self.n_cells = 1
            self.ticks = rows * cols * ticks
            eff_rank = 0
            eff_readout = "mean"
        elif arch == "nnt_disconnected":
            self.rows, self.cols = rows, cols
            self.n_cells = rows * cols
            self.ticks = ticks
            eff_rank = 0
            eff_readout = readout_mode
        elif arch in ("nnt_lowrank", "nnt_dense"):
            self.rows, self.cols = rows, cols
            self.n_cells = rows * cols
            self.ticks = ticks
            eff_rank = -1 if arch == "nnt_dense" else comm_rank
            eff_readout = readout_mode
        else:
            raise ValueError(f"Unknown arch: {arch!r}")

        self.in_proj = nn.Linear(in_dim, d_model)
        self.cell_emb = nn.Parameter(torch.randn(1, self.n_cells, 1, d_model) * 0.02)
        self.shared_block = SharedTransformerBlock(d_model, n_heads, num_bias_types, ff_mult=ff_mult, residual_scale=residual_scale)
        self.comm = GridComm(self.rows, self.cols, d_model, eff_rank, grid_mode=grid_mode)
        self.readout = CellReadoutMixer(self.rows, self.cols, d_model, eff_readout)
        self.tok_head = nn.Linear(d_model, out_classes)
        self.global_head = nn.Linear(d_model, global_classes) if has_global_head else None

    def _head(self, z_cells: torch.Tensor, valid_mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor | None]:
        pooled = self.readout(z_cells)
        tok_logits = self.tok_head(pooled)
        if self.global_head is None:
            return tok_logits, None
        mf = valid_mask.float().unsqueeze(-1)
        g_vec = (pooled * mf).sum(dim=1) / mf.sum(dim=1).clamp_min(1.0)
        return tok_logits, self.global_head(g_vec)

    def forward(
        self,
        x: torch.Tensor,
        bias_type: torch.Tensor,
        valid_mask: torch.Tensor,
        *,
        sup_ticks: tuple[int, ...] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None] | list[tuple[torch.Tensor, torch.Tensor | None]]:
        b, seq_l, _ = x.shape
        x_emb = self.in_proj(x)
        # In layered mode, row 0 gets full input injection while higher rows start from cell_emb + scaled input
        z_cells = x_emb.unsqueeze(1).expand(b, self.n_cells, seq_l, self.d_model) + self.cell_emb
        if self.grid_mode == "layered" and self.n_cells > 1 and self.rows > 1:
            row_mask = torch.zeros(self.n_cells, device=x.device, dtype=x.dtype)
            row_mask[: self.cols] = 1.0  # Direct sensory input at bottom layer (row 0)
            x_inj = x_emb.unsqueeze(1) * row_mask[None, :, None, None]
        else:
            x_inj = x_emb.unsqueeze(1)

        bias_rep = bias_type.unsqueeze(1).expand(b, self.n_cells, seq_l, seq_l).reshape(b * self.n_cells, seq_l, seq_l)
        mask_rep = valid_mask.unsqueeze(1).expand(b, self.n_cells, seq_l).reshape(b * self.n_cells, seq_l)
        outs: list[tuple[torch.Tensor, torch.Tensor | None]] = []

        for t_idx in range(1, self.ticks + 1):
            z_in = (z_cells + x_inj).reshape(b * self.n_cells, seq_l, self.d_model)
            z_out = self.shared_block(z_in, bias_rep, mask_rep).view(b, self.n_cells, seq_l, self.d_model)
            z_cells = self.comm(z_out)
            if sup_ticks is not None and t_idx in sup_ticks:
                outs.append(self._head(z_cells, valid_mask))

        if sup_ticks is not None:
            if not outs or self.ticks not in sup_ticks:
                outs.append(self._head(z_cells, valid_mask))
            return outs
        return self._head(z_cells, valid_mask)


def default_sup_ticks(ticks: int, n_sup: int = 4) -> tuple[int, ...]:
    """Return evenly spaced supervision ticks ending at `ticks` for fair symmetric deep supervision."""
    if ticks <= n_sup:
        return tuple(range(1, ticks + 1))
    pts = sorted({max(1, round(ticks * (i + 1) / n_sup)) for i in range(n_sup)})
    if pts[-1] != ticks:
        pts[-1] = ticks
    return tuple(pts)


def compute_cost_ledger(
    model: NNT02Model,
    *,
    seq_len: int = 16,
    batch_size: int = 32,
    dtype_bytes: int = 4,
) -> dict[str, Any]:
    d = model.d_model
    ff = model.ff_mult * d
    total_block_calls = model.n_cells * model.ticks
    block_flops_per_call = 2 * seq_len * (4 * d * d + 2 * d * ff + 2 * seq_len * d)
    block_flops = total_block_calls * block_flops_per_call

    r = model.comm.comm_rank
    deg = model.comm.avg_degree
    if r > 0 and model.n_cells > 1:
        comm_flops = model.ticks * int(round(2 * model.n_cells * seq_len * (2 * d * r + deg * r)))
    elif r < 0 and model.n_cells > 1:
        comm_flops = model.ticks * int(round(2 * model.n_cells * seq_len * (d * d + deg * d)))
    else:
        comm_flops = 0

    shared_params = sum(p.numel() for p in model.shared_block.parameters())
    comm_params = sum(p.numel() for p in model.comm.parameters())
    readout_params = sum(p.numel() for p in model.readout.parameters())
    total_params = sum(p.numel() for p in model.parameters())
    state_bytes = batch_size * model.n_cells * seq_len * d * dtype_bytes

    return {
        "arch": model.arch,
        "grid": f"{model.rows}x{model.cols}",
        "grid_mode": model.grid_mode,
        "readout_mode": model.readout_mode,
        "n_cells": model.n_cells,
        "ticks": model.ticks,
        "total_block_calls": total_block_calls,
        "comm_rank": r,
        "shared_block_params": shared_params,
        "comm_params": comm_params,
        "readout_params": readout_params,
        "total_params": total_params,
        "block_flops_per_sample": block_flops,
        "comm_flops_per_sample": comm_flops,
        "total_flops_per_sample": block_flops + comm_flops,
        "comm_flop_overhead_pct": round(100.0 * comm_flops / max(1, block_flops), 3),
        "dtype_bytes": dtype_bytes,
        "persistent_state_mib": round(state_bytes / (1024**2), 4),
    }
