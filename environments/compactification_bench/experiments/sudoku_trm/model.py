"""Large and Structurally-Compacted Looped Sudoku TRM Architectures + Exact MDL Ledger.

Architecture mirrors modern recursive Transformer-TRMs (RMSNorm + Multi-Head Self-Attention
with learned per-head 81x81 spatial bias + SwiGLU FFN, shared across K recurrent passes with
input injection z^{(k)} = Cell(z^{(k-1)} + x_emb)).

Supports every direct mechanistic compactification operator natively in executable PyTorch:
- Reduced residual width d_model (via CGC-01 protected subspace projection U)
- Coupled per-head Q-K and V-O rank reduction (head_dim_qk, head_dim_vo from ASVD/SVD-LLM)
- Pruned attention heads and pruned SwiGLU FFN width d_ff
- Degree-4 even Chebyshev polynomial SiLU folding (DoubleAI Step 2)
- 0-1 MILP FFN unit simplification (DoubleAI Step 10: splitting full SwiGLU vs single-input
  linear/SiLU units + folded bias with true parameter & FLOP savings)
- Exact Z^16 spherical lattice coding (||z||_2^2 <= 280, 1-stage 4 b/w & 2-stage 8 b/w residual,
  DoubleAI Steps 9 & 11) and uniform INT4 per-group PTQ
- Optional Track B Visit-Compiled Cyborg symbolic naked-single / peer-exclusion refinement
  billed strictly via canonical zstd -19 byte length.
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass, field

import torch
import torch.nn as nn
import torch.nn.functional as F

from .data import PEERS


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        inv_rms = torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return x * inv_rms * self.weight


def chebyshev_silu_torch(
    z: torch.Tensor, bound_r: float, c0: float, c1: float, c2: float, c4: float
) -> torch.Tensor:
    """Vectorized DoubleAI Step 2 degree-4 even Chebyshev SiLU approximation."""
    t = torch.clamp(z, -bound_r, bound_r) * (1.0 / bound_r)
    t2 = t * t
    T2 = 2.0 * t2 - 1.0
    T4 = 8.0 * (t2 * t2) - 8.0 * t2 + 1.0
    return c0 + c1 * t + c2 * T2 + c4 * T4


class TRMAttention(nn.Module):
    """Multi-head self-attention with learned per-head 81x81 spatial bias and independent QK/VO ranks."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        head_dim_qk: int | None = None,
        head_dim_vo: int | None = None,
        n_tokens: int = 81,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim_qk = head_dim_qk if head_dim_qk is not None else d_model // n_heads
        self.head_dim_vo = head_dim_vo if head_dim_vo is not None else d_model // n_heads
        self.scale = 1.0 / math.sqrt(float(self.head_dim_qk))

        self.w_q = nn.Linear(d_model, n_heads * self.head_dim_qk, bias=False)
        self.w_k = nn.Linear(d_model, n_heads * self.head_dim_qk, bias=False)
        self.w_v = nn.Linear(d_model, n_heads * self.head_dim_vo, bias=False)
        self.w_o = nn.Linear(n_heads * self.head_dim_vo, d_model, bias=False)
        # Pure learned 81x81 spatial attention bias (zero hardcoded Sudoku topology)
        self.attn_bias = nn.Parameter(torch.zeros(n_heads, n_tokens, n_tokens))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, n, _ = x.shape
        q = self.w_q(x).view(b, n, self.n_heads, self.head_dim_qk).transpose(1, 2)
        k = self.w_k(x).view(b, n, self.n_heads, self.head_dim_qk).transpose(1, 2)
        v = self.w_v(x).view(b, n, self.n_heads, self.head_dim_vo).transpose(1, 2)

        scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale + self.attn_bias.unsqueeze(0)
        attn = F.softmax(scores, dim=-1)
        out = torch.matmul(attn, v).transpose(1, 2).contiguous().view(b, n, self.n_heads * self.head_dim_vo)
        return self.w_o(out)


class TRMSwiGLUFFN(nn.Module):
    """SwiGLU FFN supporting exact Chebyshev SiLU folding and 0-1 MILP single-input unit splitting."""

    def __init__(
        self,
        d_model: int,
        d_ff_full: int,
        d_ff_lin: int = 0,
        d_ff_silu1: int = 0,
        cheb_cfg: dict[str, float] | None = None,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.d_ff_full = d_ff_full
        self.d_ff_lin = d_ff_lin
        self.d_ff_silu1 = d_ff_silu1
        self.cheb_cfg = cheb_cfg

        self.w_gate = nn.Linear(d_model, d_ff_full, bias=False)
        self.w_val = nn.Linear(d_model, d_ff_full, bias=False)
        self.w_down = nn.Linear(d_ff_full, d_model, bias=False)

        # MILP single-input folded branches (saves half the input projection weights + FLOPs)
        if d_ff_lin > 0:
            self.w_lin_in = nn.Linear(d_model, d_ff_lin, bias=False)
            self.w_lin_down = nn.Linear(d_ff_lin, d_model, bias=False)
        else:
            self.w_lin_in = None
            self.w_lin_down = None

        if d_ff_silu1 > 0:
            self.w_silu1_in = nn.Linear(d_model, d_ff_silu1, bias=False)
            self.w_silu1_down = nn.Linear(d_ff_silu1, d_model, bias=False)
        else:
            self.w_silu1_in = None
            self.w_silu1_down = None

        # Folded constant bias from MILP constant/affine intercepts
        self.register_buffer("const_bias", torch.zeros(d_model))
        self.has_const_bias = False

    def _act(self, g: torch.Tensor) -> torch.Tensor:
        if self.cheb_cfg is not None:
            return chebyshev_silu_torch(
                g,
                self.cheb_cfg["bound_r"],
                self.cheb_cfg["c0"],
                self.cheb_cfg["c1"],
                self.cheb_cfg["c2"],
                self.cheb_cfg["c4"],
            )
        return F.silu(g)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.w_down(self.w_val(x) * self._act(self.w_gate(x)))
        if self.w_lin_in is not None and self.w_lin_down is not None:
            out = out + self.w_lin_down(self.w_lin_in(x))
        if self.w_silu1_in is not None and self.w_silu1_down is not None:
            out = out + self.w_silu1_down(self._act(self.w_silu1_in(x)))
        if self.has_const_bias:
            out = out + self.const_bias
        return out


class TRMLayer(nn.Module):
    def __init__(
        self,
        d_model: int,
        n_heads: int,
        d_ff_full: int,
        head_dim_qk: int | None = None,
        head_dim_vo: int | None = None,
        d_ff_lin: int = 0,
        d_ff_silu1: int = 0,
        cheb_cfg: dict[str, float] | None = None,
    ) -> None:
        super().__init__()
        self.norm1 = RMSNorm(d_model)
        self.attn = TRMAttention(d_model, n_heads, head_dim_qk=head_dim_qk, head_dim_vo=head_dim_vo)
        self.norm2 = RMSNorm(d_model)
        self.ffn = TRMSwiGLUFFN(
            d_model,
            d_ff_full=d_ff_full,
            d_ff_lin=d_ff_lin,
            d_ff_silu1=d_ff_silu1,
            cheb_cfg=cheb_cfg,
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        z = z + self.attn(self.norm1(z))
        z = z + self.ffn(self.norm2(z))
        return z


class SudokuTRM(nn.Module):
    """Looped Tiny/Large Recursive Model for 9x9 Sudoku with input injection & deep supervision."""

    def __init__(
        self,
        d_model: int = 384,
        n_heads: int = 8,
        d_ff: int = 1536,
        n_layers: int = 2,
        n_steps: int = 6,
        head_dim_qk: int | list[int] | None = None,
        head_dim_vo: int | list[int] | None = None,
        d_ff_full_list: list[int] | None = None,
        d_ff_lin_list: list[int] | None = None,
        d_ff_silu1_list: list[int] | None = None,
        n_heads_list: list[int] | None = None,
        cheb_cfgs: list[dict[str, float] | None] | None = None,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_ff = d_ff
        self.n_layers = n_layers
        self.n_steps = n_steps

        self.token_emb = nn.Embedding(10, d_model)
        self.pos_emb = nn.Embedding(81, d_model)
        self.register_buffer("pos_idx", torch.arange(81, dtype=torch.long), persistent=False)

        layers: list[TRMLayer] = []
        for idx in range(n_layers):
            nh = n_heads_list[idx] if n_heads_list is not None else n_heads
            hqk = head_dim_qk[idx] if isinstance(head_dim_qk, list) else head_dim_qk
            hvo = head_dim_vo[idx] if isinstance(head_dim_vo, list) else head_dim_vo
            dff_f = d_ff_full_list[idx] if d_ff_full_list is not None else d_ff
            dff_l = d_ff_lin_list[idx] if d_ff_lin_list is not None else 0
            dff_s = d_ff_silu1_list[idx] if d_ff_silu1_list is not None else 0
            ccfg = cheb_cfgs[idx] if cheb_cfgs is not None else None
            layers.append(
                TRMLayer(
                    d_model=d_model,
                    n_heads=nh,
                    d_ff_full=dff_f,
                    head_dim_qk=hqk,
                    head_dim_vo=hvo,
                    d_ff_lin=dff_l,
                    d_ff_silu1=dff_s,
                    cheb_cfg=ccfg,
                )
            )
        self.layers = nn.ModuleList(layers)
        self.norm_out = RMSNorm(d_model)
        self.head = nn.Linear(d_model, 10, bias=True)

        self._init_weights()

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, mean=0.0, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Embedding):
                nn.init.normal_(m.weight, mean=0.0, std=0.02)

    def embed_input(self, x: torch.Tensor) -> torch.Tensor:
        return self.token_emb(x) + self.pos_emb(self.pos_idx).unsqueeze(0)

    def step_once(self, z: torch.Tensor, x_emb: torch.Tensor) -> torch.Tensor:
        h = z + x_emb
        for layer in self.layers:
            h = layer(h)
        return h

    def forward_trajectory(
        self, x: torch.Tensor, steps: int | None = None
    ) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
        """Return (states z_1..z_K, logits_1..logits_K) for deep supervision & Agonist trace probes."""
        k_steps = self.n_steps if steps is None else int(steps)
        x_emb = self.embed_input(x)
        z = torch.zeros_like(x_emb)
        states: list[torch.Tensor] = []
        logits_list: list[torch.Tensor] = []
        for _ in range(k_steps):
            z = self.step_once(z, x_emb)
            states.append(z)
            logits_list.append(self.head(self.norm_out(z)))
        return states, logits_list

    def forward(self, x: torch.Tensor, steps: int | None = None) -> torch.Tensor:
        k_steps = self.n_steps if steps is None else int(steps)
        x_emb = self.embed_input(x)
        z = torch.zeros_like(x_emb)
        for _ in range(k_steps):
            z = self.step_once(z, x_emb)
        return self.head(self.norm_out(z))

    def param_count(self) -> int:
        return sum(p.numel() for p in self.parameters())


# ---------------------------------------------------------------------------
# Fast Vectorized Z^16 Spherical Lattice & Uniform INT4 PTQ Quantizers
# ---------------------------------------------------------------------------


def lattice_quantize_z16_tensor(
    w: torch.Tensor,
    *,
    norm_sq_bound: int = 280,
    stages: int = 1,
    residual_scale: float = 0.125,
) -> tuple[torch.Tensor, dict[str, int]]:
    """Fast exact vectorized Z^16 spherical lattice code ||z||_2^2 <= 280 (DoubleAI Steps 9 & 11).

    Each 16-weight group encodes into a single int64 (8 bytes -> 4 bits/weight per stage),
    plus 1 FP16 scale per row (2 bytes/row), with ZERO codebook table bytes.
    """
    orig_shape = tuple(w.shape)
    mat = w.detach().to(torch.float32)
    if mat.ndim == 1:
        mat = mat.unsqueeze(0)
    elif mat.ndim > 2:
        mat = mat.reshape(mat.shape[0], -1)
    rows, cols = mat.shape
    pad = (16 - (cols % 16)) % 16
    if pad:
        mat = F.pad(mat, (0, pad), mode="constant", value=0.0)
    n_groups = mat.shape[1] // 16
    g = mat.view(rows, n_groups, 16)

    target_norm = math.sqrt(float(norm_sq_bound)) * 0.90
    gnorms = torch.linalg.norm(g, dim=-1)  # (rows, n_groups)
    row_max = gnorms.max(dim=-1).values  # (rows,)
    scale = torch.clamp(row_max / target_norm, min=1e-12)
    # Quantize scale to FP16 so dequantization matches exact stored scale bytes
    scale_fp16 = scale.to(torch.float16).to(torch.float32)
    scale_fp16 = torch.where(row_max < 1e-12, torch.ones_like(scale_fp16), scale_fp16)

    s_b = scale_fp16.view(rows, 1, 1)
    z1 = torch.round(g / s_b)
    sq1 = (z1 * z1).sum(dim=-1)
    over1 = sq1 > norm_sq_bound
    if over1.any():
        shrink1 = torch.sqrt(float(norm_sq_bound) / torch.clamp(sq1, min=1.0)) * 0.98
        z1 = torch.where(over1.unsqueeze(-1), torch.trunc(z1 * shrink1.unsqueeze(-1)), z1)
    approx = z1 * s_b
    approx = torch.where((row_max < 1e-12).view(rows, 1, 1), torch.zeros_like(approx), approx)

    if stages >= 2:
        rem = g - approx
        s2 = torch.clamp(scale_fp16 * float(residual_scale), min=1e-12).view(rows, 1, 1)
        z2 = torch.round(rem / s2)
        sq2 = (z2 * z2).sum(dim=-1)
        over2 = sq2 > norm_sq_bound
        if over2.any():
            shrink2 = torch.sqrt(float(norm_sq_bound) / torch.clamp(sq2, min=1.0)) * 0.98
            z2 = torch.where(over2.unsqueeze(-1), torch.trunc(z2 * shrink2.unsqueeze(-1)), z2)
        approx = approx + z2 * s2

    recon = approx.view(rows, -1)[:, :cols].reshape(orig_shape).to(w.dtype)
    total_groups = rows * n_groups
    weights_bytes = total_groups * 8 * int(stages) + rows * 2
    return recon, {"groups": int(total_groups), "stages": int(stages), "weights_bytes": int(weights_bytes)}


def ptq_int4_group_tensor(w: torch.Tensor, group_size: int = 32) -> tuple[torch.Tensor, dict[str, int]]:
    """Hardware-native symmetric per-group INT4 PTQ baseline (4 bits/weight + FP16 scale/group)."""
    orig_shape = tuple(w.shape)
    mat = w.detach().to(torch.float32)
    flat = mat.reshape(-1)
    n = flat.numel()
    pad = (group_size - (n % group_size)) % group_size
    if pad:
        flat = F.pad(flat, (0, pad), mode="constant", value=0.0)
    g = flat.view(-1, group_size)
    n_groups = g.shape[0]
    amax = g.abs().max(dim=-1, keepdim=True).values
    scale = torch.clamp(amax / 7.0, min=1e-12).to(torch.float16).to(torch.float32)
    q = torch.clamp(torch.round(g / scale), -7.0, 7.0)
    recon = (q * scale).reshape(-1)[:n].reshape(orig_shape).to(w.dtype)
    # 4 bits/weight = group_size / 2 bytes per group + 2 bytes FP16 scale per group
    weights_bytes = n_groups * (group_size // 2 + 2)
    return recon, {"groups": int(n_groups), "weights_bytes": int(weights_bytes)}


# ---------------------------------------------------------------------------
# Track B Visit-Compiled Cyborg Symbolic Peer-Consistency Source & Executor
# ---------------------------------------------------------------------------

CYBORG_SUDOKU_RULE_SOURCE = """\
def cyborg_peer_refine(puzzle, logits, peers, passes=2):
    # Symbolic visit-compiled naked-single & peer-elimination consistency layer
    # Strictly billed to B_code^{zstd} via canonical zstd -19 (empty dictionary).
    out = logits.clone()
    out[:, :, 0] = -1e4
    for b in range(puzzle.shape[0]):
        grid = puzzle[b].tolist()
        for i, v in enumerate(grid):
            if v > 0:
                out[b, i, :] = -1e4
                out[b, i, v] = 20.0
        for _ in range(passes):
            changed = False
            for i in range(81):
                if grid[i] > 0:
                    continue
                used = 0
                for p in peers[i]:
                    pv = grid[p]
                    if pv > 0:
                        used |= 1 << pv
                        out[b, i, pv] -= 8.0
                avail = 0x3FE & ~used
                if avail and (avail & (avail - 1)) == 0:
                    d = avail.bit_length() - 1
                    grid[i] = d
                    out[b, i, :] = -1e4
                    out[b, i, d] = 20.0
                    changed = True
            if not changed:
                break
    return out
"""


def apply_cyborg_peer_refine(puzzle: torch.Tensor, logits: torch.Tensor, passes: int = 2) -> torch.Tensor:
    """Execute the exact Track B symbolic visit-compiled peer-consistency rule on GPU/CPU tensors."""
    device = logits.device
    puz_cpu = puzzle.detach().cpu().numpy()
    out = logits.detach().float().clone().cpu().numpy()
    out[:, :, 0] = -1e4
    b_size = puz_cpu.shape[0]
    for b in range(b_size):
        grid = puz_cpu[b].tolist()
        for i, v in enumerate(grid):
            if v > 0:
                out[b, i, :] = -1e4
                out[b, i, v] = 20.0
        for _ in range(passes):
            changed = False
            for i in range(81):
                if grid[i] > 0:
                    continue
                used = 0
                for p in PEERS[i]:
                    pv = grid[p]
                    if pv > 0:
                        used |= 1 << pv
                        out[b, i, pv] -= 8.0
                avail = 0x3FE & ~used
                if avail and (avail & (avail - 1)) == 0:
                    d = avail.bit_length() - 1
                    grid[i] = d
                    out[b, i, :] = -1e4
                    out[b, i, d] = 20.0
                    changed = True
            if not changed:
                break
    return torch.from_numpy(out).to(device=device, dtype=logits.dtype)


# ---------------------------------------------------------------------------
# Exact MDL Byte Accounting & Canonical Weights Hashing
# ---------------------------------------------------------------------------


@dataclass
class MDLByteSpec:
    weights_bytes: int
    sparse_indices_bytes: int = 0
    codebooks_bytes: int = 0
    adapters_bytes: int = 0
    symbolic_code_source: str = ""
    per_tensor_bytes: dict[str, int] = field(default_factory=dict)

    @property
    def non_code_bytes(self) -> int:
        return int(self.weights_bytes + self.sparse_indices_bytes + self.codebooks_bytes + self.adapters_bytes)


def compute_bf16_mdl_spec(model: SudokuTRM) -> MDLByteSpec:
    """Exact BF16 MDL byte ledger (2 bytes/param for every trainable parameter + non-zero buffers)."""
    per_tensor: dict[str, int] = {}
    w_bytes = 0
    for name, p in model.named_parameters():
        nb = int(p.numel()) * 2
        per_tensor[name] = nb
        w_bytes += nb
    # Include folded const_bias buffers if active
    for idx, layer in enumerate(model.layers):
        if layer.ffn.has_const_bias:
            nb = int(layer.ffn.const_bias.numel()) * 2
            per_tensor[f"layers.{idx}.ffn.const_bias"] = nb
            w_bytes += nb
    return MDLByteSpec(weights_bytes=w_bytes, per_tensor_bytes=per_tensor)


def hash_model_weights(model: nn.Module) -> str:
    """Deterministic SHA-256 over sorted FP32 parameter tensors."""
    h = hashlib.sha256()
    for name in sorted(model.state_dict()):
        t = model.state_dict()[name].detach().cpu().to(torch.float32).contiguous()
        h.update(name.encode("utf-8") + b"\x00")
        h.update(str(tuple(t.shape)).encode("ascii") + b"\x00")
        h.update(t.numpy().tobytes())
    return h.hexdigest()
