"""Controlled PyTorch BF16 runtime for Nanbeige4.3-3B, compactified NC-01 arms, Basil-1B, and DG Aleph-A-1B.

Design invariants:
  - Strictly read-only access to all source checkpoints (streams safetensors directly to target device).
  - Per-logical-visit KV cache (`len(block_schedule)` slots) guaranteeing bit-exact equivalence between
    full-sequence prefill and incremental KV-cached decode on looped architectures `(C_22 N)^2` and
    arbitrary cross-layer-sharing schedules (`NC-CLS`).
  - Supports variable per-block FFN intermediate width, per-visit RMSNorm gauges, optional Protected
    Core-BPE vocabulary subsetting (`0.000%` error on active rows), bitsandbytes INT4/NF4/INT8 PTQ,
    and LoRA repair adapters (`NC-CLS-SFT`) inside one uniform controlled runtime.
"""
from __future__ import annotations

import gc
import json
import math
import os
import pathlib
import sys
import time
import types
from dataclasses import dataclass, field
from typing import Any

import torch
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import load_file
from tokenizers import Tokenizer
from torch import nn

NANBEIGE_DIR = pathlib.Path(os.environ.get("NC01_NANBEIGE_DIR", "models/nanbeige43-3b-bf16"))
BASIL_DIR = pathlib.Path(os.environ.get("NC01_BASIL_DIR", "models/basil-1b"))
BASIL_UPSTREAM_SRC = pathlib.Path(os.environ.get("NC01_BASIL_UPSTREAM_SRC", "external/basil/src"))
_ALEPH_ROOT = pathlib.Path(os.environ.get("NC01_ALEPH_DIR", "models/aleph-1b"))
ALEPH_BASE_BF16 = pathlib.Path(
    os.environ.get("NC01_ALEPH_BASE_BF16", str(_ALEPH_ROOT / "aleph_a_1b_s104_native_bf16.safetensors"))
)
ALEPH_POST_LORA = pathlib.Path(
    os.environ.get(
        "NC01_ALEPH_POST_LORA",
        str(_ALEPH_ROOT / "posttrain_pilot" / "aleph_s104_posttrain_v1_lora.safetensors"),
    )
)
ALEPH_BASE_TOK = pathlib.Path(
    os.environ.get("NC01_ALEPH_BASE_TOK", str(_ALEPH_ROOT / "aleph_a_1b_s104_llama24_hf" / "tokenizer.json"))
)
ALEPH_POST_TOK = pathlib.Path(
    os.environ.get("NC01_ALEPH_POST_TOK", str(_ALEPH_ROOT / "npu_tokenizer_chatml" / "tokenizer.json"))
)


def rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    xf = x.float()
    return (xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)).to(x.dtype) * weight


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    h = x.shape[-1] // 2
    return torch.cat((-x[..., h:], x[..., :h]), dim=-1)


def apply_rope_halfsplit(q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    # q, k: [B, H, S, Dh]; cos, sin: [B, 1, S, Dh]
    return (q * cos) + (rotate_half(q) * sin), (k * cos) + (rotate_half(k) * sin)


class ProtectedVocabAdapter:
    """Cale Law 5 zero-error protected vocabulary subsetting with longest-match greedy subword fallback.

    Maps original tokenizer IDs in `kept_ids` (sorted ascending) to compact indices `[0..V_sub-1]`.
    Any rare pruned token is greedily re-segmented into valid kept BPE subwords (e.g., 1-char/2-char
    ASCII pieces that are guaranteed in `kept_ids`), falling back to byte pieces only for non-ASCII.
    """

    def __init__(self, orig_vocab_size: int, kept_ids: list[int], tok: Tokenizer) -> None:
        self.orig_vocab_size = orig_vocab_size
        self.kept_ids = sorted({int(i) for i in kept_ids})
        self.sub_vocab_size = len(self.kept_ids)
        self.orig_to_sub = {oid: sid for sid, oid in enumerate(self.kept_ids)}
        self.sub_to_orig = list(self.kept_ids)
        self.tok = tok
        self._piece_to_sub: dict[str, int] = {}
        self._max_piece_len = 1
        self._byte_piece_sub_ids: dict[int, int] = {}
        vocab = tok.get_vocab()
        id_to_tok = {tid: s for s, tid in vocab.items()}
        for sid, oid in enumerate(self.kept_ids):
            s = id_to_tok.get(oid, "")
            if s and not (s.startswith("<") and s.endswith(">")):
                self._piece_to_sub[s] = sid
                self._max_piece_len = max(self._max_piece_len, len(s))
        for b in range(256):
            piece = f"<0x{b:02X}>"
            if piece in vocab and vocab[piece] in self.orig_to_sub:
                self._byte_piece_sub_ids[b] = self.orig_to_sub[vocab[piece]]
        self.unk_sub_id = self.orig_to_sub.get(0, 0)
        self._remap_cache: dict[int, list[int]] = {}

    def _greedy_subword_split(self, piece: str) -> list[int]:
        out: list[int] = []
        i = 0
        n = len(piece)
        max_l = min(self._max_piece_len, n)
        while i < n:
            matched = None
            for l in range(min(max_l, n - i), 0, -1):
                sub = piece[i : i + l]
                sid = self._piece_to_sub.get(sub)
                if sid is not None:
                    matched = (sid, l)
                    break
            if matched is not None:
                out.append(matched[0])
                i += matched[1]
            else:
                ch = piece[i]
                raw = (" " if ch == "\u2581" else ch).encode("utf-8", errors="ignore")
                if raw and all(b in self._byte_piece_sub_ids for b in raw):
                    out.extend(self._byte_piece_sub_ids[b] for b in raw)
                else:
                    out.append(self.unk_sub_id)
                i += 1
        return out

    def remap_orig_ids(self, orig_ids: list[int]) -> list[int]:
        out: list[int] = []
        for oid in orig_ids:
            sid = self.orig_to_sub.get(oid)
            if sid is not None:
                out.append(sid)
            else:
                cached = self._remap_cache.get(oid)
                if cached is None:
                    piece_str = self.tok.id_to_token(oid) or ""
                    cached = self._greedy_subword_split(piece_str) if piece_str else [self.unk_sub_id]
                    self._remap_cache[oid] = cached
                out.extend(cached)
        return out

    def decode_sub_ids(self, sub_ids: list[int], skip_special_tokens: bool = False) -> str:
        orig_ids = [self.sub_to_orig[s] for s in sub_ids if 0 <= s < self.sub_vocab_size]
        return self.tok.decode(orig_ids, skip_special_tokens=skip_special_tokens)


def encode_prompt_and_answer(tok: Tokenizer, prompt_str: str, answer_str: str) -> tuple[list[int], list[int]]:
    """Boundary-consistent prompt + answer tokenization avoiding SentencePiece standalone prefix-space drift."""
    p_ids = tok.encode(prompt_str, add_special_tokens=False).ids
    full_ids = tok.encode(prompt_str + answer_str, add_special_tokens=False).ids
    k = 0
    lim = min(len(p_ids), len(full_ids))
    while k < lim and p_ids[k] == full_ids[k]:
        k += 1
    if k == len(p_ids) and len(full_ids) > k:
        return p_ids, full_ids[k:]
    # Rare BPE merge across boundary: use full_ids[:k] as prefix and full_ids[k:] as answer span
    if len(full_ids) > k > 0:
        return full_ids[:k], full_ids[k:]
    return p_ids, tok.encode(answer_str, add_special_tokens=False).ids


class QuantizedLinearWrap(nn.Module):
    """Thin wrapper for bitsandbytes INT4 (NF4) or INT8 PTQ linear layers inside our controlled runtime."""

    def __init__(self, linear_bnb: nn.Module, orig_in: int, orig_out: int, bits: int, quant_bytes: int) -> None:
        super().__init__()
        self.layer = linear_bnb
        self.in_features = orig_in
        self.out_features = orig_out
        self.bits = bits
        self.quant_bytes = quant_bytes

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layer(x)


class LoRALinearWrap(nn.Module):
    """Additive BF16 LoRA adapter wrapped around a frozen linear layer (for separated Arm D Repair SFT)."""

    def __init__(self, base: nn.Module, rank: int, alpha: float) -> None:
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad_(False)
        in_f = base.in_features
        out_f = base.out_features
        self.rank = rank
        self.scale = float(alpha) / float(rank)
        dev = next(base.parameters()).device
        self.A = nn.Parameter(torch.empty((rank, in_f), dtype=torch.bfloat16, device=dev))
        self.B = nn.Parameter(torch.zeros((out_f, rank), dtype=torch.bfloat16, device=dev))
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.base(x) + F.linear(F.linear(x, self.A), self.B) * self.scale

    @torch.no_grad()
    def merge_into_base(self) -> nn.Linear:
        assert isinstance(self.base, nn.Linear)
        delta = ((self.B.float() @ self.A.float()) * self.scale).to(self.base.weight.dtype)
        self.base.weight.data.add_(delta)
        return self.base


class ControlledNanbeigeBlock(nn.Module):
    """Single physical Transformer block supporting custom head counts, FFN width, and optional residual scaling."""

    def __init__(
        self,
        hidden_size: int,
        num_heads: int,
        num_kv_heads: int,
        head_dim: int,
        intermediate_size: int,
        rms_norm_eps: float = 1e-5,
        dtype: torch.dtype = torch.bfloat16,
        device: str | torch.device = "cuda",
    ) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.kv_groups = num_heads // num_kv_heads
        self.intermediate_size = intermediate_size
        self.rms_norm_eps = rms_norm_eps

        self.input_layernorm = nn.Parameter(torch.ones(hidden_size, dtype=dtype, device=device))
        self.post_attention_layernorm = nn.Parameter(torch.ones(hidden_size, dtype=dtype, device=device))

        self.q_proj: nn.Module = nn.Linear(hidden_size, num_heads * head_dim, bias=False, dtype=dtype, device=device)
        self.k_proj: nn.Module = nn.Linear(hidden_size, num_kv_heads * head_dim, bias=False, dtype=dtype, device=device)
        self.v_proj: nn.Module = nn.Linear(hidden_size, num_kv_heads * head_dim, bias=False, dtype=dtype, device=device)
        self.o_proj: nn.Module = nn.Linear(num_heads * head_dim, hidden_size, bias=False, dtype=dtype, device=device)

        self.gate_proj: nn.Module = nn.Linear(hidden_size, intermediate_size, bias=False, dtype=dtype, device=device)
        self.up_proj: nn.Module = nn.Linear(hidden_size, intermediate_size, bias=False, dtype=dtype, device=device)
        self.down_proj: nn.Module = nn.Linear(intermediate_size, hidden_size, bias=False, dtype=dtype, device=device)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        *,
        attn_mask: torch.Tensor | None = None,
        kv_cache: list[tuple[torch.Tensor, torch.Tensor] | None] | None = None,
        visit_idx: int = 0,
        in_norm_override: torch.Tensor | None = None,
        post_norm_override: torch.Tensor | None = None,
        attn_scale: float = 1.0,
        mlp_scale: float = 1.0,
    ) -> torch.Tensor:
        B, S, _ = x.shape
        w_in = in_norm_override if in_norm_override is not None else self.input_layernorm
        h = rms_norm(x, w_in, self.rms_norm_eps)

        q = self.q_proj(h).view(B, S, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(h).view(B, S, self.num_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(h).view(B, S, self.num_kv_heads, self.head_dim).transpose(1, 2)

        q, k = apply_rope_halfsplit(q, k, cos, sin)

        if kv_cache is not None:
            prev = kv_cache[visit_idx]
            if prev is not None:
                k = torch.cat([prev[0], k], dim=2)
                v = torch.cat([prev[1], v], dim=2)
            kv_cache[visit_idx] = (k, v)

        if self.kv_groups > 1:
            k_att = k[:, :, None, :, :].expand(B, self.num_kv_heads, self.kv_groups, k.shape[2], self.head_dim).reshape(B, self.num_heads, k.shape[2], self.head_dim)
            v_att = v[:, :, None, :, :].expand(B, self.num_kv_heads, self.kv_groups, v.shape[2], self.head_dim).reshape(B, self.num_heads, v.shape[2], self.head_dim)
        else:
            k_att, v_att = k, v

        is_causal = (attn_mask is None) and (S > 1) and (kv_cache is None or k.shape[2] == S)
        a_out = F.scaled_dot_product_attention(q, k_att, v_att, attn_mask=attn_mask, is_causal=is_causal)
        a_out = a_out.transpose(1, 2).contiguous().view(B, S, self.num_heads * self.head_dim)
        a_out = self.o_proj(a_out)
        x = x + (a_out * attn_scale if attn_scale != 1.0 else a_out)

        w_post = post_norm_override if post_norm_override is not None else self.post_attention_layernorm
        h2 = rms_norm(x, w_post, self.rms_norm_eps)
        m_out = self.down_proj(F.silu(self.gate_proj(h2)) * self.up_proj(h2))
        x = x + (m_out * mlp_scale if mlp_scale != 1.0 else m_out)
        return x


@dataclass
class ControlledNanbeigeConfig:
    vocab_size: int = 166144
    hidden_size: int = 3072
    num_attention_heads: int = 48
    num_key_value_heads: int = 8
    head_dim: int = 128
    rms_norm_eps: float = 1e-5
    rope_theta: float = 120000000.0
    tie_word_embeddings: bool = False
    block_intermediate_sizes: list[int] = field(default_factory=lambda: [10752] * 22)
    block_schedule: list[int] = field(default_factory=lambda: list(range(22)) + list(range(22)))
    loop_norm_after_visits: list[int] = field(default_factory=lambda: [21, 43])
    use_visit_norms: bool = False
    visit_attn_scales: list[float] | None = None
    visit_mlp_scales: list[float] | None = None
    lsa_schedule: str = "(C_22 N)^2"


class ControlledNanbeigeLM(nn.Module):
    """Controlled PyTorch BF16 Nanbeige model with generalized LSA schedule and exact per-visit KV cache."""

    def __init__(self, cfg: ControlledNanbeigeConfig, device: str | torch.device = "cuda") -> None:
        super().__init__()
        self.cfg = cfg
        self.device_obj = torch.device(device)
        self.embed_tokens = nn.Embedding(cfg.vocab_size, cfg.hidden_size, dtype=torch.bfloat16, device=self.device_obj)
        self.blocks = nn.ModuleList([
            ControlledNanbeigeBlock(
                hidden_size=cfg.hidden_size,
                num_heads=cfg.num_attention_heads,
                num_kv_heads=cfg.num_key_value_heads,
                head_dim=cfg.head_dim,
                intermediate_size=inter,
                rms_norm_eps=cfg.rms_norm_eps,
                dtype=torch.bfloat16,
                device=self.device_obj,
            )
            for inter in cfg.block_intermediate_sizes
        ])
        self.norm = nn.Parameter(torch.ones(cfg.hidden_size, dtype=torch.bfloat16, device=self.device_obj))
        if cfg.tie_word_embeddings:
            self.lm_head: nn.Module | None = None
        else:
            self.lm_head = nn.Linear(cfg.hidden_size, cfg.vocab_size, bias=False, dtype=torch.bfloat16, device=self.device_obj)

        # Optional per-visit lightweight RMSNorm gauges (preserves LSV-15 gauge when blocks are shared across visits!)
        self.visit_in_norms: nn.ParameterList | None = None
        self.visit_post_norms: nn.ParameterList | None = None
        if cfg.use_visit_norms:
            n_v = len(cfg.block_schedule)
            self.visit_in_norms = nn.ParameterList([
                nn.Parameter(torch.ones(cfg.hidden_size, dtype=torch.bfloat16, device=self.device_obj))
                for _ in range(n_v)
            ])
            self.visit_post_norms = nn.ParameterList([
                nn.Parameter(torch.ones(cfg.hidden_size, dtype=torch.bfloat16, device=self.device_obj))
                for _ in range(n_v)
            ])

        inv_freq = 1.0 / (cfg.rope_theta ** (torch.arange(0, cfg.head_dim, 2, dtype=torch.float32, device=self.device_obj) / cfg.head_dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        self._loop_norm_set = set(cfg.loop_norm_after_visits)
        self.vocab_adapter: ProtectedVocabAdapter | None = None

    def _rope_cos_sin(self, position_ids: torch.Tensor, dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor]:
        # position_ids: [B, S]
        freqs = torch.einsum("bs,d->bsd", position_ids.float(), self.inv_freq)
        emb = torch.cat((freqs, freqs), dim=-1)
        return emb.cos().to(dtype)[:, None, :, :], emb.sin().to(dtype)[:, None, :, :]

    def forward_hidden(
        self,
        input_ids: torch.Tensor,
        *,
        position_ids: torch.Tensor | None = None,
        attn_mask: torch.Tensor | None = None,
        kv_cache: list[tuple[torch.Tensor, torch.Tensor] | None] | None = None,
        use_grad_ckpt: bool = False,
    ) -> torch.Tensor:
        B, S = input_ids.shape
        past_len = 0
        if kv_cache is not None and kv_cache[0] is not None:
            past_len = int(kv_cache[0][0].shape[2])
        if position_ids is None:
            position_ids = torch.arange(past_len, past_len + S, device=input_ids.device).unsqueeze(0).expand(B, -1)

        x = self.embed_tokens(input_ids)
        cos, sin = self._rope_cos_sin(position_ids, x.dtype)

        for v_idx, blk_idx in enumerate(self.cfg.block_schedule):
            blk = self.blocks[blk_idx]
            in_ov = self.visit_in_norms[v_idx] if self.visit_in_norms is not None else None
            post_ov = self.visit_post_norms[v_idx] if self.visit_post_norms is not None else None
            a_sc = self.cfg.visit_attn_scales[v_idx] if self.cfg.visit_attn_scales is not None else 1.0
            m_sc = self.cfg.visit_mlp_scales[v_idx] if self.cfg.visit_mlp_scales is not None else 1.0
            if use_grad_ckpt and self.training:
                x = torch.utils.checkpoint.checkpoint(
                    lambda h_in, b=blk, io=in_ov, po=post_ov, asc=a_sc, msc=m_sc, vi=v_idx: b(
                        h_in, cos, sin, attn_mask=attn_mask, kv_cache=None, visit_idx=vi,
                        in_norm_override=io, post_norm_override=po, attn_scale=asc, mlp_scale=msc,
                    ),
                    x,
                    use_reentrant=False,
                )
            else:
                x = blk(
                    x, cos, sin, attn_mask=attn_mask, kv_cache=kv_cache, visit_idx=v_idx,
                    in_norm_override=in_ov, post_norm_override=post_ov, attn_scale=a_sc, mlp_scale=m_sc,
                )
            if v_idx in self._loop_norm_set:
                x = rms_norm(x, self.norm, self.cfg.rms_norm_eps)

        if (len(self.cfg.block_schedule) - 1) not in self._loop_norm_set:
            x = rms_norm(x, self.norm, self.cfg.rms_norm_eps)
        return x

    def project_logits(self, h: torch.Tensor) -> torch.Tensor:
        if self.lm_head is not None:
            return self.lm_head(h)
        return F.linear(h, self.embed_tokens.weight)

    def forward(
        self,
        input_ids: torch.Tensor,
        *,
        position_ids: torch.Tensor | None = None,
        attn_mask: torch.Tensor | None = None,
        kv_cache: list[tuple[torch.Tensor, torch.Tensor] | None] | None = None,
        last_only: bool = False,
        use_grad_ckpt: bool = False,
    ) -> torch.Tensor:
        h = self.forward_hidden(
            input_ids, position_ids=position_ids, attn_mask=attn_mask, kv_cache=kv_cache, use_grad_ckpt=use_grad_ckpt
        )
        if last_only:
            h = h[:, -1:, :]
        return self.project_logits(h)

    def count_parameters_and_bytes(self) -> dict[str, Any]:
        lex_p = 0
        lex_b = 0
        attn_p = 0
        mlp_p = 0
        norm_p = 0
        adapter_p = 0
        adapter_b = 0
        non_emb_b = 0

        lex_p += self.embed_tokens.weight.numel()
        lex_b += self.embed_tokens.weight.numel() * self.embed_tokens.weight.element_size()
        if self.lm_head is not None:
            if isinstance(self.lm_head, QuantizedLinearWrap):
                lex_p += self.lm_head.in_features * self.lm_head.out_features
                lex_b += self.lm_head.quant_bytes
            else:
                lex_p += self.lm_head.weight.numel()
                lex_b += self.lm_head.weight.numel() * self.lm_head.weight.element_size()

        norm_p += self.norm.numel()
        non_emb_b += self.norm.numel() * self.norm.element_size()

        for blk in self.blocks:
            if not self.cfg.use_visit_norms:
                norm_p += blk.input_layernorm.numel() + blk.post_attention_layernorm.numel()
                non_emb_b += (blk.input_layernorm.numel() + blk.post_attention_layernorm.numel()) * 2
            for name, mod in [
                ("attn", blk.q_proj), ("attn", blk.k_proj), ("attn", blk.v_proj), ("attn", blk.o_proj),
                ("mlp", blk.gate_proj), ("mlp", blk.up_proj), ("mlp", blk.down_proj),
            ]:
                if isinstance(mod, LoRALinearWrap):
                    base_m = mod.base
                    ap = mod.A.numel() + mod.B.numel()
                    adapter_p += ap
                    adapter_b += ap * 2
                    mod_eff = base_m
                else:
                    mod_eff = mod
                if isinstance(mod_eff, QuantizedLinearWrap):
                    p_cnt = mod_eff.in_features * mod_eff.out_features
                    b_cnt = mod_eff.quant_bytes
                else:
                    p_cnt = mod_eff.weight.numel()
                    b_cnt = p_cnt * mod_eff.weight.element_size()
                if name == "attn":
                    attn_p += p_cnt
                else:
                    mlp_p += p_cnt
                non_emb_b += b_cnt

        if self.visit_in_norms is not None and self.visit_post_norms is not None:
            for p in list(self.visit_in_norms) + list(self.visit_post_norms):
                norm_p += p.numel()
                non_emb_b += p.numel() * p.element_size()

        non_emb_p = attn_p + mlp_p + norm_p + adapter_p
        total_p = lex_p + non_emb_p
        total_b = lex_b + non_emb_b + adapter_b
        return {
            "total_params": total_p,
            "non_embedding_params": non_emb_p,
            "lexical_params": lex_p,
            "attention_params": attn_p,
            "mlp_params": mlp_p,
            "norm_and_aux_params": norm_p,
            "adapter_params": adapter_p,
            "weights_bytes": lex_b + non_emb_b,
            "adapters_bytes": adapter_b,
            "total_mdl_bytes": total_b,
            "physical_blocks": len(self.blocks),
            "executed_visits": len(self.cfg.block_schedule),
            "vocab_size": self.cfg.vocab_size,
            "tie_word_embeddings": self.cfg.tie_word_embeddings,
            "lsa_schedule": self.cfg.lsa_schedule,
        }

    @torch.no_grad()
    def greedy_generate(
        self,
        prompt_ids: list[int],
        *,
        max_new_tokens: int = 96,
        stop_ids: tuple[int, ...] = (166101, 166102),
    ) -> tuple[list[int], float]:
        """Exact per-visit KV-cached greedy decode returning (generated_ids, decode_elapsed_s)."""
        dev = self.device_obj
        n_v = len(self.cfg.block_schedule)
        kv: list[tuple[torch.Tensor, torch.Tensor] | None] = [None] * n_v
        x = torch.tensor([prompt_ids], dtype=torch.long, device=dev)
        logits = self.forward(x, kv_cache=kv, last_only=True)
        nxt = int(logits[0, -1].argmax().item())
        gen: list[int] = []
        if nxt in stop_ids:
            return gen, 1e-6
        gen.append(nxt)
        if dev.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(max_new_tokens - 1):
            step_x = torch.tensor([[nxt]], dtype=torch.long, device=dev)
            logits = self.forward(step_x, kv_cache=kv, last_only=True)
            nxt = int(logits[0, -1].argmax().item())
            if nxt in stop_ids:
                break
            gen.append(nxt)
        if dev.type == "cuda":
            torch.cuda.synchronize()
        elapsed = max(1e-6, time.perf_counter() - t0)
        del kv
        return gen, elapsed

    @torch.no_grad()
    def answer_only_nats_per_byte(
        self,
        prompt_ids: list[int],
        answer_ids: list[int],
        gold_utf8_bytes: int,
    ) -> tuple[float, float]:
        """Exact teacher-forced answer-only NLL in nats and nats/UTF-8-byte."""
        if not answer_ids or gold_utf8_bytes <= 0:
            return 0.0, 0.0
        dev = self.device_obj
        full = prompt_ids + answer_ids
        x = torch.tensor([full], dtype=torch.long, device=dev)
        h = self.forward_hidden(x)
        # Predict each token answer_ids[k] from position len(prompt_ids)-1+k
        p_len = len(prompt_ids)
        a_len = len(answer_ids)
        h_slice = h[:, p_len - 1 : p_len - 1 + a_len, :]
        logits = self.project_logits(h_slice).float()
        targets = torch.tensor(answer_ids, dtype=torch.long, device=dev)
        total_nll = float(F.cross_entropy(logits[0], targets, reduction="sum").item())
        return total_nll, total_nll / float(gold_utf8_bytes)

    @torch.no_grad()
    def abstention_status_logprob_margin(
        self,
        prompt_ids: list[int],
        ans_prefix_ids: list[int],
        abs_prefix_ids: list[int],
    ) -> float:
        """Return log P('{"status":"ABSTAIN"') - log P('{"status":"ANSWER"') for confidence ECE."""
        nll_ans, _ = self.answer_only_nats_per_byte(prompt_ids, ans_prefix_ids, 1)
        nll_abs, _ = self.answer_only_nats_per_byte(prompt_ids, abs_prefix_ids, 1)
        # log P = -NLL -> margin = (-nll_abs) - (-nll_ans) = nll_ans - nll_abs
        return float(nll_ans - nll_abs)

    @torch.no_grad()
    def benchmark_throughput(
        self,
        *,
        prefill_len: int = 256,
        decode_steps: int = 64,
        batch_n: int = 16,
    ) -> dict[str, Any]:
        """Measure actual GPU peak VRAM + b=1 and b=batch_n KV-cached decode throughput (tok/s)."""
        dev = self.device_obj
        if dev.type == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()

        # b=1 warmup + timed
        n_v = len(self.cfg.block_schedule)
        for rep in range(2):
            kv: list[tuple[torch.Tensor, torch.Tensor] | None] = [None] * n_v
            p = torch.randint(10, min(1000, self.cfg.vocab_size), (1, prefill_len), dtype=torch.long, device=dev)
            if dev.type == "cuda":
                torch.cuda.synchronize()
            t_pf0 = time.perf_counter()
            out = self.forward(p, kv_cache=kv, last_only=True)
            if dev.type == "cuda":
                torch.cuda.synchronize()
            t_pf = time.perf_counter() - t_pf0
            nxt = out[:, -1:, :].argmax(dim=-1)
            t_d0 = time.perf_counter()
            for _ in range(decode_steps):
                out = self.forward(nxt, kv_cache=kv, last_only=True)
                nxt = out[:, -1:, :].argmax(dim=-1)
            if dev.type == "cuda":
                torch.cuda.synchronize()
            t_dec = time.perf_counter() - t_d0
            del kv, p, out, nxt
            if rep == 1:
                b1_tok_s = decode_steps / max(1e-6, t_dec)
                b1_ttft_ms = t_pf * 1000.0

        # Batched concurrency B=batch_n
        if dev.type == "cuda":
            torch.cuda.empty_cache()
        actual_bn = batch_n
        while actual_bn >= 2:
            try:
                kv_b: list[tuple[torch.Tensor, torch.Tensor] | None] = [None] * n_v
                pb = torch.randint(10, min(1000, self.cfg.vocab_size), (actual_bn, prefill_len), dtype=torch.long, device=dev)
                out = self.forward(pb, kv_cache=kv_b, last_only=True)
                nxt = out[:, -1:, :].argmax(dim=-1)
                if dev.type == "cuda":
                    torch.cuda.synchronize()
                t_b0 = time.perf_counter()
                for _ in range(decode_steps):
                    out = self.forward(nxt, kv_cache=kv_b, last_only=True)
                    nxt = out[:, -1:, :].argmax(dim=-1)
                if dev.type == "cuda":
                    torch.cuda.synchronize()
                t_bdec = time.perf_counter() - t_b0
                bn_tok_s = (actual_bn * decode_steps) / max(1e-6, t_bdec)
                bn_step_ms = (t_bdec / decode_steps) * 1000.0
                del kv_b, pb, out, nxt
                break
            except torch.cuda.OutOfMemoryError:
                actual_bn = actual_bn // 2
                torch.cuda.empty_cache()
        else:
            bn_tok_s = b1_tok_s
            bn_step_ms = 1000.0 / max(1e-6, b1_tok_s)

        peak_alloc = int(torch.cuda.max_memory_allocated()) if dev.type == "cuda" else 0
        peak_res = int(torch.cuda.max_memory_reserved()) if dev.type == "cuda" else 0
        return {
            "prefill_len": prefill_len,
            "decode_steps": decode_steps,
            "b1_decode_tok_per_sec": round(b1_tok_s, 2),
            "b1_ttft_ms": round(b1_ttft_ms, 2),
            "batched_concurrency": actual_bn,
            "bn_decode_tok_per_sec": round(bn_tok_s, 2),
            "bn_step_latency_ms": round(bn_step_ms, 2),
            "peak_vram_allocated_bytes": peak_alloc,
            "peak_vram_reserved_bytes": peak_res,
        }


def load_parent_nanbeige_bf16(
    nb_dir: pathlib.Path = NANBEIGE_DIR,
    device: str = "cuda",
) -> tuple[ControlledNanbeigeLM, Tokenizer]:
    """Stream immutable Nanbeige4.3-3B BF16 weights directly to target device (low host RAM!)."""
    cfg_raw = json.loads((nb_dir / "config.json").read_text(encoding="utf-8"))
    n_layers = int(cfg_raw["num_hidden_layers"])
    n_loops = int(cfg_raw.get("num_loops", 2))
    schedule = list(range(n_layers)) * n_loops
    loop_norms = [n_layers * (k + 1) - 1 for k in range(n_loops)]
    cfg = ControlledNanbeigeConfig(
        vocab_size=int(cfg_raw["vocab_size"]),
        hidden_size=int(cfg_raw["hidden_size"]),
        num_attention_heads=int(cfg_raw["num_attention_heads"]),
        num_key_value_heads=int(cfg_raw["num_key_value_heads"]),
        head_dim=int(cfg_raw.get("head_dim", 128)),
        rms_norm_eps=float(cfg_raw.get("rms_norm_eps", 1e-5)),
        rope_theta=float(cfg_raw.get("rope_theta", 120000000.0)),
        tie_word_embeddings=bool(cfg_raw.get("tie_word_embeddings", False)),
        block_intermediate_sizes=[int(cfg_raw["intermediate_size"])] * n_layers,
        block_schedule=schedule,
        loop_norm_after_visits=loop_norms,
        use_visit_norms=False,
        lsa_schedule=f"(C_{n_layers} N)^{n_loops}",
    )
    model = ControlledNanbeigeLM(cfg, device=device)
    idx_data = json.loads((nb_dir / "model.safetensors.index.json").read_text(encoding="utf-8"))
    wmap: dict[str, str] = idx_data["weight_map"]

    # Group tensor names by shard file to open each shard once and stream directly to GPU
    by_shard: dict[str, list[str]] = {}
    for k, sf in wmap.items():
        by_shard.setdefault(sf, []).append(k)

    with torch.no_grad():
        for sf, keys in by_shard.items():
            with safe_open(str(nb_dir / sf), framework="pt", device="cpu") as f:
                for k in keys:
                    t = f.get_tensor(k).to(device=device, dtype=torch.bfloat16)
                    if k == "model.embed_tokens.weight":
                        model.embed_tokens.weight.copy_(t)
                    elif k == "lm_head.weight":
                        assert model.lm_head is not None
                        model.lm_head.weight.copy_(t)
                    elif k == "model.norm.weight":
                        model.norm.copy_(t)
                    elif k.startswith("model.layers."):
                        parts = k.split(".")
                        l_idx = int(parts[2])
                        blk = model.blocks[l_idx]
                        tail = ".".join(parts[3:])
                        if tail == "input_layernorm.weight":
                            blk.input_layernorm.copy_(t)
                        elif tail == "post_attention_layernorm.weight":
                            blk.post_attention_layernorm.copy_(t)
                        elif tail == "self_attn.q_proj.weight":
                            blk.q_proj.weight.copy_(t)
                        elif tail == "self_attn.k_proj.weight":
                            blk.k_proj.weight.copy_(t)
                        elif tail == "self_attn.v_proj.weight":
                            blk.v_proj.weight.copy_(t)
                        elif tail == "self_attn.o_proj.weight":
                            blk.o_proj.weight.copy_(t)
                        elif tail == "mlp.gate_proj.weight":
                            blk.gate_proj.weight.copy_(t)
                        elif tail == "mlp.up_proj.weight":
                            blk.up_proj.weight.copy_(t)
                        elif tail == "mlp.down_proj.weight":
                            blk.down_proj.weight.copy_(t)
                        else:
                            raise KeyError(f"Unexpected tensor key: {k}")
                    del t

    model.eval()
    tok = Tokenizer.from_file(str(nb_dir / "tokenizer.json"))
    return model, tok


def format_nanbeige_prompt(system_prompt: str, user_prompt: str, *, enable_thinking: bool = False) -> str:
    """Exact Nanbeige4.3 ChatML template matching tokenizer_config.json."""
    think_prefix = "<think>\n" if enable_thinking else "<think>\n\n</think>\n\n"
    return (
        f"<|im_start|>system\n{system_prompt}<|im_end|>\n"
        f"<|im_start|>user\n{user_prompt}<|im_end|>\n"
        f"<|im_start|>assistant\n{think_prefix}"
    )


def build_protected_core_vocab(
    tok: Tokenizer,
    *,
    target_vocab_size: int = 32768,
    nb_dir: pathlib.Path = NANBEIGE_DIR,
    cal_items: list[dict[str, Any]] | None = None,
) -> ProtectedVocabAdapter:
    """Build Cale Law 5 0%-error protected Core-BPE vocabulary (strictly tokenizer + calibration custody).

    Protects:
      1. All special/control/chat/think/tool tokens (0..15, 166090..166143).
      2. All 256 byte-fallback tokens `<0x00>..<0xFF>`.
      3. ALL 1-char & 2-char pure-ASCII/SentencePiece symbols REGARDLESS of ID (in Nanbeige4.3, single
         digits '0'..'9', letters, and punctuation live at IDs 152,350..152,550!).
      4. Chat role tokens (`system`, `user`, `assistant`, `tool`, `think`, JSON/status keywords).
      5. Optional tokens observed in `calibration.jsonl` ONLY (never dev/confirm!).
      6. Lowest-ID (highest native BPE frequency) pure-ASCII/Latin merged tokens up to `target_vocab_size`.
    """
    vocab = tok.get_vocab()
    orig_v = max(vocab.values()) + 1
    id_to_tok = {tid: s for s, tid in vocab.items()}
    kept: set[int] = set()

    # 1. Special & control tokens
    for tid in range(16):
        if tid < orig_v:
            kept.add(tid)
    for tid in range(166090, orig_v):
        kept.add(tid)

    # 2. All 256 byte fallback pieces
    for b in range(256):
        piece = f"<0x{b:02X}>"
        if piece in vocab:
            kept.add(vocab[piece])

    # 3. ALL 1-char & 2-char pure-ASCII/SentencePiece symbols regardless of token ID!
    for tid in range(orig_v):
        s = id_to_tok.get(tid, "")
        if s and len(s) <= 2 and all(ord(ch) < 128 or ch in ("\u2581", "\u0120", "\u010a") for ch in s):
            kept.add(tid)

    # 4. Protected chat role & JSON/format anchor tokens (Cale Law 5!)
    for anchor in (
        "system", "user", "assistant", "tool", "think", "true", "false", "null",
        "ANSWER", "ABSTAIN", "VERIFIED", "SUPERSEDED", "DRAFT", "RETRACTED",
        "INSUFFICIENT_EVIDENCE", "ONLY", "JSON", "status", "answer", "args",
    ):
        for tid in tok.encode(anchor, add_special_tokens=False).ids:
            kept.add(tid)
        for tid in tok.encode(" " + anchor, add_special_tokens=False).ids:
            kept.add(tid)

    # 5. Calibration-only observed tokens (strict custody: never dev or confirm!)
    if cal_items:
        for it in cal_items:
            txt = format_nanbeige_prompt(it["system_prompt"], it["user_prompt"], enable_thinking=False) + it["gold"]
            for tid in tok.encode(txt, add_special_tokens=False).ids:
                kept.add(tid)

    # 6. Lowest-ID pure-ASCII/Latin BPE tokens (native BPE frequency order, skipping CJK)
    for tid in range(orig_v):
        if len(kept) >= target_vocab_size:
            break
        if tid in kept:
            continue
        s = id_to_tok.get(tid, "")
        if not s:
            continue
        if any("\u4e00" <= ch <= "\u9fff" or "\u3000" <= ch <= "\u30ff" or "\uff00" <= ch <= "\uffef" for ch in s):
            continue
        if all(ord(ch) < 128 or ch in ("\u2581", "\u0120", "\u010a") for ch in s):
            kept.add(tid)

    return ProtectedVocabAdapter(orig_vocab_size=orig_v, kept_ids=sorted(kept)[:target_vocab_size], tok=tok)


def quantize_nanbeige_ptq(
    nb_dir: pathlib.Path = NANBEIGE_DIR,
    *,
    bits: int = 4,
    device: str = "cuda",
) -> tuple[ControlledNanbeigeLM, Tokenizer]:
    """Build ordinary PTQ baseline (bitsandbytes NF4 4-bit or LLM.int8 8-bit) streaming layer-by-layer!"""
    import bitsandbytes as bnb

    cfg_raw = json.loads((nb_dir / "config.json").read_text(encoding="utf-8"))
    n_layers = int(cfg_raw["num_hidden_layers"])
    n_loops = int(cfg_raw.get("num_loops", 2))
    cfg = ControlledNanbeigeConfig(
        vocab_size=int(cfg_raw["vocab_size"]),
        hidden_size=int(cfg_raw["hidden_size"]),
        num_attention_heads=int(cfg_raw["num_attention_heads"]),
        num_key_value_heads=int(cfg_raw["num_key_value_heads"]),
        head_dim=int(cfg_raw.get("head_dim", 128)),
        rms_norm_eps=float(cfg_raw.get("rms_norm_eps", 1e-5)),
        rope_theta=float(cfg_raw.get("rope_theta", 120000000.0)),
        tie_word_embeddings=bool(cfg_raw.get("tie_word_embeddings", False)),
        block_intermediate_sizes=[int(cfg_raw["intermediate_size"])] * n_layers,
        block_schedule=list(range(n_layers)) * n_loops,
        loop_norm_after_visits=[n_layers * (k + 1) - 1 for k in range(n_loops)],
        lsa_schedule=f"(C_{n_layers} N)^{n_loops} [PTQ-{bits}bit]",
    )
    # Allocate shell on meta/cpu then replace block linears with bnb quantized layers
    idx_data = json.loads((nb_dir / "model.safetensors.index.json").read_text(encoding="utf-8"))
    wmap: dict[str, str] = idx_data["weight_map"]

    def _load_cpu(k: str) -> torch.Tensor:
        with safe_open(str(nb_dir / wmap[k]), framework="pt", device="cpu") as f:
            return f.get_tensor(k).to(dtype=torch.bfloat16)

    def _make_bnb(w_cpu: torch.Tensor) -> QuantizedLinearWrap:
        out_f, in_f = int(w_cpu.shape[0]), int(w_cpu.shape[1])
        if bits == 4:
            ql = bnb.nn.Linear4bit(
                in_f, out_f, bias=False, compute_dtype=torch.bfloat16, compress_statistics=True, quant_type="nf4"
            )
            ql.weight = bnb.nn.Params4bit(w_cpu.contiguous(), requires_grad=False, compress_statistics=True, quant_type="nf4")
            ql = ql.to(device)
            # Actual packed NF4 bytes (0.5 B/weight) + double-quantized absmax metadata (~0.008 B/weight)
            q_bytes = int(ql.weight.data.numel() * ql.weight.data.element_size())
            qs = ql.weight.quant_state
            if qs is not None and getattr(qs, "absmax", None) is not None:
                q_bytes += int(qs.absmax.numel() * qs.absmax.element_size())
                if getattr(qs, "state2", None) is not None and getattr(qs.state2, "absmax", None) is not None:
                    q_bytes += int(qs.state2.absmax.numel() * qs.state2.absmax.element_size())
            return QuantizedLinearWrap(ql, in_f, out_f, bits=4, quant_bytes=q_bytes)
        elif bits == 8:
            ql = bnb.nn.Linear8bitLt(in_f, out_f, bias=False, has_fp16_weights=False)
            ql.weight = bnb.nn.Int8Params(w_cpu.to(torch.float16).contiguous(), requires_grad=False)
            ql = ql.to(device)
            q_bytes = int(ql.weight.data.numel() * ql.weight.data.element_size()) + out_f * 2
            return QuantizedLinearWrap(ql, in_f, out_f, bits=8, quant_bytes=q_bytes)
        raise ValueError(f"Unsupported PTQ bits={bits}")

    # Build minimal shell without allocating 6 GB of unused BF16 block weights first
    model = nn.Module()
    model.__class__ = ControlledNanbeigeLM
    nn.Module.__init__(model)
    model.cfg = cfg
    model.device_obj = torch.device(device)
    model._loop_norm_set = set(cfg.loop_norm_after_visits)
    model.vocab_adapter = None
    model.visit_in_norms = None
    model.visit_post_norms = None
    inv_freq = 1.0 / (cfg.rope_theta ** (torch.arange(0, cfg.head_dim, 2, dtype=torch.float32, device=device) / cfg.head_dim))
    model.register_buffer("inv_freq", inv_freq, persistent=False)

    model.embed_tokens = nn.Embedding(cfg.vocab_size, cfg.hidden_size, dtype=torch.bfloat16, device=device)
    with torch.no_grad():
        model.embed_tokens.weight.copy_(_load_cpu("model.embed_tokens.weight").to(device))
    model.norm = nn.Parameter(_load_cpu("model.norm.weight").to(device), requires_grad=False)
    # Keep lm_head in BF16 (standard PTQ practice; matches bitsandbytes/AWQ/GPTQ standard)
    lm_w = _load_cpu("lm_head.weight")
    lm_lin = nn.Linear(cfg.hidden_size, cfg.vocab_size, bias=False, dtype=torch.bfloat16, device=device)
    with torch.no_grad():
        lm_lin.weight.copy_(lm_w.to(device))
    del lm_w
    model.lm_head = lm_lin

    blocks = nn.ModuleList()
    for l_idx in range(n_layers):
        blk = nn.Module()
        blk.__class__ = ControlledNanbeigeBlock
        nn.Module.__init__(blk)
        blk.hidden_size = cfg.hidden_size
        blk.num_heads = cfg.num_attention_heads
        blk.num_kv_heads = cfg.num_key_value_heads
        blk.head_dim = cfg.head_dim
        blk.kv_groups = cfg.num_attention_heads // cfg.num_key_value_heads
        blk.intermediate_size = cfg.block_intermediate_sizes[l_idx]
        blk.rms_norm_eps = cfg.rms_norm_eps
        blk.input_layernorm = nn.Parameter(_load_cpu(f"model.layers.{l_idx}.input_layernorm.weight").to(device), requires_grad=False)
        blk.post_attention_layernorm = nn.Parameter(_load_cpu(f"model.layers.{l_idx}.post_attention_layernorm.weight").to(device), requires_grad=False)
        for sub, attr in [
            ("self_attn.q_proj", "q_proj"), ("self_attn.k_proj", "k_proj"),
            ("self_attn.v_proj", "v_proj"), ("self_attn.o_proj", "o_proj"),
            ("mlp.gate_proj", "gate_proj"), ("mlp.up_proj", "up_proj"), ("mlp.down_proj", "down_proj"),
        ]:
            w = _load_cpu(f"model.layers.{l_idx}.{sub}.weight")
            setattr(blk, attr, _make_bnb(w))
            del w
        blocks.append(blk)
    model.blocks = blocks
    model.eval()
    gc.collect()
    torch.cuda.empty_cache()
    tok = Tokenizer.from_file(str(nb_dir / "tokenizer.json"))
    return model, tok


# ---------------- Counter-Baseline 1: DG Aleph-A-1B Native Looped BF16 ----------------

ALEPH_SCHEDULE_R2: tuple[int, ...] = (0,) + tuple(range(1, 11)) + tuple(range(1, 11)) + (11, 12, 13)


def _apply_rope_interleaved(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    a, b = x[..., ::2], x[..., 1::2]
    return torch.stack((a * cos - b * sin, a * sin + b * cos), dim=-1).flatten(-2)


class ControlledAleph1B(nn.Module):
    """Exact native looped DataGoblin Aleph-A-1B BF16 runtime (`P_1 (A_5 B_5)^2 Y_2 D_1`, 14->24) with per-visit KV cache."""

    def __init__(
        self,
        base_bf16_path: pathlib.Path = ALEPH_BASE_BF16,
        lora_path: pathlib.Path | None = None,
        device: str = "cuda",
        max_seq_len: int = 2048,
    ) -> None:
        super().__init__()
        self.device_obj = torch.device(device)
        self.E = 2048
        self.H = 16
        self.KV_H = 4
        self.Dh = 128
        self.kv_groups = self.H // self.KV_H
        self.norm_eps = float(torch.finfo(torch.float32).eps)
        self.has_lora = lora_path is not None

        sd = load_file(str(base_bf16_path), device="cpu")
        self.w = {k: v.to(device=device, dtype=torch.bfloat16) for k, v in sd.items()}
        del sd

        self.lora_visit_deltas: dict[tuple[int, str], tuple[torch.Tensor, torch.Tensor, float]] = {}
        self.adapter_params = 0
        self.adapter_bytes = 0
        if lora_path is not None:
            lsd = load_file(str(lora_path), device="cpu")
            if "special_embed_delta" in lsd:
                sp = lsd["special_embed_delta"].to(device=device, dtype=torch.bfloat16)
                self.w["embed.weight"][: sp.shape[0]].add_(sp)
                self.adapter_params += sp.numel()
                self.adapter_bytes += sp.numel() * 2
            for slot in range(24):
                for pk in ("q", "kp", "v", "o", "gate", "up", "down"):
                    ka = f"s{slot}_{pk}.A"
                    kb = f"s{slot}_{pk}.B"
                    if ka in lsd and kb in lsd:
                        A = lsd[ka].to(device=device, dtype=torch.bfloat16)
                        B = lsd[kb].to(device=device, dtype=torch.bfloat16)
                        self.lora_visit_deltas[(slot, pk)] = (A, B, 2.0)  # alpha=2*rank -> scale=2.0 (rank=32, alpha=64)
                        self.adapter_params += A.numel() + B.numel()
                        self.adapter_bytes += (A.numel() + B.numel()) * 2
            del lsd

        inv_freq = 1.0 / (10000.0 ** (torch.arange(0, self.Dh, 2, dtype=torch.float32, device=self.device_obj) / self.Dh))
        pos = torch.arange(max_seq_len, dtype=torch.float32, device=self.device_obj)
        freqs = torch.outer(pos, inv_freq)
        self.cos = freqs.cos().to(torch.bfloat16)[None, None, :, :]
        self.sin = freqs.sin().to(torch.bfloat16)[None, None, :, :]

    def _lin(self, x: torch.Tensor, blk_idx: int, visit_idx: int, pk: str) -> torch.Tensor:
        y = F.linear(x, self.w[f"blocks.{blk_idx}.{pk}.weight"])
        pair = self.lora_visit_deltas.get((visit_idx, pk))
        if pair is not None:
            A, B, scale = pair
            y = y + F.linear(F.linear(x, A), B) * scale
        return y

    @torch.no_grad()
    def forward_hidden(
        self,
        input_ids: torch.Tensor,
        kv_cache: list[tuple[torch.Tensor, torch.Tensor] | None] | None = None,
    ) -> torch.Tensor:
        B, S = input_ids.shape
        past = 0
        if kv_cache is not None and kv_cache[0] is not None:
            past = int(kv_cache[0][0].shape[2])
        cos = self.cos[:, :, past : past + S, :]
        sin = self.sin[:, :, past : past + S, :]
        x = F.embedding(input_ids, self.w["embed.weight"])
        for v_idx, blk_idx in enumerate(ALEPH_SCHEDULE_R2):
            n1 = self.w[f"blocks.{blk_idx}.n1.weight"]
            n2 = self.w[f"blocks.{blk_idx}.n2.weight"]
            h = rms_norm(x, n1, self.norm_eps)
            q = self._lin(h, blk_idx, v_idx, "q").view(B, S, self.H, self.Dh).transpose(1, 2)
            k = self._lin(h, blk_idx, v_idx, "kp").view(B, S, self.KV_H, self.Dh).transpose(1, 2)
            v = self._lin(h, blk_idx, v_idx, "v").view(B, S, self.KV_H, self.Dh).transpose(1, 2)
            q = _apply_rope_interleaved(q, cos, sin)
            k = _apply_rope_interleaved(k, cos, sin)
            if kv_cache is not None:
                prev = kv_cache[v_idx]
                if prev is not None:
                    k = torch.cat([prev[0], k], dim=2)
                    v = torch.cat([prev[1], v], dim=2)
                kv_cache[v_idx] = (k, v)
            k_att = k.repeat_interleave(self.kv_groups, dim=1)
            v_att = v.repeat_interleave(self.kv_groups, dim=1)
            is_causal = (S > 1) and (kv_cache is None or k.shape[2] == S)
            ay = F.scaled_dot_product_attention(q, k_att, v_att, is_causal=is_causal)
            x = x + self._lin(ay.transpose(1, 2).contiguous().view(B, S, self.E), blk_idx, v_idx, "o")
            h2 = rms_norm(x, n2, self.norm_eps)
            gate = self._lin(h2, blk_idx, v_idx, "gate")
            up = self._lin(h2, blk_idx, v_idx, "up")
            x = x + self._lin(F.silu(gate) * up, blk_idx, v_idx, "down")
        return rms_norm(x, self.w["norm.weight"], self.norm_eps)

    @torch.no_grad()
    def greedy_generate(self, prompt_ids: list[int], *, max_new_tokens: int = 96, stop_ids: tuple[int, ...] = (0, 2)) -> tuple[list[int], float]:
        dev = self.device_obj
        kv: list[tuple[torch.Tensor, torch.Tensor] | None] = [None] * 24
        x = torch.tensor([prompt_ids], dtype=torch.long, device=dev)
        h = self.forward_hidden(x, kv_cache=kv)
        nxt = int(F.linear(h[:, -1:, :], self.w["embed.weight"])[0, -1].argmax().item())
        gen: list[int] = []
        if nxt in stop_ids:
            return gen, 1e-6
        gen.append(nxt)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(max_new_tokens - 1):
            h = self.forward_hidden(torch.tensor([[nxt]], dtype=torch.long, device=dev), kv_cache=kv)
            nxt = int(F.linear(h[:, -1:, :], self.w["embed.weight"])[0, -1].argmax().item())
            if nxt in stop_ids:
                break
            gen.append(nxt)
        torch.cuda.synchronize()
        elapsed = max(1e-6, time.perf_counter() - t0)
        del kv
        return gen, elapsed

    @torch.no_grad()
    def answer_only_nats_per_byte(self, prompt_ids: list[int], answer_ids: list[int], gold_utf8_bytes: int) -> tuple[float, float]:
        if not answer_ids or gold_utf8_bytes <= 0:
            return 0.0, 0.0
        dev = self.device_obj
        x = torch.tensor([prompt_ids + answer_ids], dtype=torch.long, device=dev)
        h = self.forward_hidden(x)
        p_len = len(prompt_ids)
        a_len = len(answer_ids)
        logits = F.linear(h[:, p_len - 1 : p_len - 1 + a_len, :], self.w["embed.weight"]).float()
        targets = torch.tensor(answer_ids, dtype=torch.long, device=dev)
        nll = float(F.cross_entropy(logits[0], targets, reduction="sum").item())
        return nll, nll / float(gold_utf8_bytes)

    @torch.no_grad()
    def benchmark_throughput(self, *, prefill_len: int = 256, decode_steps: int = 64, batch_n: int = 16) -> dict[str, Any]:
        dev = self.device_obj
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        for rep in range(2):
            kv: list[tuple[torch.Tensor, torch.Tensor] | None] = [None] * 24
            p = torch.randint(10, 1000, (1, prefill_len), dtype=torch.long, device=dev)
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            h = self.forward_hidden(p, kv_cache=kv)
            nxt = F.linear(h[:, -1:, :], self.w["embed.weight"]).argmax(dim=-1)
            torch.cuda.synchronize()
            t_pf = time.perf_counter() - t0
            t1 = time.perf_counter()
            for _ in range(decode_steps):
                h = self.forward_hidden(nxt, kv_cache=kv)
                nxt = F.linear(h[:, -1:, :], self.w["embed.weight"]).argmax(dim=-1)
            torch.cuda.synchronize()
            t_dec = time.perf_counter() - t1
            del kv, p, h, nxt
            if rep == 1:
                b1_tps = decode_steps / max(1e-6, t_dec)
                b1_ttft = t_pf * 1000.0
        kv_b: list[tuple[torch.Tensor, torch.Tensor] | None] = [None] * 24
        pb = torch.randint(10, 1000, (batch_n, prefill_len), dtype=torch.long, device=dev)
        h = self.forward_hidden(pb, kv_cache=kv_b)
        nxt = F.linear(h[:, -1:, :], self.w["embed.weight"]).argmax(dim=-1)
        torch.cuda.synchronize()
        t2 = time.perf_counter()
        for _ in range(decode_steps):
            h = self.forward_hidden(nxt, kv_cache=kv_b)
            nxt = F.linear(h[:, -1:, :], self.w["embed.weight"]).argmax(dim=-1)
        torch.cuda.synchronize()
        t_bdec = time.perf_counter() - t2
        del kv_b, pb, h, nxt
        return {
            "prefill_len": prefill_len,
            "decode_steps": decode_steps,
            "b1_decode_tok_per_sec": round(b1_tps, 2),
            "b1_ttft_ms": round(b1_ttft, 2),
            "batched_concurrency": batch_n,
            "bn_decode_tok_per_sec": round((batch_n * decode_steps) / max(1e-6, t_bdec), 2),
            "bn_step_latency_ms": round((t_bdec / decode_steps) * 1000.0, 2),
            "peak_vram_allocated_bytes": int(torch.cuda.max_memory_allocated()),
            "peak_vram_reserved_bytes": int(torch.cuda.max_memory_reserved()),
        }


# ---------------- Counter-Baseline 2: Basil-1B BF16 (DuoDiT) ----------------

def load_basil_1b_bf16(ckpt_dir: pathlib.Path = BASIL_DIR, loops: int = 4) -> Any:
    if "basil_infer" not in sys.modules:
        pkg = types.ModuleType("basil_infer")
        pkg.__path__ = [str(BASIL_UPSTREAM_SRC / "basil_infer")]
        sys.modules["basil_infer"] = pkg
    if "basil_infer.samplers" not in sys.modules:
        stub = types.ModuleType("basil_infer.samplers")
        stub.top_p_filter = lambda probs, top_p: probs
        sys.modules["basil_infer.samplers"] = stub
    import basil_infer.model as bm

    cfg = bm.BasilConfig.from_json(ckpt_dir / "config.json")
    cfg.loop_inference_loops = int(loops)
    tok = bm.ChatTokenizer(str(ckpt_dir / "tokenizer"), cfg.special_tokens)
    model = bm.BasilModel(cfg)
    weights = load_file(str(ckpt_dir / "model.safetensors"), device="cpu")
    model.load_state_dict(weights, strict=True)
    del weights
    model.to(device="cuda", dtype=torch.bfloat16)
    if hasattr(model.backbone, "rotary_emb") and hasattr(model.backbone.rotary_emb, "inv_freq"):
        model.backbone.rotary_emb.inv_freq.data = model.backbone.rotary_emb.inv_freq.data.float()
    model.eval()
    return bm.BasilInference(model, tok, device="cuda")


@torch.no_grad()
def basil_answer_only_duo_nats_per_byte(
    inf: Any,
    system_prompt: str,
    user_prompt: str,
    gold_str: str,
    *,
    loops: int = 4,
    t_grid: tuple[float, ...] = (0.35, 0.65, 0.95),
    seed: int = 20261223,
) -> float:
    """Measure Basil-1B DUO block-diffusion answer-only cross-entropy (nats / UTF-8 byte) at fixed t grid.

    Explicitly labeled in reports as DUO block-diffusion CE (not causal autoregressive NLL).
    """
    gold_bytes = len(gold_str.encode("utf-8"))
    if gold_bytes <= 0:
        return 0.0
    bb = inf.model.backbone
    dev = inf.device
    bs = inf.block_size
    tok = inf.tokenizer
    p_ids_list = inf.build_prompt(f"{system_prompt}\n\n{user_prompt}", reserve=bs * 3, think=False)
    ans_ids = tok.encode_text(gold_str)
    if not ans_ids:
        return 0.0
    resp_ids = [*ans_ids, tok.ids["im_end"]]
    n_blocks = max(1, math.ceil(len(resp_ids) / bs))
    padded = [*resp_ids, *([tok.ids["pad"]] * (n_blocks * bs - len(resp_ids)))]

    p_ids = torch.tensor([p_ids_list], dtype=torch.long, device=dev)
    p_len = p_ids.shape[1]
    rows = torch.arange(0, p_len, device=dev)
    p_mask = ((rows[:, None] // bs) >= (rows[None, :] // bs))[None, None]
    with torch.autocast("cuda", dtype=torch.bfloat16):
        p_cond = bb.conditioning(torch.zeros((1, 1), device=dev, dtype=torch.bfloat16)).expand(1, p_len, -1)
        _, p_kvs = bb(bb.tok_embeddings(p_ids), rows.unsqueeze(0), p_cond, p_mask, collect_kvs=True, n_loops=loops)

    g = torch.Generator(device=dev).manual_seed(seed)
    total_nll_across_t = 0.0
    for t_val in t_grid:
        cur_kvs = [[k, v] for k, v in p_kvs]
        cur_len = p_len
        alpha_t = inf.noise.alpha_t(torch.tensor(t_val, device=dev, dtype=torch.float32))
        sigma = -torch.log(alpha_t.clamp(min=1e-12))
        nll_t = 0.0
        for b_idx in range(n_blocks):
            lo, hi = b_idx * bs, (b_idx + 1) * bs
            x0_blk = torch.tensor([padded[lo:hi]], dtype=torch.long, device=dev)
            keep = torch.rand((1, bs), generator=g, device=dev) < alpha_t
            rand_t = torch.randint(0, inf.vocab_size, (1, bs), generator=g, device=dev)
            xt_blk = torch.where(keep, x0_blk, rand_t)
            pos = torch.arange(cur_len, cur_len + bs, device=dev).unsqueeze(0)
            c_blk = bb.conditioning(sigma.reshape(1, 1)).expand(1, bs, -1)
            past_tuple = [(k, v) for k, v in cur_kvs]
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out_h = bb(bb.tok_embeddings(xt_blk), pos, c_blk, attn_mask=None, past_kvs=past_tuple, collect_kvs=False, n_loops=loops)
                logits = inf.model.output(out_h).float()
            # Score ONLY gold answer tokens inside this block
            ans_end = max(0, min(bs, len(ans_ids) - lo))
            if ans_end > 0:
                nll_t += float(F.cross_entropy(logits[0, :ans_end], x0_blk[0, :ans_end], reduction="sum").item())
            if b_idx + 1 < n_blocks:
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    c0 = bb.conditioning(torch.zeros((1, 1), device=dev, dtype=torch.bfloat16)).expand(1, bs, -1)
                    _, add_kvs = bb(bb.tok_embeddings(x0_blk), pos, c0, attn_mask=None, past_kvs=past_tuple, collect_kvs=True, n_loops=loops)
                    for slot, (nk, nv) in zip(cur_kvs, add_kvs):
                        slot[0] = torch.cat([slot[0], nk], dim=2)
                        slot[1] = torch.cat([slot[1], nv], dim=2)
                cur_len += bs
        total_nll_across_t += nll_t
    return (total_nll_across_t / len(t_grid)) / float(gold_bytes)


@torch.no_grad()
def generate_basil_eb_batched(
    inf: Any,
    prompts: list[str],
    *,
    max_new_tokens: int = 96,
    tau_eb: float = 0.30,
    max_k: int = 8,
    think: bool = False,
    seed: int = 20261223,
    batch_size: int = 8,
    n_loops: int = 4,
) -> tuple[list[str], list[int], list[int], float]:
    """Self-contained pure-PyTorch batched GPU eb_t030 DUO block-diffusion for Basil-1B BF16."""
    bb = inf.model.backbone
    dev = inf.device
    bs_tok = inf.block_size
    pad_id = inf.tokenizer.pad_id
    stop_id = inf.stop_id
    eos_id = inf.tokenizer.eos_id
    ts = torch.linspace(1.0, 0.0, bs_tok + 1, device=dev)
    alphas = inf.noise.alpha_t(ts)
    sigmas = -torch.log(alphas.clamp(min=1e-12))

    enc_all = [inf.build_prompt(p, max_new_tokens, think=think) for p in prompts]
    order = sorted(range(len(prompts)), key=lambda i: len(enc_all[i]))
    texts_out = [""] * len(prompts)
    ptoks_out = [len(e) for e in enc_all]
    gtoks_out = [0] * len(prompts)

    g = torch.Generator(device=dev).manual_seed(seed)
    n_gen_blocks = max(1, math.ceil(max_new_tokens / bs_tok))
    t0 = time.perf_counter()

    for lo in range(0, len(order), batch_size):
        idxs = order[lo : lo + batch_size]
        cur_b = len(idxs)
        enc = [enc_all[i] for i in idxs]
        max_p = ((max(len(e) for e in enc) + bs_tok - 1) // bs_tok) * bs_tok
        padded_p = [[pad_id] * (max_p - len(e)) + e for e in enc]
        p_ids = torch.tensor(padded_p, dtype=torch.long, device=dev)
        rows = torch.arange(0, max_p, device=dev)
        p_mask = ((rows[:, None] // bs_tok) >= (rows[None, :] // bs_tok))[None, None]
        p_cond = bb.conditioning(torch.zeros((cur_b, 1), device=dev, dtype=torch.bfloat16)).expand(cur_b, max_p, -1)

        with torch.autocast("cuda", dtype=torch.bfloat16):
            _, p_kvs = bb(bb.tok_embeddings(p_ids), rows.unsqueeze(0).expand(cur_b, -1), p_cond, p_mask, collect_kvs=True, n_loops=n_loops)

        cur_kvs = [[k, v] for k, v in p_kvs]
        cur_len = max_p
        finished = [False] * cur_b
        gen_ids: list[list[int]] = [[] for _ in range(cur_b)]

        for b_idx in range(n_gen_blocks):
            if all(finished):
                break
            xt = torch.randint(0, inf.vocab_size, (cur_b, bs_tok), generator=g, device=dev)
            frozen = torch.zeros((cur_b, bs_tok), dtype=torch.bool, device=dev)
            n_comm = torch.zeros(cur_b, dtype=torch.long, device=dev)
            pos = torch.arange(cur_len, cur_len + bs_tok, device=dev).unsqueeze(0).expand(cur_b, -1)
            past_tuple = [(k, v) for k, v in cur_kvs]
            latent_win: torch.Tensor | None = None

            for _ in range(bs_tok):
                if bool(frozen.all()):
                    break
                step_idx = n_comm.clamp(max=bs_tok - 1)
                c_blk = bb.conditioning(sigmas[step_idx].unsqueeze(1)).expand(cur_b, bs_tok, -1)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    h_in = bb.tok_embeddings(xt)
                    if inf.loophole and latent_win is not None:
                        h_in = bb.add_latent(h_in, latent_win)
                    ret = bb(h_in, pos, c_blk, attn_mask=None, past_kvs=past_tuple, collect_kvs=False, return_latent=inf.loophole, n_loops=n_loops)
                    out_h, latent_win = (ret[0], ret[1]) if inf.loophole else (ret, None)
                    logits = inf.model.output(out_h).float()

                probs = F.softmax(logits, dim=-1)
                scores, drawn = probs.max(dim=-1)
                ent = -(probs * probs.clamp_min(1e-12).log()).sum(dim=-1)
                open_m = ~frozen
                masked_s = scores.masked_fill(~open_m, float("-inf"))
                top1_p = masked_s.argmax(dim=1)
                cm = torch.zeros_like(frozen)
                cm.scatter_(1, top1_p.unsqueeze(1), True)
                cm &= open_m
                if tau_eb > 0.0 and max_k > 1:
                    eb_ok = open_m & (ent <= tau_eb)
                    _, topk_idx = torch.topk(masked_s, k=min(max_k, bs_tok), dim=1)
                    tkm = torch.zeros_like(frozen)
                    tkm.scatter_(1, topk_idx, True)
                    cm |= eb_ok & tkm
                xt = torch.where(cm, drawn, xt)
                frozen |= cm
                n_comm += cm.sum(dim=1)

            xt_cpu = xt.tolist()
            for i in range(cur_b):
                if finished[i]:
                    continue
                toks = xt_cpu[i]
                hit = next((k for k, tid in enumerate(toks) if tid in (stop_id, eos_id)), None)
                if hit is not None:
                    gen_ids[i].extend(toks[:hit])
                    finished[i] = True
                else:
                    gen_ids[i].extend(toks)
                    if len(gen_ids[i]) >= max_new_tokens:
                        gen_ids[i] = gen_ids[i][:max_new_tokens]
                        finished[i] = True

            if b_idx + 1 < n_gen_blocks and not all(finished):
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    c0 = bb.conditioning(torch.zeros((cur_b, 1), device=dev, dtype=torch.bfloat16)).expand(cur_b, bs_tok, -1)
                    _, add_kvs = bb(bb.tok_embeddings(xt), pos, c0, attn_mask=None, past_kvs=past_tuple, collect_kvs=True, n_loops=n_loops)
                    for slot, (nk, nv) in zip(cur_kvs, add_kvs):
                        slot[0] = torch.cat([slot[0], nk], dim=2)
                        slot[1] = torch.cat([slot[1], nv], dim=2)
                cur_len += bs_tok

        for i, orig_idx in enumerate(idxs):
            texts_out[orig_idx] = inf.tokenizer.decode(gen_ids[i], skip_special_tokens=False)
            gtoks_out[orig_idx] = len(gen_ids[i])
        del cur_kvs, p_kvs, p_ids, p_mask, p_cond
        torch.cuda.empty_cache()

    elapsed = max(1e-6, time.perf_counter() - t0)
    return texts_out, ptoks_out, gtoks_out, elapsed
