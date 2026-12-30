"""Controlled PyTorch CUDA BF16/NF4 runtime for CompactificationBench 2.1 Live Panel.

Supports all immutable local checkpoints with clean axis isolation:
  - Nanbeige4.3-3B: BF16 44v `(C_22 N)^2`, NF4 44v `(C_22 N)^2`, BF16 22v `(C_22 N)^1` (Recurrence)
  - Basil-1B (DuoDiT): BF16 29v `P_2(C_5)^4 D_7`, BF16 19v `P_2(C_5)^2 D_7` (Recurrence)
  - DG Aleph-A-1B: Base BF16 24v, Post-v1 BF16 24v, Stage2 BF16 24v, Stage2 NF4 24v (Quantization),
    Stage2 BF16 14v `P_1 A_5 B_5 Y_2 D_1` (Recurrence)
  - Workspace isolation (`workspace_compact` vs `workspace_full`) on identical roots
  - Read-only internal trace capture (`confidence_margin` + `trace_signal`, WRITES_ENABLED=False)

All local checkpoint directories resolve via environment variables with portable placeholders.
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
from dataclasses import dataclass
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
ALEPH_POST_V1_LORA = pathlib.Path(
    os.environ.get(
        "NC01_ALEPH_POST_LORA",
        str(_ALEPH_ROOT / "posttrain_pilot" / "aleph_s104_posttrain_v1_lora.safetensors"),
    )
)
ALEPH_STAGE2_LORA = pathlib.Path(
    os.environ.get(
        "NC01_ALEPH_STAGE2_LORA",
        str(
            _ALEPH_ROOT
            / "stage1_v3_tpu"
            / "stage2_out"
            / "stage2_on_s1v3_armA_anchor20_inky_tool3_final_adapter.safetensors"
        ),
    )
)
ALEPH_BASE_TOK = pathlib.Path(
    os.environ.get("NC01_ALEPH_BASE_TOK", str(_ALEPH_ROOT / "aleph_a_1b_s104_llama24_hf" / "tokenizer.json"))
)
ALEPH_POST_TOK = pathlib.Path(
    os.environ.get("NC01_ALEPH_POST_TOK", str(_ALEPH_ROOT / "npu_tokenizer_chatml" / "tokenizer.json"))
)


def hard_reset_gpu() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()


def rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    xf = x.float()
    return (xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)).to(x.dtype) * weight


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    h = x.shape[-1] // 2
    return torch.cat((-x[..., h:], x[..., :h]), dim=-1)


def apply_rope_halfsplit(
    q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    return (q * cos) + (rotate_half(q) * sin), (k * cos) + (rotate_half(k) * sin)


def _apply_rope_interleaved(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    a, b = x[..., ::2], x[..., 1::2]
    return torch.stack((a * cos - b * sin, a * sin + b * cos), dim=-1).flatten(-2)


def encode_prompt_and_answer(tok: Tokenizer, prompt_str: str, answer_str: str) -> tuple[list[int], list[int]]:
    """Boundary-consistent tokenization avoiding SentencePiece standalone prefix-space drift."""
    p_ids = tok.encode(prompt_str, add_special_tokens=False).ids
    full_ids = tok.encode(prompt_str + answer_str, add_special_tokens=False).ids
    k = 0
    lim = min(len(p_ids), len(full_ids))
    while k < lim and p_ids[k] == full_ids[k]:
        k += 1
    if k == len(p_ids) and len(full_ids) > len(p_ids):
        return p_ids, full_ids[len(p_ids) :]
    if k >= max(1, len(p_ids) - 2) and len(full_ids) > k:
        return full_ids[:k], full_ids[k:]
    return p_ids, tok.encode(answer_str, add_special_tokens=False).ids


def format_nanbeige_prompt(system_prompt: str, user_prompt: str) -> str:
    return (
        "<|im_start|>system\n"
        f"{system_prompt}<|im_end|>\n"
        "<|im_start|>user\n"
        f"{user_prompt}<|im_end|>\n"
        "<|im_start|>assistant\n<think>\n\n</think>\n\n"
    )


class QuantizedLinearWrap(nn.Module):
    def __init__(self, bnb_mod: nn.Module, in_f: int, out_f: int, bits: int, quant_bytes: int) -> None:
        super().__init__()
        self.bnb = bnb_mod
        self.in_features = in_f
        self.out_features = out_f
        self.bits = bits
        self.quant_bytes = quant_bytes

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.bnb(x)


def _make_bnb_nf4(w_bf16_cpu: torch.Tensor, device: str = "cuda") -> QuantizedLinearWrap:
    import bitsandbytes as bnb

    out_f, in_f = w_bf16_cpu.shape
    ql = bnb.nn.Linear4bit(
        in_f,
        out_f,
        bias=False,
        compute_dtype=torch.bfloat16,
        compress_statistics=True,
        quant_type="nf4",
    )
    ql.weight = bnb.nn.Params4bit(
        w_bf16_cpu.contiguous(),
        requires_grad=False,
        compress_statistics=True,
        quant_type="nf4",
    )
    ql = ql.to(device)
    q_bytes = int(ql.weight.data.numel() * ql.weight.data.element_size())
    qs = getattr(ql.weight, "quant_state", None)
    if qs is not None and getattr(qs, "absmax", None) is not None:
        q_bytes += int(qs.absmax.numel() * qs.absmax.element_size())
    return QuantizedLinearWrap(ql, in_f, out_f, bits=4, quant_bytes=q_bytes)


# ---------------------------------------------------------------------------
# Nanbeige4.3-3B Controlled Runtime (BF16 44v, NF4 44v, BF16 22v Loop1)
# ---------------------------------------------------------------------------


@dataclass
class NB43Config:
    vocab_size: int = 166144
    hidden_size: int = 3072
    num_attention_heads: int = 48
    num_key_value_heads: int = 8
    head_dim: int = 128
    intermediate_size: int = 10752
    num_physical_layers: int = 22
    num_loops: int = 2
    rope_theta: float = 120_000_000.0
    rms_norm_eps: float = 1e-5
    quant_bits: int = 16


class NB43Block(nn.Module):
    def __init__(self, cfg: NB43Config) -> None:
        super().__init__()
        self.H = cfg.num_attention_heads
        self.KV_H = cfg.num_key_value_heads
        self.Dh = cfg.head_dim
        self.E = cfg.hidden_size
        self.kv_groups = self.H // self.KV_H
        self.eps = cfg.rms_norm_eps
        self.input_layernorm = nn.Parameter(torch.empty(0), requires_grad=False)
        self.post_attention_layernorm = nn.Parameter(torch.empty(0), requires_grad=False)
        self.q_proj: nn.Module
        self.k_proj: nn.Module
        self.v_proj: nn.Module
        self.o_proj: nn.Module
        self.gate_proj: nn.Module
        self.up_proj: nn.Module
        self.down_proj: nn.Module

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        kv_cache: list[tuple[torch.Tensor, torch.Tensor] | None] | None,
        v_idx: int,
    ) -> torch.Tensor:
        bs, seq, _ = x.shape
        h = rms_norm(x, self.input_layernorm, self.eps)
        q = self.q_proj(h).view(bs, seq, self.H, self.Dh).transpose(1, 2)
        k = self.k_proj(h).view(bs, seq, self.KV_H, self.Dh).transpose(1, 2)
        v = self.v_proj(h).view(bs, seq, self.KV_H, self.Dh).transpose(1, 2)
        q, k = apply_rope_halfsplit(q, k, cos, sin)
        if kv_cache is not None:
            prev = kv_cache[v_idx]
            if prev is not None:
                k = torch.cat([prev[0], k], dim=2)
                v = torch.cat([prev[1], v], dim=2)
            kv_cache[v_idx] = (k, v)
        k_att = k.repeat_interleave(self.kv_groups, dim=1)
        v_att = v.repeat_interleave(self.kv_groups, dim=1)
        is_causal = (seq > 1) and (kv_cache is None or k.shape[2] == seq)
        ay = F.scaled_dot_product_attention(q, k_att, v_att, is_causal=is_causal)
        x = x + self.o_proj(ay.transpose(1, 2).contiguous().view(bs, seq, self.H * self.Dh))
        h2 = rms_norm(x, self.post_attention_layernorm, self.eps)
        x = x + self.down_proj(F.silu(self.gate_proj(h2)) * self.up_proj(h2))
        return x


class ControlledNB43(nn.Module):
    def __init__(self, nb_dir: pathlib.Path, *, num_loops: int = 2, quant_nf4: bool = False, device: str = "cuda") -> None:
        super().__init__()
        raw_cfg = json.loads((nb_dir / "config.json").read_text(encoding="utf-8"))
        self.cfg = NB43Config(
            vocab_size=int(raw_cfg["vocab_size"]),
            hidden_size=int(raw_cfg["hidden_size"]),
            num_attention_heads=int(raw_cfg["num_attention_heads"]),
            num_key_value_heads=int(raw_cfg["num_key_value_heads"]),
            head_dim=int(raw_cfg.get("head_dim", 128)),
            intermediate_size=int(raw_cfg["intermediate_size"]),
            num_physical_layers=int(raw_cfg["num_hidden_layers"]),
            num_loops=int(num_loops),
            rope_theta=float(raw_cfg.get("rope_theta", 120_000_000.0)),
            rms_norm_eps=float(raw_cfg.get("rms_norm_eps", 1e-5)),
            quant_bits=4 if quant_nf4 else 16,
        )
        self.device_obj = torch.device(device)
        self.block_schedule = list(range(self.cfg.num_physical_layers)) * self.cfg.num_loops
        self.loop_norm_visits = {(k + 1) * self.cfg.num_physical_layers - 1 for k in range(self.cfg.num_loops)}
        self.mid_trace_visit = max(0, len(self.block_schedule) // 2 - 1)

        inv_freq = 1.0 / (
            self.cfg.rope_theta
            ** (torch.arange(0, self.cfg.head_dim, 2, dtype=torch.float32, device=device) / self.cfg.head_dim)
        )
        self.register_buffer("inv_freq", inv_freq, persistent=False)

        idx_data = json.loads((nb_dir / "model.safetensors.index.json").read_text(encoding="utf-8"))
        wmap = idx_data["weight_map"]
        # Load shards cleanly one at a time via CPU to avoid safetensors CUDA mmap bug
        by_shard: dict[str, list[str]] = {}
        for k, sf in wmap.items():
            by_shard.setdefault(sf, []).append(k)
        cache_cpu: dict[str, torch.Tensor] = {}
        for sf, ks in by_shard.items():
            with safe_open(str(nb_dir / sf), framework="pt", device="cpu") as f:
                for k in ks:
                    cache_cpu[k] = f.get_tensor(k).to(dtype=torch.bfloat16)

        self.embed_tokens = nn.Embedding(self.cfg.vocab_size, self.cfg.hidden_size, dtype=torch.bfloat16, device=device)
        with torch.no_grad():
            self.embed_tokens.weight.copy_(cache_cpu.pop("model.embed_tokens.weight").to(device))
        self.norm = nn.Parameter(cache_cpu.pop("model.norm.weight").to(device), requires_grad=False)
        lm_w = cache_cpu.pop("lm_head.weight")
        self.lm_head = nn.Linear(self.cfg.hidden_size, self.cfg.vocab_size, bias=False, dtype=torch.bfloat16, device=device)
        with torch.no_grad():
            self.lm_head.weight.copy_(lm_w.to(device))
        del lm_w

        self.non_emb_bytes = int(self.norm.numel() * 2)
        self.lexical_bytes = int(self.embed_tokens.weight.numel() * 2 + self.lm_head.weight.numel() * 2)
        self.blocks = nn.ModuleList()

        for li in range(self.cfg.num_physical_layers):
            blk = NB43Block(self.cfg)
            in_n = cache_cpu.pop(f"model.layers.{li}.input_layernorm.weight").to(device)
            po_n = cache_cpu.pop(f"model.layers.{li}.post_attention_layernorm.weight").to(device)
            blk.input_layernorm = nn.Parameter(in_n, requires_grad=False)
            blk.post_attention_layernorm = nn.Parameter(po_n, requires_grad=False)
            self.non_emb_bytes += int((in_n.numel() + po_n.numel()) * 2)
            for sub, attr in [
                ("self_attn.q_proj", "q_proj"),
                ("self_attn.k_proj", "k_proj"),
                ("self_attn.v_proj", "v_proj"),
                ("self_attn.o_proj", "o_proj"),
                ("mlp.gate_proj", "gate_proj"),
                ("mlp.up_proj", "up_proj"),
                ("mlp.down_proj", "down_proj"),
            ]:
                w = cache_cpu.pop(f"model.layers.{li}.{sub}.weight")
                if quant_nf4:
                    ql = _make_bnb_nf4(w, device=device)
                    setattr(blk, attr, ql)
                    self.non_emb_bytes += ql.quant_bytes
                else:
                    lin = nn.Linear(w.shape[1], w.shape[0], bias=False, dtype=torch.bfloat16, device=device)
                    with torch.no_grad():
                        lin.weight.copy_(w.to(device))
                    setattr(blk, attr, lin)
                    self.non_emb_bytes += int(w.numel() * 2)
                del w
            self.blocks.append(blk)

        del cache_cpu
        self.eval()
        gc.collect()
        torch.cuda.empty_cache()

    def _rope(self, past: int, seq: int) -> tuple[torch.Tensor, torch.Tensor]:
        pos = torch.arange(past, past + seq, dtype=torch.float32, device=self.device_obj)
        freqs = torch.outer(pos, self.inv_freq)
        emb = torch.cat((freqs, freqs), dim=-1)
        return emb.cos().to(torch.bfloat16)[None, None, :, :], emb.sin().to(torch.bfloat16)[None, None, :, :]

    @torch.no_grad()
    def forward_hidden_with_trace(
        self,
        input_ids: torch.Tensor,
        kv_cache: list[tuple[torch.Tensor, torch.Tensor] | None] | None = None,
    ) -> tuple[torch.Tensor, float]:
        past = int(kv_cache[0][0].shape[2]) if (kv_cache is not None and kv_cache[0] is not None) else 0
        cos, sin = self._rope(past, input_ids.shape[1])
        x = self.embed_tokens(input_ids)
        mid_norm = 1.0
        for v_idx, blk_idx in enumerate(self.block_schedule):
            x = self.blocks[blk_idx](x, cos, sin, kv_cache, v_idx)
            if v_idx == self.mid_trace_visit:
                mid_norm = float(x[0, -1].float().norm().item())
            if v_idx in self.loop_norm_visits:
                x = rms_norm(x, self.norm, self.cfg.rms_norm_eps)
        final_norm = float(x[0, -1].float().norm().item())
        trace_sig = math.log((final_norm + 1e-6) / (mid_norm + 1e-6))
        return x, trace_sig

    @torch.no_grad()
    def greedy_generate_with_observer(
        self, prompt_ids: list[int], *, max_new_tokens: int = 64, stop_ids: tuple[int, ...] = (166101, 2)
    ) -> tuple[list[int], float, float, float]:
        dev = self.device_obj
        kv: list[tuple[torch.Tensor, torch.Tensor] | None] = [None] * len(self.block_schedule)
        x = torch.tensor([prompt_ids], dtype=torch.long, device=dev)
        h, trace_sig = self.forward_hidden_with_trace(x, kv_cache=kv)
        first_logits = self.lm_head(h[:, -1:, :])[0, -1].float()
        top2 = torch.topk(first_logits, k=2).values
        conf_margin = float((top2[0] - top2[1]).item())
        nxt = int(first_logits.argmax().item())
        gen: list[int] = []
        if nxt in stop_ids:
            del kv
            return gen, 1e-6, conf_margin, trace_sig
        gen.append(nxt)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(max_new_tokens - 1):
            h, _ = self.forward_hidden_with_trace(torch.tensor([[nxt]], dtype=torch.long, device=dev), kv_cache=kv)
            nxt = int(self.lm_head(h[:, -1:, :])[0, -1].argmax().item())
            if nxt in stop_ids:
                break
            gen.append(nxt)
        torch.cuda.synchronize()
        elapsed = max(1e-6, time.perf_counter() - t0)
        del kv
        return gen, elapsed, conf_margin, trace_sig

    @torch.no_grad()
    def answer_only_nats_per_byte(self, prompt_ids: list[int], answer_ids: list[int], gold_bytes: int) -> tuple[float, float]:
        if not answer_ids or gold_bytes <= 0:
            return 0.0, 0.0
        dev = self.device_obj
        x = torch.tensor([prompt_ids + answer_ids], dtype=torch.long, device=dev)
        h, _ = self.forward_hidden_with_trace(x, kv_cache=None)
        p_len = len(prompt_ids)
        a_len = len(answer_ids)
        logits = self.lm_head(h[:, p_len - 1 : p_len - 1 + a_len, :]).float()
        targets = torch.tensor(answer_ids, dtype=torch.long, device=dev)
        nll = float(F.cross_entropy(logits[0], targets, reduction="sum").item())
        return nll, nll / float(gold_bytes)

    @torch.no_grad()
    def benchmark_throughput(self, *, prefill_len: int = 256, decode_steps: int = 64, batch_n: int = 16) -> dict[str, Any]:
        dev = self.device_obj
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        n_v = len(self.block_schedule)
        b1_tps, b1_ttft = 1.0, 100.0
        for rep in range(2):
            kv: list[tuple[torch.Tensor, torch.Tensor] | None] = [None] * n_v
            p = torch.randint(10, 1000, (1, prefill_len), dtype=torch.long, device=dev)
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            h, _ = self.forward_hidden_with_trace(p, kv_cache=kv)
            nxt = self.lm_head(h[:, -1:, :]).argmax(dim=-1)
            torch.cuda.synchronize()
            t_pf = time.perf_counter() - t0
            t1 = time.perf_counter()
            for _ in range(decode_steps):
                h, _ = self.forward_hidden_with_trace(nxt, kv_cache=kv)
                nxt = self.lm_head(h[:, -1:, :]).argmax(dim=-1)
            torch.cuda.synchronize()
            t_dec = time.perf_counter() - t1
            del kv, p, h, nxt
            if rep == 1:
                b1_tps = decode_steps / max(1e-6, t_dec)
                b1_ttft = t_pf * 1000.0
        kv_b: list[tuple[torch.Tensor, torch.Tensor] | None] = [None] * n_v
        pb = torch.randint(10, 1000, (batch_n, prefill_len), dtype=torch.long, device=dev)
        h, _ = self.forward_hidden_with_trace(pb, kv_cache=kv_b)
        nxt = self.lm_head(h[:, -1:, :]).argmax(dim=-1)
        torch.cuda.synchronize()
        t2 = time.perf_counter()
        for _ in range(decode_steps):
            h, _ = self.forward_hidden_with_trace(nxt, kv_cache=kv_b)
            nxt = self.lm_head(h[:, -1:, :]).argmax(dim=-1)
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


# ---------------------------------------------------------------------------
# DG Aleph-A-1B Controlled Runtime (BF16/NF4, 24v Looped / 14v Loop1)
# ---------------------------------------------------------------------------

ALEPH_SCHEDULE_R2: tuple[int, ...] = (0,) + tuple(range(1, 11)) + tuple(range(1, 11)) + (11, 12, 13)
ALEPH_SCHEDULE_R1: tuple[int, ...] = tuple(range(14))
# For 14v Loop1 with 24v LoRA adapter, map prelude (0), first core pass (1..10), and exit slots (21,22,23) cleanly!
ALEPH_LORA_SLOTS_R1: tuple[int, ...] = (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 21, 22, 23)


class ControlledAlephV21(nn.Module):
    def __init__(
        self,
        base_bf16_path: pathlib.Path = ALEPH_BASE_BF16,
        *,
        lora_path: pathlib.Path | None = None,
        lora_scale: float = 1.0,
        num_loops: int = 2,
        quant_nf4: bool = False,
        device: str = "cuda",
        max_seq_len: int = 4096,
    ) -> None:
        super().__init__()
        self.device_obj = torch.device(device)
        self.E = 2048
        self.H = 16
        self.KV_H = 4
        self.Dh = 128
        self.kv_groups = self.H // self.KV_H
        self.norm_eps = float(torch.finfo(torch.float32).eps)
        self.num_loops = int(num_loops)
        self.quant_nf4 = bool(quant_nf4)
        self.schedule = ALEPH_SCHEDULE_R2 if num_loops == 2 else ALEPH_SCHEDULE_R1
        self.lora_slot_map = tuple(range(24)) if num_loops == 2 else ALEPH_LORA_SLOTS_R1
        self.mid_trace_visit = max(0, len(self.schedule) // 2 - 1)

        sd = load_file(str(base_bf16_path), device="cpu")
        self.embed_weight = sd.pop("embed.weight").to(device=device, dtype=torch.bfloat16)
        self.final_norm = sd.pop("norm.weight").to(device=device, dtype=torch.bfloat16)
        self.lexical_bytes = int(self.embed_weight.numel() * 2)
        self.non_emb_bytes = int(self.final_norm.numel() * 2)
        self.norms: dict[str, torch.Tensor] = {}
        self.linears = nn.ModuleDict()
        self.bf16_w: dict[str, torch.Tensor] = {}

        for b_idx in range(14):
            for nk in ("n1", "n2"):
                t = sd.pop(f"blocks.{b_idx}.{nk}.weight").to(device=device, dtype=torch.bfloat16)
                self.norms[f"{b_idx}.{nk}"] = t
                self.non_emb_bytes += int(t.numel() * 2)
            for pk in ("q", "kp", "v", "o", "gate", "up", "down"):
                w = sd.pop(f"blocks.{b_idx}.{pk}.weight").to(dtype=torch.bfloat16)
                if quant_nf4:
                    ql = _make_bnb_nf4(w, device=device)
                    self.linears[f"b{b_idx}_{pk}"] = ql
                    self.non_emb_bytes += ql.quant_bytes
                else:
                    wt = w.to(device=device)
                    self.bf16_w[f"b{b_idx}_{pk}"] = wt
                    self.non_emb_bytes += int(wt.numel() * 2)
                del w
        del sd

        self.lora_visit_deltas: dict[tuple[int, str], tuple[torch.Tensor, torch.Tensor, float]] = {}
        self.adapter_params = 0
        self.adapter_bytes = 0
        if lora_path is not None:
            lsd = load_file(str(lora_path), device="cpu")
            if "special_embed_delta" in lsd:
                sp = lsd["special_embed_delta"].to(device=device, dtype=torch.bfloat16)
                self.embed_weight[: sp.shape[0]].add_(sp)
                self.adapter_params += sp.numel()
                self.adapter_bytes += sp.numel() * 2
            for slot in range(24):
                for pk in ("q", "kp", "v", "o", "gate", "up", "down"):
                    ka, kb = f"s{slot}_{pk}.A", f"s{slot}_{pk}.B"
                    if ka in lsd and kb in lsd:
                        A = lsd[ka].to(device=device, dtype=torch.bfloat16)
                        B = lsd[kb].to(device=device, dtype=torch.bfloat16)
                        self.lora_visit_deltas[(slot, pk)] = (A, B, float(lora_scale))
                        self.adapter_params += A.numel() + B.numel()
                        self.adapter_bytes += (A.numel() + B.numel()) * 2
            del lsd

        inv_freq = 1.0 / (
            10000.0 ** (torch.arange(0, self.Dh, 2, dtype=torch.float32, device=self.device_obj) / self.Dh)
        )
        pos = torch.arange(max_seq_len, dtype=torch.float32, device=self.device_obj)
        freqs = torch.outer(pos, inv_freq)
        self.cos = freqs.cos().to(torch.bfloat16)[None, None, :, :]
        self.sin = freqs.sin().to(torch.bfloat16)[None, None, :, :]
        self.eval()
        gc.collect()
        torch.cuda.empty_cache()

    def _lin(self, x: torch.Tensor, blk_idx: int, lora_slot: int, pk: str) -> torch.Tensor:
        key = f"b{blk_idx}_{pk}"
        y = self.linears[key](x) if self.quant_nf4 else F.linear(x, self.bf16_w[key])
        pair = self.lora_visit_deltas.get((lora_slot, pk))
        if pair is not None:
            A, B, scale = pair
            y = y + F.linear(F.linear(x, A), B) * scale
        return y

    @torch.no_grad()
    def forward_hidden_with_trace(
        self,
        input_ids: torch.Tensor,
        kv_cache: list[tuple[torch.Tensor, torch.Tensor] | None] | None = None,
    ) -> tuple[torch.Tensor, float]:
        bs, seq = input_ids.shape
        past = int(kv_cache[0][0].shape[2]) if (kv_cache is not None and kv_cache[0] is not None) else 0
        cos = self.cos[:, :, past : past + seq, :]
        sin = self.sin[:, :, past : past + seq, :]
        x = F.embedding(input_ids, self.embed_weight)
        mid_norm = 1.0
        for v_idx, (blk_idx, l_slot) in enumerate(zip(self.schedule, self.lora_slot_map, strict=True)):
            h = rms_norm(x, self.norms[f"{blk_idx}.n1"], self.norm_eps)
            q = self._lin(h, blk_idx, l_slot, "q").view(bs, seq, self.H, self.Dh).transpose(1, 2)
            k = self._lin(h, blk_idx, l_slot, "kp").view(bs, seq, self.KV_H, self.Dh).transpose(1, 2)
            v = self._lin(h, blk_idx, l_slot, "v").view(bs, seq, self.KV_H, self.Dh).transpose(1, 2)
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
            is_causal = (seq > 1) and (kv_cache is None or k.shape[2] == seq)
            ay = F.scaled_dot_product_attention(q, k_att, v_att, is_causal=is_causal)
            x = x + self._lin(ay.transpose(1, 2).contiguous().view(bs, seq, self.E), blk_idx, l_slot, "o")
            h2 = rms_norm(x, self.norms[f"{blk_idx}.n2"], self.norm_eps)
            gate = self._lin(h2, blk_idx, l_slot, "gate")
            up = self._lin(h2, blk_idx, l_slot, "up")
            x = x + self._lin(F.silu(gate) * up, blk_idx, l_slot, "down")
            if v_idx == self.mid_trace_visit:
                mid_norm = float(x[0, -1].float().norm().item())
        out = rms_norm(x, self.final_norm, self.norm_eps)
        final_norm = float(out[0, -1].float().norm().item())
        trace_sig = math.log((final_norm + 1e-6) / (mid_norm + 1e-6))
        return out, trace_sig

    @torch.no_grad()
    def greedy_generate_with_observer(
        self, prompt_ids: list[int], *, max_new_tokens: int = 64, stop_ids: tuple[int, ...] = (0, 2)
    ) -> tuple[list[int], float, float, float]:
        dev = self.device_obj
        kv: list[tuple[torch.Tensor, torch.Tensor] | None] = [None] * len(self.schedule)
        x = torch.tensor([prompt_ids], dtype=torch.long, device=dev)
        h, trace_sig = self.forward_hidden_with_trace(x, kv_cache=kv)
        first_logits = F.linear(h[:, -1:, :], self.embed_weight)[0, -1].float()
        top2 = torch.topk(first_logits, k=2).values
        conf_margin = float((top2[0] - top2[1]).item())
        nxt = int(first_logits.argmax().item())
        gen: list[int] = []
        if nxt in stop_ids:
            del kv
            return gen, 1e-6, conf_margin, trace_sig
        gen.append(nxt)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(max_new_tokens - 1):
            h, _ = self.forward_hidden_with_trace(torch.tensor([[nxt]], dtype=torch.long, device=dev), kv_cache=kv)
            nxt = int(F.linear(h[:, -1:, :], self.embed_weight)[0, -1].argmax().item())
            if nxt in stop_ids:
                break
            gen.append(nxt)
        torch.cuda.synchronize()
        elapsed = max(1e-6, time.perf_counter() - t0)
        del kv
        return gen, elapsed, conf_margin, trace_sig

    @torch.no_grad()
    def answer_only_nats_per_byte(self, prompt_ids: list[int], answer_ids: list[int], gold_bytes: int) -> tuple[float, float]:
        if not answer_ids or gold_bytes <= 0:
            return 0.0, 0.0
        dev = self.device_obj
        x = torch.tensor([prompt_ids + answer_ids], dtype=torch.long, device=dev)
        h, _ = self.forward_hidden_with_trace(x, kv_cache=None)
        p_len = len(prompt_ids)
        a_len = len(answer_ids)
        logits = F.linear(h[:, p_len - 1 : p_len - 1 + a_len, :], self.embed_weight).float()
        targets = torch.tensor(answer_ids, dtype=torch.long, device=dev)
        nll = float(F.cross_entropy(logits[0], targets, reduction="sum").item())
        return nll, nll / float(gold_bytes)

    @torch.no_grad()
    def benchmark_throughput(self, *, prefill_len: int = 256, decode_steps: int = 64, batch_n: int = 16) -> dict[str, Any]:
        dev = self.device_obj
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        n_v = len(self.schedule)
        b1_tps, b1_ttft = 1.0, 100.0
        for rep in range(2):
            kv: list[tuple[torch.Tensor, torch.Tensor] | None] = [None] * n_v
            p = torch.randint(10, 1000, (1, prefill_len), dtype=torch.long, device=dev)
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            h, _ = self.forward_hidden_with_trace(p, kv_cache=kv)
            nxt = F.linear(h[:, -1:, :], self.embed_weight).argmax(dim=-1)
            torch.cuda.synchronize()
            t_pf = time.perf_counter() - t0
            t1 = time.perf_counter()
            for _ in range(decode_steps):
                h, _ = self.forward_hidden_with_trace(nxt, kv_cache=kv)
                nxt = F.linear(h[:, -1:, :], self.embed_weight).argmax(dim=-1)
            torch.cuda.synchronize()
            t_dec = time.perf_counter() - t1
            del kv, p, h, nxt
            if rep == 1:
                b1_tps = decode_steps / max(1e-6, t_dec)
                b1_ttft = t_pf * 1000.0
        kv_b: list[tuple[torch.Tensor, torch.Tensor] | None] = [None] * n_v
        pb = torch.randint(10, 1000, (batch_n, prefill_len), dtype=torch.long, device=dev)
        h, _ = self.forward_hidden_with_trace(pb, kv_cache=kv_b)
        nxt = F.linear(h[:, -1:, :], self.embed_weight).argmax(dim=-1)
        torch.cuda.synchronize()
        t2 = time.perf_counter()
        for _ in range(decode_steps):
            h, _ = self.forward_hidden_with_trace(nxt, kv_cache=kv_b)
            nxt = F.linear(h[:, -1:, :], self.embed_weight).argmax(dim=-1)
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


# ---------------------------------------------------------------------------
# Basil-1B Controlled Runtime (DuoDiT BF16, 4 loops=29v or 2 loops=19v)
# ---------------------------------------------------------------------------


def load_basil_v21(ckpt_dir: pathlib.Path = BASIL_DIR, *, loops: int = 4) -> Any:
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
def basil_duo_nats_per_byte(
    inf: Any,
    system_prompt: str,
    user_prompt: str,
    gold_str: str,
    *,
    loops: int = 4,
    t_grid: tuple[float, ...] = (0.35, 0.65, 0.95),
    seed: int = 20261224,
) -> float:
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
    total_nll = 0.0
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
                out_h = bb(
                    bb.tok_embeddings(xt_blk),
                    pos,
                    c_blk,
                    attn_mask=None,
                    past_kvs=past_tuple,
                    collect_kvs=False,
                    n_loops=loops,
                )
                logits = inf.model.output(out_h).float()
            ans_end = max(0, min(bs, len(ans_ids) - lo))
            if ans_end > 0:
                nll_t += float(F.cross_entropy(logits[0, :ans_end], x0_blk[0, :ans_end], reduction="sum").item())
            if b_idx + 1 < n_blocks:
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    c0 = bb.conditioning(torch.zeros((1, 1), device=dev, dtype=torch.bfloat16)).expand(1, bs, -1)
                    _, add_kvs = bb(
                        bb.tok_embeddings(x0_blk),
                        pos,
                        c0,
                        attn_mask=None,
                        past_kvs=past_tuple,
                        collect_kvs=True,
                        n_loops=loops,
                    )
                    for slot, (nk, nv) in zip(cur_kvs, add_kvs, strict=True):
                        slot[0] = torch.cat([slot[0], nk], dim=2)
                        slot[1] = torch.cat([slot[1], nv], dim=2)
                cur_len += bs
        total_nll += nll_t
    return (total_nll / len(t_grid)) / float(gold_bytes)


@torch.no_grad()
def generate_basil_batched(
    inf: Any,
    prompts: list[str],
    *,
    max_new_tokens: int = 64,
    tau_eb: float = 0.30,
    max_k: int = 8,
    seed: int = 20261224,
    batch_size: int = 8,
    n_loops: int = 4,
) -> tuple[list[str], list[int], list[int], float]:
    bb = inf.model.backbone
    dev = inf.device
    bs_tok = inf.block_size
    pad_id = inf.tokenizer.pad_id
    stop_id = inf.stop_id
    eos_id = inf.tokenizer.eos_id
    ts = torch.linspace(1.0, 0.0, bs_tok + 1, device=dev)
    alphas = inf.noise.alpha_t(ts)
    sigmas = -torch.log(alphas.clamp(min=1e-12))

    enc_all = [inf.build_prompt(p, max_new_tokens, think=False) for p in prompts]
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
            _, p_kvs = bb(
                bb.tok_embeddings(p_ids),
                rows.unsqueeze(0).expand(cur_b, -1),
                p_cond,
                p_mask,
                collect_kvs=True,
                n_loops=n_loops,
            )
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
                    ret = bb(
                        h_in,
                        pos,
                        c_blk,
                        attn_mask=None,
                        past_kvs=past_tuple,
                        collect_kvs=False,
                        return_latent=inf.loophole,
                        n_loops=n_loops,
                    )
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
                    _, add_kvs = bb(
                        bb.tok_embeddings(xt),
                        pos,
                        c0,
                        attn_mask=None,
                        past_kvs=past_tuple,
                        collect_kvs=True,
                        n_loops=n_loops,
                    )
                    for slot, (nk, nv) in zip(cur_kvs, add_kvs, strict=True):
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
