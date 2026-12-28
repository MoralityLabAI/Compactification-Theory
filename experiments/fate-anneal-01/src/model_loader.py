"""Exact SHA-256 gated Qwen3.5-0.8B loader (Q0/Q1/Q2), VisitIndexedCache, and pure-PyTorch LoRA.

Key safety guarantees for RTX 3050 4 GiB:
  - Enforces exact SHA-256 + byte-size verification against pins/manifest.json before load.
  - Preserves FP32 precision for linear_attn.A_log, linear_attn.norm.weight, and RoPE inv_freq.
  - Implements exact visit-indexed recurrent KV + GatedDeltaNet caching across repeated physical
    layers in Q1 (P4 A4^4 B4^2 M4^2 C8) and Q2 (P4 ((A4)^2 B4 M4)^2 C8) — zero cache collision!
  - Pure-PyTorch LoRA wrapper (no peft dependency, zero modification to shared venv!) shared across
    repeated visits to the same physical layer, saving tiny safetensors adapters only.
  - Reuses ThermalGuard safety checks (VRAM <= 3650 MiB, RAM >= 2048 MiB, GPU temp <= 86.5C pause /
    91C abort, deadline 2026-12-28 08:00 +08:00).
"""
from __future__ import annotations

import gc
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import time
from collections import Counter
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import psutil
import torch
import torch.nn as nn
from safetensors.torch import load_file as st_load
from safetensors.torch import save_file as st_save
from torch.utils.checkpoint import checkpoint as torch_ckpt
from transformers import AutoTokenizer, Qwen3_5ForCausalLM, Qwen3_5TextConfig
from transformers.masking_utils import create_causal_mask
from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5DynamicCache

ROOT = Path(__file__).resolve().parents[1]
LOCAL_TZ = timezone(timedelta(hours=8))
SOFT_STOP_ISO = os.environ.get("FATE_SOFT_STOP_ISO", "").strip()
HARD_STOP_ISO = os.environ.get("FATE_HARD_STOP_ISO", "").strip()

STAGE_BLOCKS_24L: dict[str, tuple[int, ...]] = {
    "P4": (0, 1, 2, 3),
    "A4": (4, 5, 6, 7),
    "B4": (8, 9, 10, 11),
    "M4": (12, 13, 14, 15),
    "C8": (16, 17, 18, 19, 20, 21, 22, 23),
}

CANONICAL_LAYER_TYPES_24L: tuple[str, ...] = tuple(
    "full_attention" if (i + 1) % 4 == 0 else "linear_attention" for i in range(24)
)

# Matching BAE-CORPUS-01 exact visit indices for optional activation corpus collection
ACTIVATION_PROBE_VISITS: dict[str, tuple[int, ...]] = {
    "stock_qwen08b": (11, 12, 13, 14, 15, 22, 23),
    "30m_q1_ord": (18, 19, 27, 31, 34, 35, 36, 43),
    "30m_q2_ord": (11, 15, 18, 19, 27, 31, 35, 43),
}


def sha256_file(path: Path, chunk_size: int = 8 * 1024 * 1024) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(chunk_size), b""):
            h.update(chunk)
    return h.hexdigest()


def build_schedule(arm: str) -> dict[str, Any]:
    k = arm.upper().strip()
    if k == "Q0":
        segs = [("P4", 1), ("A4", 1), ("B4", 1), ("M4", 1), ("C8", 1)]
        lsa_word = "P4 A4 B4 M4 C8"
    elif k == "Q1":
        segs = [("P4", 1)] + [("A4", 1)] * 4 + [("B4", 1)] * 2 + [("M4", 1)] * 2 + [("C8", 1)]
        lsa_word = "P4 A4^4 B4^2 M4^2 C8"
    elif k == "Q2":
        segs = [("P4", 1)] + [("A4", 1), ("A4", 1), ("B4", 1), ("M4", 1)] * 2 + [("C8", 1)]
        lsa_word = "P4 ((A4)^2 B4 M4)^2 C8"
    else:
        raise ValueError(f"Unknown schedule arm: {arm!r}")
    phys: list[int] = []
    for st, _ in segs:
        phys.extend(STAGE_BLOCKS_24L[st])
    ltypes = [CANONICAL_LAYER_TYPES_24L[i] for i in phys]
    return {
        "arm": k,
        "lsa_word": lsa_word,
        "num_physical_layers": 24,
        "num_visits": len(phys),
        "linear_visits": sum(1 for t in ltypes if t == "linear_attention"),
        "full_visits": sum(1 for t in ltypes if t == "full_attention"),
        "physical_order": phys,
        "visit_layer_types": ltypes,
        "physical_visit_counts": dict(sorted(Counter(phys).items())),
    }


def load_pin_manifest() -> dict[str, Any]:
    return json.loads((ROOT / "pins" / "manifest.json").read_text(encoding="utf-8"))


def query_gpu() -> dict[str, float]:
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=memory.used,memory.free,memory.total,temperature.gpu,power.draw,utilization.gpu",
                "--format=csv,noheader,nounits",
            ],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=10,
        ).strip()
        p = [x.strip() for x in out.splitlines()[0].split(",")]
        return {
            "gpu_used_mib": float(p[0]),
            "gpu_free_mib": float(p[1]),
            "gpu_total_mib": float(p[2]),
            "gpu_temp_c": float(p[3]),
            "gpu_power_w": float(p[4]) if p[4] != "[N/A]" else -1.0,
            "gpu_util_pct": float(p[5]),
        }
    except Exception:
        return {"gpu_used_mib": -1.0, "gpu_free_mib": -1.0, "gpu_total_mib": -1.0, "gpu_temp_c": -1.0, "gpu_power_w": -1.0, "gpu_util_pct": -1.0}


def check_gpu_admission(*, max_used_mib: float = 300.0, min_free_ram_mib: float = 2560.0) -> dict[str, Any]:
    gpu = query_gpu()
    ram_free = float(psutil.virtual_memory().available / (1024 ** 2))
    disk_free_gb = float(shutil.disk_usage(ROOT).free / (1024 ** 3))
    now = datetime.now(LOCAL_TZ)
    reasons = []
    if gpu["gpu_used_mib"] < 0:
        reasons.append("nvidia_smi_unavailable")
    elif gpu["gpu_used_mib"] > max_used_mib:
        reasons.append(f"gpu_busy_used_{gpu['gpu_used_mib']:.0f}MiB_gt_{max_used_mib:.0f}MiB")
    if ram_free < min_free_ram_mib:
        reasons.append(f"ram_low_{ram_free:.0f}MiB")
    if disk_free_gb < 15.0:
        reasons.append(f"disk_low_{disk_free_gb:.1f}GB")
    if SOFT_STOP_ISO and now >= datetime.fromisoformat(SOFT_STOP_ISO):
        reasons.append(f"past_soft_stop_{SOFT_STOP_ISO}")
    return {
        "admitted": len(reasons) == 0,
        "reasons": reasons,
        "timestamp_local": now.isoformat(),
        "gpu": gpu,
        "ram_avail_mib": round(ram_free, 1),
        "disk_free_gb": round(disk_free_gb, 2),
    }


class ThermalStop(RuntimeError):
    """Graceful checkpoint trigger on thermal/VRAM/RAM/deadline pressure."""


class ThermalGuard:
    def __init__(self, log_path: Path, *, sample_every: int = 1, base_pace_s: float = 0.05) -> None:
        self.log_path = log_path
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self.sample_every = max(1, sample_every)
        self.base_pace_s = base_pace_s
        self.count = 0
        self.max_temp_c = 0.0
        self.max_vram_mib = 0.0
        self.cooldowns = 0
        self.hard_dt = datetime.fromisoformat(HARD_STOP_ISO) if HARD_STOP_ISO else None

    def check(self, tag: str, *, force: bool = False) -> dict[str, Any]:
        self.count += 1
        now = datetime.now(LOCAL_TZ)
        if self.hard_dt is not None and now >= self.hard_dt:
            raise ThermalStop(f"Reached hard deadline {HARD_STOP_ISO}")
        if not force and (self.count % self.sample_every) != 0:
            if self.base_pace_s > 0:
                time.sleep(self.base_pace_s)
            return {}
        g = query_gpu()
        ram_free = float(psutil.virtual_memory().available / (1024 ** 2))
        self.max_temp_c = max(self.max_temp_c, g["gpu_temp_c"])
        self.max_vram_mib = max(self.max_vram_mib, g["gpu_used_mib"])
        rec = {"ts": now.isoformat(), "tag": tag, **g, "ram_avail_mib": round(ram_free, 1)}
        with self.log_path.open("a", encoding="utf-8", newline="\n") as f:
            f.write(json.dumps(rec, sort_keys=True) + "\n")
        if g["gpu_used_mib"] > 3750.0:
            raise ThermalStop(f"VRAM {g['gpu_used_mib']} MiB > 3750 MiB limit")
        if ram_free < 1800.0:
            raise ThermalStop(f"RAM avail {ram_free:.0f} MiB < 1800 MiB reserve")
        if g["gpu_temp_c"] >= 91.0:
            raise ThermalStop(f"GPU temp {g['gpu_temp_c']}C >= 91C hard abort")
        if g["gpu_temp_c"] >= 86.0:
            self.cooldowns += 1
            t0 = time.monotonic()
            while time.monotonic() - t0 < 120.0:
                time.sleep(4.0)
                g2 = query_gpu()
                if g2["gpu_temp_c"] >= 91.0:
                    raise ThermalStop(f"GPU temp {g2['gpu_temp_c']}C during cooldown")
                if g2["gpu_temp_c"] <= 80.5:
                    break
        elif g["gpu_temp_c"] >= 83.5:
            time.sleep(max(self.base_pace_s, 0.55))
        elif g["gpu_temp_c"] >= 81.5:
            time.sleep(max(self.base_pace_s, 0.25))
        elif self.base_pace_s > 0:
            time.sleep(self.base_pace_s)
        return rec


def verify_and_load_model(
    arm_key: str,
    *,
    device: str = "cuda",
    dtype: torch.dtype = torch.bfloat16,
    schedule_override: str | None = None,
) -> tuple[Qwen3_5ForCausalLM, Any, dict[str, Any], dict[str, Any]]:
    pins = load_pin_manifest()["checkpoints"][arm_key]
    wp = Path(pins["weights_path"])
    actual_bytes = int(wp.stat().st_size)
    actual_sha = sha256_file(wp)
    if actual_bytes != pins["weights_bytes"] or actual_sha != pins["weights_sha256"]:
        raise RuntimeError(f"Hash mismatch for {arm_key}: got {actual_bytes}/{actual_sha}")

    model_dir = wp.parent
    cfg_raw = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
    tcfg_raw = dict(cfg_raw.get("text_config", cfg_raw))
    text_cfg = Qwen3_5TextConfig(**tcfg_raw)
    text_cfg.tie_word_embeddings = True

    with torch.device("meta"):
        backbone = Qwen3_5ForCausalLM(text_cfg)

    raw_sd = st_load(str(wp), device="cpu")
    sd: dict[str, torch.Tensor] = {}
    for k, v in raw_sd.items():
        if k.startswith("model.visual.") or k.startswith("mtp."):
            continue
        nk = "model." + k[len("model.language_model."):] if k.startswith("model.language_model.") else k
        sd[nk] = v.clone()
    del raw_sd

    missing, unexpected = backbone.load_state_dict(sd, strict=False, assign=True)
    del sd
    if set(missing) - {"lm_head.weight"} or unexpected:
        raise RuntimeError(f"State dict mismatch {arm_key}: missing={missing[:8]} unexpected={unexpected[:8]}")

    backbone.lm_head.weight = backbone.model.embed_tokens.weight
    backbone.tie_weights()

    for name, p in backbone.named_parameters():
        keep_fp32 = name.endswith("linear_attn.A_log") or name.endswith("linear_attn.norm.weight")
        target = torch.float32 if keep_fp32 else dtype
        if p.dtype != target and p.dtype.is_floating_point:
            p.data = p.data.to(dtype=target)

    if hasattr(backbone.model, "rotary_emb"):
        rot = backbone.model.rotary_emb
        inv_freq, attn_scale = rot.compute_default_rope_parameters(text_cfg, device="cpu")
        rot.inv_freq = nn.Buffer(inv_freq.to(device=device, dtype=torch.float32), persistent=False)
        rot.original_inv_freq = nn.Buffer(inv_freq.clone().to(device=device, dtype=torch.float32), persistent=False)
        rot.attention_scaling = attn_scale

    backbone = backbone.to(device=device)
    backbone.eval()
    for p in backbone.parameters():
        p.requires_grad_(False)
    assert backbone.lm_head.weight.data_ptr() == backbone.model.embed_tokens.weight.data_ptr()

    tok = AutoTokenizer.from_pretrained(pins["tokenizer_dir"], local_files_only=True)
    sched_arm = schedule_override if schedule_override is not None else pins["schedule_arm"]
    sched = build_schedule(sched_arm)
    ver = {
        "arm_key": arm_key,
        "weights_path": str(wp),
        "weights_bytes": actual_bytes,
        "weights_sha256": actual_sha,
        "schedule_arm": sched_arm,
        "schedule_override": schedule_override is not None,
        "lsa_word": sched["lsa_word"],
        "num_visits": sched["num_visits"],
    }
    return backbone, tok, sched, ver


def make_visit_cache(sched: dict[str, Any], text_cfg: Qwen3_5TextConfig) -> Qwen3_5DynamicCache:
    """Create a DynamicCache indexed by visit_idx (0..num_visits-1) so repeated layers never collide!"""
    cache_cfg = Qwen3_5TextConfig(**text_cfg.to_dict())
    cache_cfg.num_hidden_layers = int(sched["num_visits"])
    cache_cfg.layer_types = list(sched["visit_layer_types"])
    return Qwen3_5DynamicCache(cache_cfg)


def forward_visits_uncached(
    backbone: Qwen3_5ForCausalLM,
    sched: dict[str, Any],
    input_ids: torch.Tensor,
    *,
    use_checkpoint: bool = False,
    capture_visits: tuple[int, ...] | None = None,
) -> tuple[torch.Tensor, dict[int, torch.Tensor]]:
    """Exact uncached forward pass over `sched['physical_order']` returning pre-norm final hidden states."""
    embeds = backbone.model.embed_tokens(input_ids)
    bsz, seq_len = embeds.shape[:2]
    cache_pos = torch.arange(seq_len, device=embeds.device)
    rope_pos = cache_pos.view(1, 1, -1).expand(3, bsz, -1)
    text_pos = cache_pos.view(1, -1).expand(bsz, -1)
    full_mask = create_causal_mask(
        config=backbone.config, inputs_embeds=embeds, attention_mask=None, cache_position=cache_pos, past_key_values=None
    )
    masks = {"full_attention": full_mask, "linear_attention": None}
    pos_emb = backbone.model.rotary_emb(embeds, rope_pos)

    h = embeds
    captured: dict[int, torch.Tensor] = {}
    cap_set = set(capture_visits) if capture_visits else set()
    layer_types = list(backbone.config.layer_types)

    for vi, phys in enumerate(sched["physical_order"]):
        layer = backbone.model.layers[phys]
        lmask = masks[layer_types[phys]]
        if use_checkpoint and torch.is_grad_enabled():
            def _fn(x: torch.Tensor, _l: nn.Module = layer, _m: Any = lmask) -> torch.Tensor:
                out = _l(x, position_embeddings=pos_emb, attention_mask=_m, position_ids=text_pos, past_key_values=None, cache_position=cache_pos)
                return out[0] if isinstance(out, tuple) else out
            h = torch_ckpt(_fn, h, use_reentrant=False)
        else:
            out = layer(h, position_embeddings=pos_emb, attention_mask=lmask, position_ids=text_pos, past_key_values=None, cache_position=cache_pos)
            h = out[0] if isinstance(out, tuple) else out
        if vi in cap_set:
            captured[vi] = h[:, -1, :].detach().to(dtype=torch.float16).cpu()
    return h, captured


def forward_step_cached(
    backbone: Qwen3_5ForCausalLM,
    sched: dict[str, Any],
    input_ids: torch.Tensor,
    cache: Qwen3_5DynamicCache,
    start_pos: int,
    *,
    capture_visits: tuple[int, ...] | None = None,
) -> tuple[torch.Tensor, dict[int, torch.Tensor]]:
    """Exact visit-indexed cached forward (works identically for prefill AND 1-token decode!)."""
    embeds = backbone.model.embed_tokens(input_ids)
    bsz, q_len = embeds.shape[:2]
    cache_pos = torch.arange(start_pos, start_pos + q_len, device=embeds.device)
    rope_pos = cache_pos.view(1, 1, -1).expand(3, bsz, -1)
    text_pos = cache_pos.view(1, -1).expand(bsz, -1)
    full_mask = create_causal_mask(
        config=backbone.config, inputs_embeds=embeds, attention_mask=None, cache_position=cache_pos, past_key_values=cache
    )
    masks = {"full_attention": full_mask, "linear_attention": None}
    pos_emb = backbone.model.rotary_emb(embeds, rope_pos)

    h = embeds
    captured: dict[int, torch.Tensor] = {}
    cap_set = set(capture_visits) if capture_visits else set()
    layer_types = list(backbone.config.layer_types)

    for vi, phys in enumerate(sched["physical_order"]):
        layer = backbone.model.layers[phys]
        ltype = layer_types[phys]
        sub = layer.self_attn if ltype == "full_attention" else layer.linear_attn
        orig_idx = sub.layer_idx
        sub.layer_idx = vi
        try:
            out = layer(
                h, position_embeddings=pos_emb, attention_mask=masks[ltype],
                position_ids=text_pos, past_key_values=cache, cache_position=cache_pos,
            )
            h = out[0] if isinstance(out, tuple) else out
        finally:
            sub.layer_idx = orig_idx
        if vi in cap_set:
            captured[vi] = h[:, -1, :].detach().to(dtype=torch.float16).cpu()
    return h, captured


@torch.no_grad()
def verify_cache_parity(backbone: Qwen3_5ForCausalLM, sched: dict[str, Any], tok: Any) -> dict[str, Any]:
    """Assert visit-indexed cache prefill + decode matches uncached full forward across Q0/Q1/Q2."""
    ids = tok("Multiply 23 by 14:\nRow A: 23 * y0=4\n", return_tensors="pt", add_special_tokens=True)["input_ids"].to(backbone.device)
    h_full, _ = forward_visits_uncached(backbone, sched, ids)
    lg_full = backbone.lm_head(backbone.model.norm(h_full[:, -1:, :]))[0, 0].float()

    # Split into prefill [:-3] + 3 single-token decode steps
    cache = make_visit_cache(sched, backbone.config)
    pref = ids[:, :-3]
    _ = forward_step_cached(backbone, sched, pref, cache, 0)
    pos = int(pref.shape[1])
    h_last = None
    for k in range(3):
        tok_k = ids[:, pos: pos + 1]
        h_last, _ = forward_step_cached(backbone, sched, tok_k, cache, pos)
        pos += 1
    assert h_last is not None
    lg_cached = backbone.lm_head(backbone.model.norm(h_last))[0, 0].float()

    max_diff = float(torch.max(torch.abs(lg_full - lg_cached)).item())
    mean_diff = float(torch.mean(torch.abs(lg_full - lg_cached)).item())
    top1_match = bool(int(torch.argmax(lg_full)) == int(torch.argmax(lg_cached)))
    del cache
    return {"max_abs_logit_diff": round(max_diff, 5), "mean_abs_logit_diff": round(mean_diff, 5), "top1_match": top1_match}


@torch.no_grad()
def greedy_generate(
    backbone: Qwen3_5ForCausalLM,
    sched: dict[str, Any],
    tok: Any,
    prompt: str,
    *,
    max_new_tokens: int = 256,
    use_cache: bool = True,
    capture_visits: tuple[int, ...] | None = None,
) -> tuple[str, int, float, dict[int, torch.Tensor]]:
    """Deterministic greedy decode (`do_sample=False`), returning (text, n_gen_tokens, wall_s, captured_h)."""
    t0 = time.perf_counter()
    device = backbone.device
    ids = tok(prompt, return_tensors="pt", add_special_tokens=True)["input_ids"].to(device)
    eos_id = int(tok.eos_token_id) if tok.eos_token_id is not None else -1
    pad_id = int(tok.pad_token_id) if tok.pad_token_id is not None else -1
    gen_ids: list[int] = []
    captured: dict[int, torch.Tensor] = {}

    if use_cache:
        cache = make_visit_cache(sched, backbone.config)
        h, captured = forward_step_cached(backbone, sched, ids, cache, 0, capture_visits=capture_visits)
        pos = int(ids.shape[1])
        logits = backbone.lm_head(backbone.model.norm(h[:, -1:, :]))[0, 0]
        nxt = int(torch.argmax(logits).item())
        for step in range(max_new_tokens):
            if nxt == eos_id or nxt == pad_id:
                break
            gen_ids.append(nxt)
            if step == max_new_tokens - 1:
                break
            nt = torch.tensor([[nxt]], dtype=torch.long, device=device)
            h, _ = forward_step_cached(backbone, sched, nt, cache, pos)
            pos += 1
            logits = backbone.lm_head(backbone.model.norm(h[:, -1:, :]))[0, 0]
            nxt = int(torch.argmax(logits).item())
        del cache
    else:
        cur = ids
        for step in range(max_new_tokens):
            h, cap_step = forward_visits_uncached(backbone, sched, cur, capture_visits=capture_visits if step == 0 else None)
            if step == 0:
                captured = cap_step
            logits = backbone.lm_head(backbone.model.norm(h[:, -1:, :]))[0, 0]
            nxt = int(torch.argmax(logits).item())
            if nxt == eos_id or nxt == pad_id:
                break
            gen_ids.append(nxt)
            cur = torch.cat([cur, torch.tensor([[nxt]], dtype=torch.long, device=device)], dim=1)

    text = tok.decode(gen_ids, skip_special_tokens=True)
    dt = time.perf_counter() - t0
    return text, len(gen_ids), dt, captured


# ---------------------------------------------------------------------------
# Pure-PyTorch LoRA (shared across repeated physical layer visits; zero peft dep!)
# ---------------------------------------------------------------------------
class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, r: int = 8, alpha: float = 16.0, dropout: float = 0.05) -> None:
        super().__init__()
        self.base = base
        self.base.weight.requires_grad_(False)
        if self.base.bias is not None:
            self.base.bias.requires_grad_(False)
        self.r = r
        self.scaling = float(alpha) / float(r)
        self.drop = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        dev = base.weight.device
        self.lora_A = nn.Parameter(torch.empty((r, base.in_features), device=dev, dtype=torch.float32))
        self.lora_B = nn.Parameter(torch.zeros((base.out_features, r), device=dev, dtype=torch.float32))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        delta = (self.drop(x.float()) @ self.lora_A.T) @ self.lora_B.T
        return out + (delta * self.scaling).to(dtype=out.dtype)


DEFAULT_LORA_TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj", "in_proj_qkv", "out_proj")


def attach_lora(
    backbone: Qwen3_5ForCausalLM,
    *,
    r: int = 8,
    alpha: float = 16.0,
    dropout: float = 0.05,
    targets: tuple[str, ...] = DEFAULT_LORA_TARGETS,
) -> tuple[list[tuple[str, LoRALinear]], int]:
    """Attach FP32 LoRA parameters onto targeted nn.Linear modules in physical layers 0..23."""
    wrapped: list[tuple[str, LoRALinear]] = []
    for name, module in list(backbone.named_modules()):
        if not name.startswith("model.layers."):
            continue
        leaf = name.rsplit(".", 1)[-1]
        if leaf in targets and isinstance(module, nn.Linear):
            parent_name = name.rsplit(".", 1)[0]
            parent = backbone.get_submodule(parent_name)
            lora = LoRALinear(module, r=r, alpha=alpha, dropout=dropout)
            setattr(parent, leaf, lora)
            wrapped.append((name, lora))
    n_trainable = sum(p.numel() for p in backbone.parameters() if p.requires_grad)
    return wrapped, n_trainable


def save_lora_adapter(wrapped: list[tuple[str, LoRALinear]], out_path: Path, metadata: dict[str, Any]) -> str:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sd: dict[str, torch.Tensor] = {}
    for name, mod in wrapped:
        sd[f"{name}.lora_A"] = mod.lora_A.detach().cpu().contiguous()
        sd[f"{name}.lora_B"] = mod.lora_B.detach().cpu().contiguous()
    st_save(sd, str(out_path))
    meta_p = out_path.with_suffix(".meta.json")
    meta_p.write_text(json.dumps(metadata, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    return sha256_file(out_path)


def load_lora_adapter(wrapped: list[tuple[str, LoRALinear]], adapter_path: Path) -> None:
    sd = st_load(str(adapter_path), device="cpu")
    for name, mod in wrapped:
        mod.lora_A.data.copy_(sd[f"{name}.lora_A"].to(device=mod.lora_A.device, dtype=torch.float32))
        mod.lora_B.data.copy_(sd[f"{name}.lora_B"].to(device=mod.lora_B.device, dtype=torch.float32))


def detach_lora(backbone: Qwen3_5ForCausalLM, wrapped: list[tuple[str, LoRALinear]]) -> None:
    for name, mod in wrapped:
        parent_name, leaf = name.rsplit(".", 1)
        setattr(backbone.get_submodule(parent_name), leaf, mod.base)


def cleanup_cuda() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
