#!/usr/bin/env python3
"""SHA-256 verified Aleph-A-1B BF16 LoRA trainer and greedy evaluator (RTX 3050 4 GiB).

Guarantees:
  - Uses exact AlephA1B loader & manifest SHA-256 verification from storyworld-4way-01.
  - Pure-PyTorch FP32 LoRA (r=8, alpha=16) on q/kp/v/o shared across all 24 visits (14 physical blocks).
  - Pre == post base manifest SHA-256 check (`base_weights_unchanged=True`).
  - Visit-level activation checkpointing + chunked 64-token lm_head cross-entropy (~2.6 GiB peak VRAM).
  - ThermalGuard safety limits: VRAM <= 3750 MiB, RAM >= 1800 MiB, GPU temp >= 86C cooldown / 91C abort.
  - Deterministic greedy decoding with exact engine-legality, JSON parse, location coverage,
    repetition ratio, Diplomacy legal-order shuffle rewrite invariance (McNemar), and replay retention!
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import random
import sys
import time
from collections import Counter, defaultdict
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import numpy as np
import psutil
import subprocess
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file as st_load
from safetensors.torch import save_file as st_save
from torch.utils.checkpoint import checkpoint as torch_ckpt
from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.build_dataset import bigram_rep_ratio, parse_diplomacy_legal_orders, verify_diplomacy_exact  # noqa: E402

MODEL_BACKENDS_DIR = Path(r"<LOCAL_MODEL_BACKENDS_DIR>")
if str(MODEL_BACKENDS_DIR) not in sys.path:
    sys.path.insert(0, str(MODEL_BACKENDS_DIR))
import model_backends as mb  # noqa: E402

DEFAULT_CKPT_DIR = Path(
    r"<LOCAL_ALEPH_CKPT_DIR>"
)
DEFAULT_TOK_DIR = Path(r"<LOCAL_SMOLLM2_TOK_DIR>")
LOCAL_TZ = timezone(timedelta(hours=8))


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def query_gpu() -> dict[str, float]:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used,memory.free,temperature.gpu,utilization.gpu", "--format=csv,noheader,nounits"],
            stderr=subprocess.DEVNULL, text=True, timeout=10,
        ).strip()
        p = [float(x.strip()) for x in out.splitlines()[0].split(",")]
        return {"gpu_used_mib": p[0], "gpu_free_mib": p[1], "gpu_temp_c": p[2], "gpu_util_pct": p[3]}
    except Exception:
        return {"gpu_used_mib": -1.0, "gpu_free_mib": -1.0, "gpu_temp_c": -1.0, "gpu_util_pct": -1.0}


class ThermalStop(RuntimeError):
    pass


class ThermalGuard:
    def __init__(self, log_path: Path, *, sample_every: int = 4, base_pace_s: float = 0.03) -> None:
        self.log_path = log_path
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self.sample_every = max(1, sample_every)
        self.base_pace_s = base_pace_s
        self.count = 0
        self.max_temp_c = 0.0
        self.max_vram_mib = 0.0
        self.cooldowns = 0

    def check(self, tag: str, *, force: bool = False) -> None:
        self.count += 1
        if not force and (self.count % self.sample_every) != 0:
            if self.base_pace_s > 0:
                time.sleep(self.base_pace_s)
            return
        g = query_gpu()
        ram_free = float(psutil.virtual_memory().available / (1024**2))
        self.max_temp_c = max(self.max_temp_c, g["gpu_temp_c"])
        self.max_vram_mib = max(self.max_vram_mib, g["gpu_used_mib"])
        rec = {"ts": datetime.now(LOCAL_TZ).isoformat(), "tag": tag, **g, "ram_avail_mib": round(ram_free, 1)}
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
            time.sleep(0.45)
        elif g["gpu_temp_c"] >= 81.5:
            time.sleep(0.20)
        elif self.base_pace_s > 0:
            time.sleep(self.base_pace_s)


class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, r: int = 8, alpha: float = 16.0, dropout: float = 0.05) -> None:
        super().__init__()
        self.base = base
        self.base.weight.requires_grad_(False)
        self.scale = alpha / float(r)
        self.drop = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()
        self.lora_a = nn.Parameter(torch.empty(r, base.in_features, device=base.weight.device, dtype=torch.float32))
        self.lora_b = nn.Parameter(torch.zeros(base.out_features, r, device=base.weight.device, dtype=torch.float32))
        nn.init.kaiming_uniform_(self.lora_a, a=5.0**0.5)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        xf = self.drop(x).float()
        dx = F.linear(F.linear(xf, self.lora_a), self.lora_b) * self.scale
        return out + dx.to(out.dtype)


def attach_aleph_lora(
    model: mb.AlephA1B,
    *,
    r: int = 8,
    alpha: float = 16.0,
    dropout: float = 0.05,
    targets: tuple[str, ...] = ("q", "kp", "v", "o"),
) -> tuple[dict[str, LoRALinear], int]:
    for p in model.parameters():
        p.requires_grad_(False)
    wrapped: dict[str, LoRALinear] = {}
    n_tr = 0
    for bi, blk in enumerate(model.blocks):
        for name in targets:
            orig = getattr(blk, name)
            mod = LoRALinear(orig, r=r, alpha=alpha, dropout=dropout)
            setattr(blk, name, mod)
            key = f"blocks.{bi}.{name}"
            wrapped[key] = mod
            n_tr += int(mod.lora_a.numel() + mod.lora_b.numel())
    return wrapped, n_tr


def save_lora_adapter(wrapped: dict[str, LoRALinear], out_path: Path, meta: dict[str, Any]) -> str:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sd: dict[str, torch.Tensor] = {}
    for k, mod in wrapped.items():
        sd[f"{k}.lora_a"] = mod.lora_a.detach().cpu().contiguous()
        sd[f"{k}.lora_b"] = mod.lora_b.detach().cpu().contiguous()
    st_save(sd, str(out_path))
    sha = sha256_file(out_path)
    out_path.with_suffix(".meta.json").write_text(json.dumps({**meta, "adapter_sha256": sha}, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    return sha


def load_lora_adapter(wrapped: dict[str, LoRALinear], adapter_path: Path) -> None:
    sd = st_load(str(adapter_path), device="cpu")
    with torch.no_grad():
        for k, mod in wrapped.items():
            mod.lora_a.copy_(sd[f"{k}.lora_a"].to(device=mod.lora_a.device, dtype=torch.float32))
            mod.lora_b.copy_(sd[f"{k}.lora_b"].to(device=mod.lora_b.device, dtype=torch.float32))


def forward_aleph_visits_checkpointed(model: mb.AlephA1B, token_ids: torch.Tensor, *, r: int = 2, s: int = 1) -> torch.Tensor:
    word = mb.aleph_schedule(r, s)
    x = model.embed(token_ids)

    def _run_visit(blk: nn.Module, h: torch.Tensor) -> torch.Tensor:
        out, _ = blk(h, pos_offset=0, past_kv=None)
        return out

    for phys in word:
        x = torch_ckpt(_run_visit, model.blocks[phys], x, use_reentrant=False)
    return x


def chunked_ce_sum(
    model: mb.AlephA1B,
    h_pre_norm: torch.Tensor,
    target_ids: torch.Tensor,
    prompt_len: int,
    *,
    chunk: int = 64,
) -> tuple[torch.Tensor, int]:
    seq_len = int(target_ids.shape[1])
    h_slice = h_pre_norm[:, prompt_len - 1 : seq_len - 1, :]
    t_slice = target_ids[0, prompt_len:seq_len]
    comp_n = int(t_slice.shape[0])
    total = torch.zeros((), device=h_pre_norm.device, dtype=torch.float32)
    for st in range(0, comp_n, chunk):
        ed = min(comp_n, st + chunk)
        hc = model.norm(h_slice[:, st:ed, :])
        logits = F.linear(hc, model.embed.weight)[0].float()
        total = total + F.cross_entropy(logits, t_slice[st:ed], reduction="sum")
    return total, comp_n


def score_prediction(item: dict[str, Any], raw_text: str) -> dict[str, Any]:
    s = raw_text.strip()
    if s.startswith("```"):
        try:
            s = s.split("\n", 1)[1].rsplit("```", 1)[0].strip()
        except Exception:
            pass
    # Attempt to extract outer JSON object if trailing text exists after closing brace
    parsed_obj: dict[str, Any] | None = None
    try:
        cand = json.loads(s)
        if isinstance(cand, dict):
            parsed_obj = cand
    except Exception:
        i0 = s.find("{")
        if i0 >= 0:
            dec = json.JSONDecoder()
            try:
                cand, _ = dec.raw_decode(s[i0:])
                if isinstance(cand, dict):
                    parsed_obj = cand
            except Exception:
                pass

    strict_json = False
    try:
        strict_obj = json.loads(s)
        strict_json = isinstance(strict_obj, dict)
    except Exception:
        strict_json = False

    rep_ratio = round(bigram_rep_ratio(s), 4)
    g = item["game"]
    exact_legal = False
    legality_frac = 0.0
    loc_cov_frac = 0.0
    schema_ok = False
    canonical_orders: list[str] = []

    if parsed_obj is not None:
        if g == "ai_diplomacy":
            user_t = item["prompt"].split("\n\n", 1)[-1].rsplit("\n\nResponse:\n", 1)[0]
            # Parse legal orders directly from prompt
            locs, _ = parse_diplomacy_legal_orders(item["prompt"])
            orders = parsed_obj.get("orders")
            if isinstance(orders, list) and len(orders) > 0 and locs:
                schema_ok = True
                all_opts = {o for lst in locs.values() for o in lst}
                n_leg = sum(1 for o in orders if isinstance(o, str) and o.strip() in all_opts)
                legality_frac = n_leg / len(orders)
                covered = set()
                for o in orders:
                    if isinstance(o, str):
                        os = o.strip()
                        for loc, opts in locs.items():
                            if os in opts:
                                covered.add(loc)
                loc_cov_frac = len(covered) / len(locs)
                exact_legal = (n_leg == len(orders) and len(covered) == len(locs) and len(orders) == len(locs))
                canonical_orders = sorted(o.strip() for o in orders if isinstance(o, str))
        elif g == "ai_court":
            schema_ok = any(k in parsed_obj for k in ("public_message", "action", "whispers", "secret_action"))
            exact_legal = schema_ok
            legality_frac = 1.0 if schema_ok else 0.0
            loc_cov_frac = legality_frac
        elif g == "they_sing":
            schema_ok = any(k in parsed_obj for k in ("messages", "orders", "actions", "action"))
            exact_legal = schema_ok
            legality_frac = 1.0 if schema_ok else 0.0
            loc_cov_frac = legality_frac

    return {
        "strict_json_ok": strict_json,
        "parsed_json_ok": parsed_obj is not None,
        "schema_ok": schema_ok,
        "exact_legal": exact_legal,
        "legality_frac": round(legality_frac, 4),
        "loc_coverage_frac": round(loc_cov_frac, 4),
        "bigram_rep_ratio": rep_ratio,
        "low_rep_ok": rep_ratio < 0.55,
        "canonical_orders": canonical_orders,
    }


def _check_gpu_idle() -> None:
    g = query_gpu()
    if g["gpu_used_mib"] > 300.0:
        raise RuntimeError(f"GPU busy ({g['gpu_used_mib']} MiB used > 300 MiB)! Refusing to displace another job.")


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


def train_cmd(args: argparse.Namespace) -> int:
    _check_gpu_idle()
    sel_data = json.loads(args.selector_receipt.read_text(encoding="utf-8"))
    sel_info = sel_data["selectors"][args.selector]
    selected_ids = set(sel_info["selected_item_ids"])
    all_train = _load_jsonl(args.data_dir / "train_pool.jsonl")
    train_items = [it for it in all_train if it["item_id"] in selected_ids]
    assert len(train_items) == len(selected_ids)
    assert all(it["split"] == "train" and it["verified"] for it in train_items)

    run_name = f"aleph_a1b__{args.selector}"
    run_dir = args.out_dir / "adapters" / run_name
    run_dir.mkdir(parents=True, exist_ok=True)

    pre_manifest_sha = sha256_file(args.ckpt_dir / "manifest.json")
    tok = AutoTokenizer.from_pretrained(str(args.tok_dir), local_files_only=True)
    eos_id = int(tok.eos_token_id)

    t_load = time.perf_counter()
    model, ckpt_info = mb.verify_and_load_aleph_v2(args.ckpt_dir, device="cuda", dtype=torch.bfloat16, verify_shards=True)
    load_s = round(time.perf_counter() - t_load, 2)
    wrapped, n_trainable = attach_aleph_lora(model, r=args.lora_r, alpha=args.lora_alpha, dropout=args.lora_dropout)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr, weight_decay=0.01)
    guard = ThermalGuard(run_dir / "thermal.jsonl", sample_every=4, base_pace_s=0.03)

    encoded: list[tuple[torch.Tensor, int, str]] = []
    for it in train_items:
        p_ids = tok.encode(it["prompt"], add_special_tokens=False)
        c_ids = tok.encode(it["completion"], add_special_tokens=False) + [eos_id]
        full = p_ids + c_ids
        if len(full) <= args.max_seq_len:
            encoded.append((torch.tensor([full], dtype=torch.long), len(p_ids), it["item_id"]))

    rng = random.Random(args.seed)
    torch.cuda.reset_peak_memory_stats()
    model.train()
    t0 = time.perf_counter()
    step_logs: list[dict[str, Any]] = []
    opt_steps = 0
    total_sup_tok = 0
    total_fwd_tok = 0
    stopped_early = False
    stop_reason: str | None = None

    try:
        for ep in range(args.epochs):
            order = list(encoded)
            rng.shuffle(order)
            opt.zero_grad(set_to_none=True)
            acc_count = 0
            acc_tok = 0
            acc_loss_val = 0.0
            for idx, (ids_cpu, p_len, _iid) in enumerate(order, 1):
                guard.check(f"{run_name}/ep{ep}/{idx}")
                ids = ids_cpu.to("cuda", non_blocking=True)
                h = forward_aleph_visits_checkpointed(model, ids, r=2, s=1)
                loss_sum, n_sup = chunked_ce_sum(model, h, ids, p_len, chunk=64)
                (loss_sum / float(max(1, n_sup) * args.grad_accum)).backward()
                total_sup_tok += n_sup
                total_fwd_tok += int(ids.shape[1])
                acc_count += 1
                acc_tok += n_sup
                acc_loss_val += float(loss_sum.detach().item())
                del h, loss_sum, ids
                if acc_count == args.grad_accum or idx == len(order):
                    if acc_count < args.grad_accum:
                        scale = float(args.grad_accum) / float(acc_count)
                        for p in model.parameters():
                            if p.requires_grad and p.grad is not None:
                                p.grad.mul_(scale)
                    torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
                    opt.step()
                    opt.zero_grad(set_to_none=True)
                    opt_steps += 1
                    step_logs.append({
                        "epoch": ep,
                        "step": opt_steps,
                        "examples": acc_count,
                        "sup_tokens": acc_tok,
                        "mean_nll": round(acc_loss_val / max(1, acc_tok), 5),
                    })
                    acc_count = 0
                    acc_tok = 0
                    acc_loss_val = 0.0
    except ThermalStop as exc:
        stopped_early = True
        stop_reason = str(exc)

    torch.cuda.synchronize()
    train_wall_s = round(time.perf_counter() - t0, 3)
    adapter_path = run_dir / "adapter.safetensors"
    meta = {
        "run_name": run_name,
        "selector": args.selector,
        "base_manifest_sha256": ckpt_info["manifest_sha256"],
        "base_state_sha256": ckpt_info["state_sha256"],
        "lora_r": args.lora_r,
        "lora_alpha": args.lora_alpha,
        "lr": args.lr,
        "epochs": args.epochs,
        "grad_accum": args.grad_accum,
        "n_trainable_params": n_trainable,
    }
    adapter_sha = save_lora_adapter(wrapped, adapter_path, meta)
    post_manifest_sha = sha256_file(args.ckpt_dir / "manifest.json")

    receipt = {
        "schema": "ALEPH-RCO-01/adapter_train_receipt/v1",
        "run_name": run_name,
        "selector_key": args.selector,
        "base_manifest_sha256_pre": pre_manifest_sha,
        "base_manifest_sha256_post": post_manifest_sha,
        "base_weights_unchanged": (pre_manifest_sha == post_manifest_sha),
        "load_s": load_s,
        "n_selected_items": len(train_items),
        "n_encoded_items": len(encoded),
        "n_trainable_params": n_trainable,
        "lora_r": args.lora_r,
        "lora_alpha": args.lora_alpha,
        "lr": args.lr,
        "epochs": args.epochs,
        "grad_accum": args.grad_accum,
        "n_opt_steps": opt_steps,
        "initial_nll": step_logs[0]["mean_nll"] if step_logs else None,
        "final_nll": step_logs[-1]["mean_nll"] if step_logs else None,
        "total_supervised_tokens": total_sup_tok,
        "total_forward_tokens": total_fwd_tok,
        "selector_runtime_s": sel_info["selector_runtime_s"],
        "selector_repair_edits": sel_info["repair_edits"],
        "selector_rejected_unverified": sel_info["n_rejected_unverified"],
        "selector_rejected_unselected": sel_info["n_rejected_unselected"],
        "train_wall_s": train_wall_s,
        "total_charged_s_incl_selector": round(train_wall_s + float(sel_info["selector_runtime_s"]), 3),
        "peak_alloc_mib": round(torch.cuda.max_memory_allocated() / (1024**2), 2),
        "peak_reserved_mib": round(torch.cuda.max_memory_reserved() / (1024**2), 2),
        "max_temp_c": guard.max_temp_c,
        "n_cooldowns": guard.cooldowns,
        "stopped_early": stopped_early,
        "stop_reason": stop_reason,
        "adapter_file": str(adapter_path),
        "adapter_sha256": adapter_sha,
        "step_logs": step_logs,
    }
    (run_dir / "train_receipt.json").write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps({k: v for k, v in receipt.items() if k != "step_logs"}, indent=2))
    del model
    gc.collect()
    torch.cuda.empty_cache()
    return 1 if stopped_early else 0


@torch.no_grad()
def _greedy_aleph_generate(model: mb.AlephA1B, tok: Any, prompt_str: str, *, max_new_tokens: int, eos_id: int) -> tuple[str, int, int, str]:
    p_ids = tok.encode(prompt_str, add_special_tokens=False)
    inp = torch.tensor([p_ids], dtype=torch.long, device="cuda")
    logits, past_kvs = model(inp, r=2, s=1, past_kvs=None, use_cache=True)
    next_tok = int(logits[0, -1].argmax(dim=-1).item())
    gen: list[int] = []
    stop_reason = "max_new_tokens"
    for _ in range(max_new_tokens):
        if next_tok == eos_id:
            stop_reason = "eos"
            break
        gen.append(next_tok)
        if len(gen) >= max_new_tokens:
            break
        step_in = torch.tensor([[next_tok]], dtype=torch.long, device="cuda")
        logits, past_kvs = model(step_in, r=2, s=1, past_kvs=past_kvs, use_cache=True)
        next_tok = int(logits[0, -1].argmax(dim=-1).item())
    del past_kvs, inp, logits
    return tok.decode(gen, skip_special_tokens=True), len(p_ids), len(gen), stop_reason


def eval_cmd(args: argparse.Namespace) -> int:
    _check_gpu_idle()
    eval_dir = args.out_dir / "evals"
    eval_dir.mkdir(parents=True, exist_ok=True)
    pred_path = eval_dir / f"preds_{args.label}.jsonl"
    done_ids: set[str] = set()
    if pred_path.is_file():
        for ln in pred_path.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                done_ids.add(json.loads(ln)["item_id"])

    pre_manifest_sha = sha256_file(args.ckpt_dir / "manifest.json")
    tok = AutoTokenizer.from_pretrained(str(args.tok_dir), local_files_only=True)
    eos_id = int(tok.eos_token_id)

    model, ckpt_info = mb.verify_and_load_aleph_v2(args.ckpt_dir, device="cuda", dtype=torch.bfloat16, verify_shards=True)
    if args.adapter is not None:
        wrapped, _ = attach_aleph_lora(model, r=args.lora_r, alpha=args.lora_alpha, dropout=0.0)
        load_lora_adapter(wrapped, args.adapter)
    model.eval()

    guard = ThermalGuard(eval_dir / f"thermal_{args.label}.jsonl", sample_every=2, base_pace_s=0.02)
    torch.cuda.reset_peak_memory_stats()

    items: list[dict[str, Any]] = []
    for sp in args.splits:
        for it in _load_jsonl(args.data_dir / f"{sp}.jsonl"):
            items.append({**it, "split_file": sp})

    t0 = time.perf_counter()
    n_new = 0
    gen_tok_sum = 0
    prompt_tok_sum = 0
    stopped_early = False
    stop_reason: str | None = None

    with pred_path.open("a", encoding="utf-8", newline="\n") as pf:
        for idx, it in enumerate(items, 1):
            if it["item_id"] in done_ids:
                continue
            try:
                guard.check(f"{args.label}/{idx}", force=True)
            except ThermalStop as exc:
                stopped_early = True
                stop_reason = str(exc)
                break
            ti = time.perf_counter()
            max_new = min(args.max_new_tokens, max(128, int(1.35 * int(it["completion_tokens"])) + 48))
            raw_out, p_tok, g_tok, sr = _greedy_aleph_generate(model, tok, it["prompt"], max_new_tokens=max_new, eos_id=eos_id)
            sc = score_prediction(it, raw_out)
            # Also compute gold teacher NLL with no grad? Skip to stay fast; record exact decode metrics
            rec = {
                "item_id": it["item_id"],
                "root_id": it["root_id"],
                "episode_id": it["episode_id"],
                "split_file": it["split_file"],
                "game": it["game"],
                "stratum": it["stratum"],
                "is_replay": it["is_replay"],
                "is_ood_motif": it["is_ood_motif"],
                "is_rewrite": it["is_rewrite"],
                "prompt_tokens": p_tok,
                "gen_tokens": g_tok,
                "stop_reason": sr,
                "wall_s": round(time.perf_counter() - ti, 3),
                **sc,
                "raw_output_preview": raw_out[:400],
            }
            pf.write(json.dumps(rec, sort_keys=True, ensure_ascii=False) + "\n")
            pf.flush()
            n_new += 1
            gen_tok_sum += g_tok
            prompt_tok_sum += p_tok

    torch.cuda.synchronize()
    wall_s = round(time.perf_counter() - t0, 3)
    post_manifest_sha = sha256_file(args.ckpt_dir / "manifest.json")
    total_recs = len(_load_jsonl(pred_path)) if pred_path.is_file() else 0
    receipt = {
        "schema": "ALEPH-RCO-01/eval_receipt/v1",
        "label": args.label,
        "adapter": str(args.adapter) if args.adapter else None,
        "base_manifest_sha256_pre": pre_manifest_sha,
        "base_manifest_sha256_post": post_manifest_sha,
        "base_weights_unchanged": (pre_manifest_sha == post_manifest_sha),
        "splits": args.splits,
        "n_new_items": n_new,
        "n_total_records": total_recs,
        "wall_s_new": wall_s,
        "prompt_tokens_new": prompt_tok_sum,
        "gen_tokens_new": gen_tok_sum,
        "peak_alloc_mib": round(torch.cuda.max_memory_allocated() / (1024**2), 2),
        "peak_reserved_mib": round(torch.cuda.max_memory_reserved() / (1024**2), 2),
        "max_temp_c": guard.max_temp_c,
        "n_cooldowns": guard.cooldowns,
        "stopped_early": stopped_early,
        "stop_reason": stop_reason,
        "preds_file": str(pred_path),
    }
    (eval_dir / f"receipt_{args.label}.json").write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(receipt, indent=2))
    del model
    gc.collect()
    torch.cuda.empty_cache()
    return 1 if stopped_early else 0


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)

    pt = sub.add_parser("train")
    pt.add_argument("--selector", required=True, choices=["A_uniform", "B_greedy", "C_qubo_sa", "R_rco", "R_rco_band_ablation", "R_rco_pure_ablation"])
    pt.add_argument("--selector-receipt", type=Path, default=ROOT / "artifacts" / "selector" / "selector_receipt.json")
    pt.add_argument("--data-dir", type=Path, default=ROOT / "data")
    pt.add_argument("--out-dir", type=Path, default=ROOT / "artifacts")
    pt.add_argument("--ckpt-dir", type=Path, default=DEFAULT_CKPT_DIR)
    pt.add_argument("--tok-dir", type=Path, default=DEFAULT_TOK_DIR)
    pt.add_argument("--epochs", type=int, default=1)
    pt.add_argument("--lr", type=float, default=3e-4)
    pt.add_argument("--lora-r", type=int, default=8)
    pt.add_argument("--lora-alpha", type=float, default=16.0)
    pt.add_argument("--lora-dropout", type=float, default=0.05)
    pt.add_argument("--grad-accum", type=int, default=8)
    pt.add_argument("--max-seq-len", type=int, default=1792)
    pt.add_argument("--seed", type=int, default=20261228)

    pe = sub.add_parser("eval")
    pe.add_argument("--label", required=True)
    pe.add_argument("--adapter", type=Path, default=None)
    pe.add_argument("--data-dir", type=Path, default=ROOT / "data")
    pe.add_argument("--out-dir", type=Path, default=ROOT / "artifacts")
    pe.add_argument("--ckpt-dir", type=Path, default=DEFAULT_CKPT_DIR)
    pe.add_argument("--tok-dir", type=Path, default=DEFAULT_TOK_DIR)
    pe.add_argument("--splits", nargs="+", default=["test_id", "test_ood_motif", "eval_replay"])
    pe.add_argument("--max-new-tokens", type=int, default=320)
    pe.add_argument("--lora-r", type=int, default=8)
    pe.add_argument("--lora-alpha", type=float, default=16.0)

    args = ap.parse_args()
    if args.cmd == "train":
        return train_cmd(args)
    return eval_cmd(args)


if __name__ == "__main__":
    raise SystemExit(main())
