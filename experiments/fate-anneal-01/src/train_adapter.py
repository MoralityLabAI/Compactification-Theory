#!/usr/bin/env python3
"""VRAM-safe matched-token-budget LoRA adapter trainer for RTX 3050 4 GiB.

Trains tiny pure-PyTorch LoRA adapters (r=8, alpha=16, shared across repeated physical visits!)
starting from the exact frozen parent checkpoint:
  - Strict pre == post base weight SHA-256 verification.
  - Batch size 1 + gradient accumulation + full per-visit activation checkpointing.
  - Chunked lm_head cross-entropy (chunk=64) over supervised completion tokens ONLY (zero
    full-sequence 248K vocab tensor!).
  - Exact matched training-token budget across selectors A_uniform, B_greedy, C_qubo_sa.
  - Safe checkpoint/stop under ThermalGuard pressure.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.dataset import load_split
from src.model_loader import (
    DEFAULT_LORA_TARGETS,
    ThermalGuard,
    ThermalStop,
    attach_lora,
    check_gpu_admission,
    cleanup_cuda,
    forward_visits_uncached,
    save_lora_adapter,
    sha256_file,
    verify_and_load_model,
)


def _chunked_completion_ce_sum(
    backbone: Any,
    h_pre_norm: torch.Tensor,
    target_ids: torch.Tensor,
    start_pred_idx: int,
    *,
    chunk: int = 64,
) -> tuple[torch.Tensor, int]:
    """Compute exact sum of cross-entropy over completion tokens with tiny peak VRAM."""
    # Next-token shift: position t predicts target_ids[0, t+1].
    # Completion tokens sit at target indices [start_pred_idx + 1 .. seq_len - 1],
    # predicted from hidden states [start_pred_idx .. seq_len - 2].
    seq_len = int(target_ids.shape[1])
    h_slice = h_pre_norm[:, start_pred_idx: seq_len - 1, :]  # [1, L_comp, D]
    t_slice = target_ids[0, start_pred_idx + 1: seq_len]       # [L_comp]
    L = int(t_slice.shape[0])
    total = torch.zeros((), device=h_pre_norm.device, dtype=torch.float32)
    for s in range(0, L, chunk):
        e = min(L, s + chunk)
        hc = backbone.model.norm(h_slice[:, s:e, :])
        logits = backbone.lm_head(hc)[0].float()  # [<=64, V]
        loss_c = F.cross_entropy(logits, t_slice[s:e], reduction="sum")
        total = total + loss_c
    return total, L


def train_adapter(
    arm_key: str,
    selector_key: str,
    data_dir: Path,
    selector_receipt_path: Path,
    out_dir: Path,
    *,
    epochs: int = 2,
    lr: float = 2.0e-4,
    lora_r: int = 8,
    lora_alpha: float = 16.0,
    lora_dropout: float = 0.05,
    grad_accum: int = 8,
    max_seq_len: int = 576,
    seed: int = 20261227,
    skip_admission: bool = False,
) -> dict[str, Any]:
    if not skip_admission:
        adm = check_gpu_admission()
        if not adm["admitted"]:
            raise RuntimeError(f"GPU admission failed: {adm}")

    sel_receipt = json.loads(selector_receipt_path.read_text(encoding="utf-8"))
    sel_info = sel_receipt["selectors"][selector_key]
    selected_ids = set(sel_info["selected_item_ids"])
    all_train = load_split(data_dir, "train_pool")
    train_items = [it for it in all_train if it["item_id"] in selected_ids]
    assert len(train_items) == len(selected_ids), f"Missing items: got {len(train_items)} vs {len(selected_ids)}"
    assert all(it["split"] == "train" and it["verified"] for it in train_items), "Unverified or non-train item blocked!"

    run_name = f"{arm_key}__{selector_key}"
    run_dir = out_dir / run_name
    run_dir.mkdir(parents=True, exist_ok=True)

    backbone, tok, sched, ver = verify_and_load_model(arm_key, device="cuda")
    eos_id = int(tok.eos_token_id) if tok.eos_token_id is not None else 248046
    wrapped, n_trainable = attach_lora(backbone, r=lora_r, alpha=lora_alpha, dropout=lora_dropout, targets=DEFAULT_LORA_TARGETS)
    lora_params = [p for p in backbone.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(lora_params, lr=lr, weight_decay=0.01)

    guard = ThermalGuard(run_dir / "thermal.jsonl", sample_every=4, base_pace_s=0.04)
    rng = random.Random(seed)

    # Pre-tokenize on CPU once (enforce max_seq_len without silently truncating answers!)
    encoded: list[tuple[torch.Tensor, int, str]] = []
    skipped_long = 0
    for it in train_items:
        p_ids = tok.encode(it["prompt"], add_special_tokens=True)
        c_ids = tok.encode(it["completion"], add_special_tokens=False) + [eos_id]
        full = p_ids + c_ids
        if len(full) > max_seq_len:
            skipped_long += 1
            continue
        encoded.append((torch.tensor([full], dtype=torch.long), len(p_ids) - 1, it["item_id"]))

    total_sup_tokens = 0
    total_fwd_tokens = 0
    step_logs: list[dict[str, Any]] = []
    t0 = time.perf_counter()
    stopped_early = False
    stop_reason = None
    backbone.train()

    try:
        opt.zero_grad(set_to_none=True)
        accum_tok = 0
        accum_count = 0
        accum_loss_val = 0.0
        opt_steps = 0

        for ep in range(epochs):
            order = list(range(len(encoded)))
            rng.shuffle(order)
            for idx_pos, ei in enumerate(order):
                ids_cpu, start_pred_idx, iid = encoded[ei]
                ids = ids_cpu.to("cuda", non_blocking=True)
                n_seq = int(ids.shape[1])
                n_comp = (n_seq - 1) - start_pred_idx
                guard.check(f"{run_name}/ep{ep}/{idx_pos}")

                h_pre, _ = forward_visits_uncached(backbone, sched, ids, use_checkpoint=True)
                loss_sum, n_c = _chunked_completion_ce_sum(backbone, h_pre, ids, start_pred_idx, chunk=64)
                # Scale by mean-token factor (~1/(grad_accum*120)) for stable LR independent of exact example length
                (loss_sum / max(1.0, float(grad_accum * 120))).backward()

                accum_loss_val += float(loss_sum.item())
                accum_tok += n_c
                accum_count += 1
                total_sup_tokens += n_c
                total_fwd_tokens += n_seq

                is_last = (ep == epochs - 1 and idx_pos == len(order) - 1)
                if accum_count >= grad_accum or is_last:
                    torch.nn.utils.clip_grad_norm_(lora_params, 1.0)
                    opt.step()
                    opt.zero_grad(set_to_none=True)
                    opt_steps += 1
                    mean_nll = accum_loss_val / max(1, accum_tok)
                    step_logs.append({
                        "step": opt_steps, "epoch": ep, "examples": accum_count,
                        "sup_tokens": accum_tok, "mean_nll": round(mean_nll, 5),
                    })
                    accum_loss_val = 0.0
                    accum_tok = 0
                    accum_count = 0
    except ThermalStop as exc:
        stopped_early = True
        stop_reason = str(exc)

    wall_s = time.perf_counter() - t0
    peak_alloc = float(torch.cuda.max_memory_allocated() / (1024 ** 2)) if torch.cuda.is_available() else 0.0
    peak_res = float(torch.cuda.max_memory_reserved() / (1024 ** 2)) if torch.cuda.is_available() else 0.0
    post_sha = sha256_file(Path(ver["weights_path"]))
    assert post_sha == ver["weights_sha256"], f"Base weights mutated! {post_sha}"

    receipt = {
        "schema": "FATE-ANNEAL-01/adapter_train_receipt/v1",
        "run_name": run_name,
        "arm_key": arm_key,
        "selector_key": selector_key,
        "schedule_arm": sched["arm"],
        "num_visits": sched["num_visits"],
        "weights_sha256_pre": ver["weights_sha256"],
        "weights_sha256_post": post_sha,
        "base_weights_unchanged": True,
        "lora_r": lora_r,
        "lora_alpha": lora_alpha,
        "lora_dropout": lora_dropout,
        "lora_targets": list(DEFAULT_LORA_TARGETS),
        "n_trainable_params": n_trainable,
        "n_wrapped_modules": len(wrapped),
        "epochs": epochs,
        "lr": lr,
        "grad_accum": grad_accum,
        "max_seq_len": max_seq_len,
        "n_selected_items": len(train_items),
        "n_encoded_items": len(encoded),
        "n_skipped_long": skipped_long,
        "selector_runtime_s": sel_info["selector_runtime_s"],
        "selector_rejected_unverified": sel_info["n_rejected_unverified"],
        "selector_rejected_unselected": sel_info["n_rejected_unselected"],
        "total_supervised_tokens": total_sup_tokens,
        "total_forward_tokens": total_fwd_tokens,
        "total_executed_block_visits": total_fwd_tokens * sched["num_visits"],
        "train_wall_s": round(wall_s, 3),
        "total_charged_s_incl_selector": round(wall_s + float(sel_info["selector_runtime_s"]), 3),
        "peak_alloc_mib": round(peak_alloc, 2),
        "peak_reserved_mib": round(peak_res, 2),
        "max_temp_c": round(guard.max_temp_c, 1),
        "n_cooldowns": guard.cooldowns,
        "stopped_early": stopped_early,
        "stop_reason": stop_reason,
        "initial_nll": step_logs[0]["mean_nll"] if step_logs else None,
        "final_nll": step_logs[-1]["mean_nll"] if step_logs else None,
        "n_opt_steps": len(step_logs),
        "step_logs": step_logs,
        "adapter_file": str(run_dir / "adapter.safetensors"),
    }
    adapter_sha = save_lora_adapter(wrapped, run_dir / "adapter.safetensors", receipt)
    receipt["adapter_sha256"] = adapter_sha
    (run_dir / "train_receipt.json").write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")

    del opt, lora_params, backbone
    cleanup_cuda()
    return receipt


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True, choices=["stock_qwen08b", "30m_q1_ord", "30m_q2_ord"])
    ap.add_argument("--selector", required=True, choices=["A_uniform", "B_greedy", "C_qubo_sa", "R_rco", "R_rco_pure_ablation", "M_milp_linear_ref"])
    ap.add_argument("--data-dir", type=Path, default=ROOT / "data")
    ap.add_argument("--selector-receipt", type=Path, default=ROOT / "artifacts" / "selector" / "selector_receipt.json")
    ap.add_argument("--out-dir", type=Path, default=ROOT / "artifacts" / "adapters")
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--lr", type=float, default=2.0e-4)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--max-seq-len", type=int, default=576)
    ap.add_argument("--seed", type=int, default=20261227)
    ap.add_argument("--skip-admission", action="store_true")
    args = ap.parse_args()
    res = train_adapter(
        args.arm, args.selector, args.data_dir, args.selector_receipt, args.out_dir,
        epochs=args.epochs, lr=args.lr, grad_accum=args.grad_accum, max_seq_len=args.max_seq_len,
        seed=args.seed, skip_admission=args.skip_admission,
    )
    print(json.dumps({k: v for k, v in res.items() if k != "step_logs"}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
