#!/usr/bin/env python3
"""Part A: 3-seed RTX 3050 algorithmic length-generalization sanity check (2612.nnt-style).

Tasks:
  - binary addition (LSB-first A+B=S): train L in {4..8}, OOD L in {12, 16, 20}.
  - base-4 sorting:                    train L in {6..12}, OOD L in {16, 24, 32, 48}.

Fairness controls:
  - Exact matched C * T = 64 shared-block calls across ALL 7 arms.
  - Symmetric residual_scale=0.7071 AND 4-point deep supervision across ALL 7 arms.
  - Direct controls for: disconnected cells (2x4 and 4x4), readout mode (mean vs top_row vs cell_role).
  - Exact whole-sequence match accuracy (`whole_seq_acc`) as primary metric + `elem_acc` secondary
    + per-length degradation curves + paired sample bootstrap (B=5000) & Holm-Bonferroni correction.
"""
from __future__ import annotations

import json
import math
import random
import subprocess
import sys
import time
from collections import defaultdict
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.algo_tasks import build_algo_splits, collate_algo  # noqa: E402
from src.nnt02_models import NNT02Model, compute_cost_ledger, default_sup_ticks  # noqa: E402

LOCAL_TZ = timezone(timedelta(hours=8))


def holm_bonferroni(p_values: dict[str, float]) -> dict[str, float]:
    items = sorted(p_values.items(), key=lambda kv: kv[1])
    m = len(items)
    out: dict[str, float] = {}
    rmax = 0.0
    for idx, (k, p) in enumerate(items):
        rmax = max(rmax, min(1.0, (m - idx) * p))
        out[k] = round(rmax, 6)
    return out


def paired_bootstrap(sa: dict[str, float], sb: dict[str, float], *, n_boot: int = 5000, seed: int = 20261231) -> dict[str, Any]:
    keys = sorted(set(sa) & set(sb))
    if not keys:
        return {"n": 0, "delta_b_minus_a": None, "ci95": None, "p_signflip": 1.0}
    va = np.asarray([sa[k] for k in keys], dtype=np.float64)
    vb = np.asarray([sb[k] for k in keys], dtype=np.float64)
    diffs = vb - va
    obs = float(np.mean(diffs))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(keys), size=(n_boot, len(keys)))
    lo, hi = np.percentile(np.mean(diffs[idx], axis=1), [2.5, 97.5])
    signs = rng.choice([-1.0, 1.0], size=(n_boot, len(keys)))
    perm = np.mean(signs * diffs[None, :], axis=1)
    p = float((np.sum(np.abs(perm) >= abs(obs) - 1e-12) + 1) / (n_boot + 1))
    return {
        "n": len(keys),
        "mean_a": round(float(np.mean(va)), 5),
        "mean_b": round(float(np.mean(vb)), 5),
        "delta_b_minus_a": round(obs, 5),
        "ci95": [round(float(lo), 5), round(float(hi), 5)],
        "p_signflip": round(p, 6),
    }


def query_gpu() -> tuple[float, float]:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used,temperature.gpu", "--format=csv,noheader,nounits"],
            stderr=subprocess.DEVNULL, text=True, timeout=10,
        ).strip()
        u, t = [float(x.strip()) for x in out.splitlines()[0].split(",")]
        return u, t
    except Exception:
        return -1.0, -1.0


@torch.no_grad()
def eval_algo(model: NNT02Model, items: list[dict[str, Any]], in_dim: int, device: torch.device, batch_size: int = 64) -> tuple[dict[str, Any], dict[str, float]]:
    model.eval()
    whole: list[float] = []
    elem_ok = elem_tot = 0
    by_len: dict[str, list[float]] = defaultdict(list)
    per_id: dict[str, float] = {}
    for s in range(0, len(items), batch_size):
        chunk = items[s : s + batch_size]
        b = collate_algo(chunk, in_dim)
        tl, _ = model(
            torch.tensor(b["x"], device=device),
            torch.tensor(b["bias_type"], device=device),
            torch.tensor(b["valid_mask"], device=device),
        )
        preds = tl.argmax(dim=-1).cpu().numpy()
        for bi, it in enumerate(chunk):
            L = it["length"]
            p = preds[bi, :L]
            t = it["target"]
            matches = (p == t)
            ok = float(bool(np.all(matches)))
            whole.append(ok)
            elem_ok += int(np.sum(matches))
            elem_tot += L
            key_l = str(it.get("nbits", L))
            by_len[key_l].append(ok)
            per_id[it["id"]] = ok
    return (
        {
            "n": len(items),
            "whole_seq_acc": round(float(np.mean(whole)), 4),
            "elem_acc": round(elem_ok / max(1, elem_tot), 4),
            "by_len_whole_seq": {k: round(float(np.mean(v)), 4) for k, v in sorted(by_len.items(), key=lambda kv: int(kv[0]))},
        },
        per_id,
    )


def run_one(
    task: str,
    arm: dict[str, Any],
    seed: int,
    sp: dict[str, Any],
    device: torch.device,
    *,
    d_model: int = 64,
    n_heads: int = 4,
    epochs: int = 25,
    batch_size: int = 64,
    lr: float = 2e-3,
) -> dict[str, Any]:
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    rng = random.Random(seed)
    model = NNT02Model(
        in_dim=sp["in_dim"],
        num_bias_types=sp["num_bias_types"],
        out_classes=sp["out_classes"],
        arch=arm["arch"],
        d_model=d_model,
        n_heads=n_heads,
        rows=arm["rows"],
        cols=arm["cols"],
        ticks=arm["ticks"],
        comm_rank=arm["comm_rank"],
        grid_mode=arm.get("grid_mode", "layered"),
        readout_mode=arm.get("readout_mode", "top_row"),
        residual_scale=0.7071,
        has_global_head=False,
    ).to(device)
    sup_ticks = default_sup_ticks(model.ticks, n_sup=4)
    ledger = compute_cost_ledger(model, seq_len=16, batch_size=batch_size, dtype_bytes=4)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    total_steps = epochs * math.ceil(len(sp["train"]) / batch_size)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, total_steps), eta_min=lr * 0.05)

    torch.cuda.reset_peak_memory_stats(device)
    t0 = time.perf_counter()
    train_items = list(sp["train"])
    loss_first = loss_last = 0.0
    max_temp = 0.0
    for ep in range(epochs):
        model.train()
        rng.shuffle(train_items)
        ep_loss = 0.0
        nb = 0
        for s in range(0, len(train_items), batch_size):
            b = collate_algo(train_items[s : s + batch_size], sp["in_dim"])
            x = torch.tensor(b["x"], device=device)
            bt = torch.tensor(b["bias_type"], device=device)
            vm = torch.tensor(b["valid_mask"], device=device)
            tgt = torch.tensor(b["targets"], device=device)
            outs = model(x, bt, vm, sup_ticks=sup_ticks)
            assert isinstance(outs, list)
            ws = [float(i + 1) for i in range(len(outs))]
            wsum = sum(ws)
            loss = torch.zeros((), device=device)
            for w, (tl, _) in zip(ws, outs):
                loss = loss + (w / wsum) * F.cross_entropy(tl.reshape(-1, tl.shape[-1]), tgt.reshape(-1), ignore_index=-100)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            ep_loss += float(loss.item())
            nb += 1
        avg = ep_loss / max(1, nb)
        if ep == 0:
            loss_first = avg
        loss_last = avg
        if (ep + 1) % 10 == 0:
            _, temp = query_gpu()
            max_temp = max(max_temp, temp)
            if temp >= 86.0:
                time.sleep(8.0)

    torch.cuda.synchronize(device)
    wall_s = round(time.perf_counter() - t0, 2)
    peak_mib = round(torch.cuda.max_memory_reserved(device) / (1024**2), 2)
    evals: dict[str, Any] = {}
    per_item: dict[str, dict[str, float]] = {}
    for sn in ("test_id", "test_ood_length"):
        agg, pmap = eval_algo(model, sp[sn], sp["in_dim"], device, batch_size=batch_size)
        evals[sn] = agg
        per_item[sn] = pmap

    del model, opt, sched
    torch.cuda.empty_cache()
    return {
        "task": task,
        "arm": arm["name"],
        "seed": seed,
        "sup_ticks": list(sup_ticks),
        "ledger": ledger,
        "train_wall_s": wall_s,
        "peak_reserved_mib": peak_mib,
        "max_temp_c": max_temp,
        "loss_first": round(loss_first, 4),
        "loss_last": round(loss_last, 4),
        "evals": evals,
        "per_item": per_item,
    }


def main() -> int:
    used, temp = query_gpu()
    if used > 300.0:
        raise RuntimeError(f"GPU busy ({used} MiB > 300 MiB)")
    device = torch.device("cuda")
    out_path = ROOT / "artifacts" / "algo_sweep_receipt.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"[START] NNT-02 Algo Sweep @ {datetime.now(LOCAL_TZ).isoformat()} (gpu_used={used} MiB, temp={temp}C)", flush=True)

    arms = [
        {"name": "serial_trm_ds_1x1_T64", "arch": "serial_trm", "rows": 2, "cols": 4, "ticks": 8, "comm_rank": 0, "grid_mode": "layered", "readout_mode": "mean"},
        {"name": "nnt_disc_2x4_T8_top", "arch": "nnt_disconnected", "rows": 2, "cols": 4, "ticks": 8, "comm_rank": 0, "grid_mode": "layered", "readout_mode": "top_row"},
        {"name": "nnt_lowrank_2x4_T8_r16_mean", "arch": "nnt_lowrank", "rows": 2, "cols": 4, "ticks": 8, "comm_rank": 16, "grid_mode": "layered", "readout_mode": "mean"},
        {"name": "nnt_lowrank_2x4_T8_r16_top", "arch": "nnt_lowrank", "rows": 2, "cols": 4, "ticks": 8, "comm_rank": 16, "grid_mode": "layered", "readout_mode": "top_row"},
        {"name": "nnt_lowrank_2x4_T8_r16_role", "arch": "nnt_lowrank", "rows": 2, "cols": 4, "ticks": 8, "comm_rank": 16, "grid_mode": "layered", "readout_mode": "cell_role"},
        {"name": "nnt_disc_4x4_T4_top", "arch": "nnt_disconnected", "rows": 4, "cols": 4, "ticks": 4, "comm_rank": 0, "grid_mode": "layered", "readout_mode": "top_row"},
        {"name": "nnt_lowrank_4x4_T4_r16_top", "arch": "nnt_lowrank", "rows": 4, "cols": 4, "ticks": 4, "comm_rank": 16, "grid_mode": "layered", "readout_mode": "top_row"},
    ]
    seeds = (101, 202, 303)
    tasks = ("addition", "sorting")
    pairs = [
        ("nnt_disc_2x4_T8_top", "nnt_lowrank_2x4_T8_r16_top"),
        ("nnt_disc_4x4_T4_top", "nnt_lowrank_4x4_T4_r16_top"),
        ("nnt_lowrank_2x4_T8_r16_mean", "nnt_lowrank_2x4_T8_r16_top"),
        ("nnt_lowrank_2x4_T8_r16_mean", "nnt_lowrank_2x4_T8_r16_role"),
        ("serial_trm_ds_1x1_T64", "nnt_lowrank_2x4_T8_r16_top"),
        ("serial_trm_ds_1x1_T64", "nnt_lowrank_4x4_T4_r16_top"),
        ("serial_trm_ds_1x1_T64", "nnt_disc_2x4_T8_top"),
    ]

    all_results: dict[str, Any] = {}
    for task in tasks:
        sp = build_algo_splits(task, n_train=2048, n_id=256, n_ood=256)
        runs = []
        for arm in arms:
            for sd in seeds:
                rec = run_one(task, arm, sd, sp, device)
                runs.append(rec)
                print(
                    f"  [{task:8s} | {arm['name']:28s} s={sd}] wall={rec['train_wall_s']:5.1f}s "
                    f"peak={rec['peak_reserved_mib']:5.0f}M loss={rec['loss_last']:.3f} "
                    f"id_wsl={rec['evals']['test_id']['whole_seq_acc']:.3f} "
                    f"ood_wsl={rec['evals']['test_ood_length']['whole_seq_acc']:.3f} "
                    f"ood_el={rec['evals']['test_ood_length']['elem_acc']:.3f}",
                    flush=True,
                )
        by_arm: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for r in runs:
            by_arm[r["arm"]].append(r)
        summary: dict[str, Any] = {}
        item_means: dict[str, dict[str, dict[str, float]]] = {}
        for name, lst in by_arm.items():
            item_means[name] = {}
            es: dict[str, Any] = {}
            for sn in ("test_id", "test_ood_length"):
                wvals = [x["evals"][sn]["whole_seq_acc"] for x in lst]
                evals_el = [x["evals"][sn]["elem_acc"] for x in lst]
                len_keys = sorted(lst[0]["evals"][sn]["by_len_whole_seq"].keys(), key=int)
                by_len_m = {
                    lk: round(float(np.mean([x["evals"][sn]["by_len_whole_seq"][lk] for x in lst])), 4)
                    for lk in len_keys
                }
                es[sn] = {
                    "whole_seq_acc": {"mean": round(float(np.mean(wvals)), 4), "std": round(float(np.std(wvals, ddof=1)), 4)},
                    "elem_acc": {"mean": round(float(np.mean(evals_el)), 4), "std": round(float(np.std(evals_el, ddof=1)), 4)},
                    "by_len_whole_seq_mean": by_len_m,
                }
                iks = lst[0]["per_item"][sn].keys()
                item_means[name][sn] = {ik: float(np.mean([x["per_item"][sn][ik] for x in lst])) for ik in iks}
            summary[name] = {
                "ledger": lst[0]["ledger"],
                "sup_ticks": lst[0]["sup_ticks"],
                "mean_train_wall_s": round(float(np.mean([x["train_wall_s"] for x in lst])), 2),
                "max_peak_reserved_mib": round(max(x["peak_reserved_mib"] for x in lst), 2),
                "mean_loss_last": round(float(np.mean([x["loss_last"] for x in lst])), 4),
                "evals": es,
            }
        contrasts: dict[str, Any] = {}
        holm: dict[str, dict[str, float]] = {}
        for sn in ("test_id", "test_ood_length"):
            pm: dict[str, float] = {}
            for a, b in pairs:
                k = f"{b}_minus_{a}__{sn}"
                c = paired_bootstrap(item_means[a][sn], item_means[b][sn])
                contrasts[k] = c
                pm[k] = c["p_signflip"]
            holm[sn] = holm_bonferroni(pm)
        all_results[task] = {
            "summary_by_arm": summary,
            "paired_contrasts_whole_seq_acc": contrasts,
            "holm_adjusted_p": holm,
            "runs": [{k: v for k, v in r.items() if k != "per_item"} for r in runs],
        }
        payload = {
            "schema": "STAGECRAFT-NNT-02/algo_sweep/v1",
            "updated_local": datetime.now(LOCAL_TZ).isoformat(),
            "device": "cuda (RTX 3050 Laptop 4GB, FP32)",
            "config": {"d_model": 64, "n_heads": 4, "ff_mult": 4, "epochs": 25, "batch_size": 64, "lr": 2e-3, "seeds": list(seeds), "matched_block_calls": 64, "residual_scale": 0.7071, "symmetric_deep_sup": True},
            "split_sizes": {"train": 2048, "test_id": 256, "test_ood_length": 256},
            "tasks": all_results,
        }
        out_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
        print(f"  [SAVED] {task} -> {out_path}", flush=True)

    print("[DONE] Algo sweep complete.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
