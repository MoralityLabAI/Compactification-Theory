#!/usr/bin/env python3
"""Part B: Harder STAGECRAFT-NNT-02 confirmatory 3-seed RTX 3050 sweep.

Upgrades fixing ALL NNT-01 confounds:
  1. Harder puzzles: K=4, W in {2,3} (arity 3 and 4), G in {4,5} train -> {7,8,9,10} OOD length.
  2. Larger splits: n_train=2048, test_id=256, test_ood_length=256, test_ood_topology=256.
  3. Unconfounded OOD topology: `test_ood_topology` matches ID G in {4,5}, W in {2,3} on unseen motifs.
  4. Symmetric residual_scale=0.7071 AND 4-point deep supervision across ALL 6 arms.
  5. Higher tick budgets (C*T=64): 2x4 runs at T=8 and 4x4 runs at T=4 (never starved at T=2!).
  6. Asymmetric `cell_role` readout (and `top_row` 2612.nnt control) instead of symmetric mean pooling.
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

from src.nnt02_models import NNT02Model, compute_cost_ledger, default_sup_ticks  # noqa: E402
from src.stagecraft_nnt02_data import (  # noqa: E402
    K_FIXED,
    NODE_FEAT_DIM,
    NUM_EDGE_TYPES,
    build_all_splits,
    collate_stagecraft,
    score_legal_navigation,
)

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
def eval_split(model: NNT02Model, items: list[dict[str, Any]], device: torch.device, batch_size: int = 64) -> tuple[dict[str, Any], dict[str, float]]:
    model.eval()
    whole: list[float] = []
    sat: list[float] = []
    ham: list[float] = []
    tp = fp = fn = 0.0
    per_seed: dict[str, float] = {}
    by_g: dict[str, list[float]] = defaultdict(list)
    for s in range(0, len(items), batch_size):
        chunk = items[s : s + batch_size]
        b = collate_stagecraft(chunk)
        tl, gl = model(
            torch.tensor(b["x"], device=device),
            torch.tensor(b["bias_type"], device=device),
            torch.tensor(b["valid_mask"], device=device),
        )
        assert gl is not None
        pg = tl.argmax(dim=-1).cpu().numpy()
        pu = gl.argmax(dim=-1).cpu().numpy()
        for bi, it in enumerate(chunk):
            G = it["G"]
            sc = score_legal_navigation(it, pg[bi, :G].tolist(), int(pu[bi]))
            whole.append(sc["whole_seq_legal"])
            sat.append(sc["constraint_sat_rate"])
            ham.append(sc["hamming_gate_acc"])
            tp += sc["unsat_tp"]
            fp += sc["unsat_fp"]
            fn += sc["unsat_fn"]
            per_seed[str(it["seed"])] = sc["whole_seq_legal"]
            by_g[str(G)].append(sc["whole_seq_legal"])
    f1 = (2.0 * tp) / max(1.0, 2.0 * tp + fp + fn)
    return (
        {
            "n": len(items),
            "whole_seq_legal": round(float(np.mean(whole)), 4),
            "constraint_sat_rate": round(float(np.mean(sat)), 4),
            "hamming_gate_acc": round(float(np.mean(ham)), 4),
            "unsat_f1": round(float(f1), 4),
            "by_G_whole_seq_legal": {k: round(float(np.mean(v)), 4) for k, v in sorted(by_g.items(), key=lambda kv: int(kv[0]))},
        },
        per_seed,
    )


def train_seed(
    arm: dict[str, Any],
    seed: int,
    splits: dict[str, list[dict[str, Any]]],
    device: torch.device,
    *,
    d_model: int = 96,
    n_heads: int = 4,
    epochs: int = 25,
    batch_size: int = 64,
    lr: float = 1.8e-3,
) -> dict[str, Any]:
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    rng = random.Random(seed)
    model = NNT02Model(
        in_dim=NODE_FEAT_DIM,
        num_bias_types=NUM_EDGE_TYPES,
        out_classes=K_FIXED,
        arch=arm["arch"],
        d_model=d_model,
        n_heads=n_heads,
        rows=arm["rows"],
        cols=arm["cols"],
        ticks=arm["ticks"],
        comm_rank=arm["comm_rank"],
        grid_mode=arm["grid_mode"],
        readout_mode=arm["readout_mode"],
        residual_scale=0.7071,
        has_global_head=True,
        global_classes=2,
    ).to(device)
    sup_ticks = default_sup_ticks(model.ticks, n_sup=4)
    ledger = compute_cost_ledger(model, seq_len=16, batch_size=batch_size, dtype_bytes=4)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    total_steps = epochs * math.ceil(len(splits["train"]) / batch_size)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, total_steps), eta_min=lr * 0.05)

    torch.cuda.reset_peak_memory_stats(device)
    t0 = time.perf_counter()
    train_items = list(splits["train"])
    loss_first = loss_last = 0.0
    max_temp = 0.0
    for ep in range(epochs):
        model.train()
        rng.shuffle(train_items)
        ep_loss = 0.0
        nb = 0
        for s in range(0, len(train_items), batch_size):
            b = collate_stagecraft(train_items[s : s + batch_size])
            x = torch.tensor(b["x"], device=device)
            bt = torch.tensor(b["bias_type"], device=device)
            vm = torch.tensor(b["valid_mask"], device=device)
            tgt = torch.tensor(b["targets"], device=device)
            un = torch.tensor(b["unsat"], device=device)
            max_g = tgt.shape[1]

            outs = model(x, bt, vm, sup_ticks=sup_ticks)
            assert isinstance(outs, list)
            ws = [float(i + 1) for i in range(len(outs))]
            wsum = sum(ws)
            loss = torch.zeros((), device=device)
            for w, (tl, gl) in zip(ws, outs):
                assert gl is not None
                g_l = F.cross_entropy(tl[:, :max_g, :].reshape(-1, tl.shape[-1]), tgt.reshape(-1), ignore_index=-100)
                u_l = F.cross_entropy(gl, un)
                loss = loss + (w / wsum) * (g_l + 0.5 * u_l)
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
    per_seed_map: dict[str, dict[str, float]] = {}
    for sn in ("test_id", "test_ood_length", "test_ood_topology"):
        agg, pmap = eval_split(model, splits[sn], device, batch_size=batch_size)
        evals[sn] = agg
        per_seed_map[sn] = pmap

    del model, opt, sched
    torch.cuda.empty_cache()
    return {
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
        "per_puzzle_whole_seq_legal": per_seed_map,
    }


def main() -> int:
    used, temp = query_gpu()
    if used > 300.0:
        raise RuntimeError(f"GPU busy ({used} MiB > 300 MiB)")
    device = torch.device("cuda")
    out_path = ROOT / "artifacts" / "stagecraft_nnt02_receipt.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"[START] STAGECRAFT-NNT-02 3-seed GPU sweep @ {datetime.now(LOCAL_TZ).isoformat()} (gpu_used={used} MiB, temp={temp}C)", flush=True)

    splits = build_all_splits(n_train=2048, n_test_id=256, n_test_ood_len=256, n_test_ood_topo=256)
    seeds = (101, 202, 303)
    arms = [
        {"name": "serial_trm_ds_1x1_T64", "arch": "serial_trm", "rows": 2, "cols": 4, "ticks": 8, "comm_rank": 0, "grid_mode": "layered", "readout_mode": "mean"},
        {"name": "nnt_disc_2x4_T8_role", "arch": "nnt_disconnected", "rows": 2, "cols": 4, "ticks": 8, "comm_rank": 0, "grid_mode": "layered", "readout_mode": "cell_role"},
        {"name": "nnt_lowrank_2x4_T8_r16_role", "arch": "nnt_lowrank", "rows": 2, "cols": 4, "ticks": 8, "comm_rank": 16, "grid_mode": "layered", "readout_mode": "cell_role"},
        {"name": "nnt_lowrank_2x4_T8_r16_top", "arch": "nnt_lowrank", "rows": 2, "cols": 4, "ticks": 8, "comm_rank": 16, "grid_mode": "layered", "readout_mode": "top_row"},
        {"name": "nnt_disc_4x4_T4_role", "arch": "nnt_disconnected", "rows": 4, "cols": 4, "ticks": 4, "comm_rank": 0, "grid_mode": "layered", "readout_mode": "cell_role"},
        {"name": "nnt_lowrank_4x4_T4_r16_role", "arch": "nnt_lowrank", "rows": 4, "cols": 4, "ticks": 4, "comm_rank": 16, "grid_mode": "layered", "readout_mode": "cell_role"},
    ]
    runs = []
    for arm in arms:
        for sd in seeds:
            rec = train_seed(arm, sd, splits, device)
            runs.append(rec)
            print(
                f"  [{arm['name']:28s} s={sd}] wall={rec['train_wall_s']:5.1f}s peak={rec['peak_reserved_mib']:5.0f}M "
                f"loss={rec['loss_last']:.3f} id={rec['evals']['test_id']['whole_seq_legal']:.3f} "
                f"ood_len={rec['evals']['test_ood_length']['whole_seq_legal']:.3f} "
                f"ood_topo={rec['evals']['test_ood_topology']['whole_seq_legal']:.3f}",
                flush=True,
            )
            # Incremental checkpoint so no progress is lost on interruption
            partial = {
                "schema": "STAGECRAFT-NNT-02/gpu_sweep/v1-partial",
                "updated_local": datetime.now(LOCAL_TZ).isoformat(),
                "completed_runs": len(runs),
                "total_runs": len(arms) * len(seeds),
                "runs": [{k: v for k, v in r.items() if k != "per_puzzle_whole_seq_legal"} for r in runs],
            }
            out_path.write_text(json.dumps(partial, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")

    by_arm: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in runs:
        by_arm[r["arm"]].append(r)

    summary_by_arm: dict[str, Any] = {}
    puzzle_means: dict[str, dict[str, dict[str, float]]] = {}
    for name, lst in by_arm.items():
        agg_sp: dict[str, Any] = {}
        puzzle_means[name] = {}
        for sp in ("test_id", "test_ood_length", "test_ood_topology"):
            agg_sp[sp] = {}
            for m in ("whole_seq_legal", "constraint_sat_rate", "hamming_gate_acc", "unsat_f1"):
                vals = [x["evals"][sp][m] for x in lst]
                agg_sp[sp][m] = {"mean": round(float(np.mean(vals)), 4), "std": round(float(np.std(vals, ddof=1)), 4)}
            gkeys = sorted(lst[0]["evals"][sp]["by_G_whole_seq_legal"].keys(), key=int)
            agg_sp[sp]["by_G_whole_seq_legal_mean"] = {
                gk: round(float(np.mean([x["evals"][sp]["by_G_whole_seq_legal"][gk] for x in lst])), 4) for gk in gkeys
            }
            pkeys = lst[0]["per_puzzle_whole_seq_legal"][sp].keys()
            puzzle_means[name][sp] = {
                pk: float(np.mean([x["per_puzzle_whole_seq_legal"][sp][pk] for x in lst])) for pk in pkeys
            }
        summary_by_arm[name] = {
            "ledger": lst[0]["ledger"],
            "sup_ticks": lst[0]["sup_ticks"],
            "mean_train_wall_s": round(float(np.mean([x["train_wall_s"] for x in lst])), 2),
            "max_peak_reserved_mib": round(max(x["peak_reserved_mib"] for x in lst), 2),
            "mean_loss_last": round(float(np.mean([x["loss_last"] for x in lst])), 4),
            "evals": agg_sp,
        }

    pairs = [
        ("nnt_disc_2x4_T8_role", "nnt_lowrank_2x4_T8_r16_role"),
        ("nnt_disc_4x4_T4_role", "nnt_lowrank_4x4_T4_r16_role"),
        ("nnt_lowrank_2x4_T8_r16_top", "nnt_lowrank_2x4_T8_r16_role"),
        ("serial_trm_ds_1x1_T64", "nnt_lowrank_2x4_T8_r16_role"),
        ("serial_trm_ds_1x1_T64", "nnt_lowrank_2x4_T8_r16_top"),
        ("serial_trm_ds_1x1_T64", "nnt_lowrank_4x4_T4_r16_role"),
        ("serial_trm_ds_1x1_T64", "nnt_disc_2x4_T8_role"),
        ("serial_trm_ds_1x1_T64", "nnt_disc_4x4_T4_role"),
    ]
    contrasts: dict[str, Any] = {}
    holm_by_sp: dict[str, dict[str, float]] = {}
    for sp in ("test_id", "test_ood_length", "test_ood_topology"):
        pmap: dict[str, float] = {}
        for a, b in pairs:
            k = f"{b}_minus_{a}__{sp}"
            res = paired_bootstrap(puzzle_means[a][sp], puzzle_means[b][sp])
            contrasts[k] = res
            pmap[k] = res["p_signflip"]
        holm_by_sp[sp] = holm_bonferroni(pmap)

    out = {
        "schema": "STAGECRAFT-NNT-02/gpu_sweep/v1",
        "finished_local": datetime.now(LOCAL_TZ).isoformat(),
        "device": "cuda (RTX 3050 Laptop 4GB, FP32)",
        "config": {"d_model": 96, "n_heads": 4, "ff_mult": 4, "epochs": 25, "batch_size": 64, "lr": 1.8e-3, "seeds": list(seeds), "matched_block_calls": 64, "residual_scale": 0.7071, "symmetric_deep_sup": True, "K": 4, "W_choices": [2, 3], "train_G": [4, 5], "ood_len_G": [7, 8, 9, 10], "ood_topo_G": [4, 5]},
        "split_sizes": {k: len(v) for k, v in splits.items()},
        "summary_by_arm": summary_by_arm,
        "paired_contrasts_whole_seq_legal": contrasts,
        "holm_adjusted_p": holm_by_sp,
        "runs": [{k: v for k, v in r.items() if k != "per_puzzle_whole_seq_legal"} for r in runs],
    }
    out_path.write_text(json.dumps(out, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    print(f"[DONE] Wrote {out_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
