#!/usr/bin/env python3
"""Confirmatory 3-seed RTX 3050 sweep: Stagecraft NNT (2x4 & 4x4, r in {0,4,8,16,dense}) vs Serial TRM.

Fairness controls:
  - Exact matched C * T = 32 shared-block calls across ALL 9 arms (same SharedTransformerBlock params & FLOPs).
  - Serial TRM receives fair residual scaling (1/sqrt(2)) + deep supervision at ticks (8, 16, 24, 32).
  - Pure FP32 on RTX 3050 (~400-1100 MiB VRAM, zero BF16 rounding noise on tiny d=96 models).
  - 3 independent seeds (101, 202, 303) x 9 arms = 27 runs; paired puzzle-level bootstrap CIs (B=5000)
    + Holm-Bonferroni correction across primary topology contrasts.
  - Exact legal-navigation scoring via StagecraftOracle (`whole_seq_legal`, `constraint_sat_rate`,
    `hamming_gate_acc`, `unsat_f1`) on held-out longer encounter graphs (`G=5..7`) & unseen motifs.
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

from src.nnt_models import StagecraftTopologyModel, compute_cost_ledger, project_5gb_vram_table  # noqa: E402
from src.stagecraft_nnt_data import build_all_splits, collate_batch, score_legal_navigation  # noqa: E402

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
        return {"n": 0, "delta": None, "ci95": None, "p_signflip": 1.0}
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
def eval_split_detailed(
    model: StagecraftTopologyModel,
    items: list[dict[str, Any]],
    device: torch.device,
    batch_size: int = 32,
) -> tuple[dict[str, float], dict[str, float]]:
    model.eval()
    whole, sat, ham = [], [], []
    tp = fp = fn = 0.0
    per_seed_whole: dict[str, float] = {}
    for s in range(0, len(items), batch_size):
        chunk = items[s : s + batch_size]
        b = collate_batch(chunk)
        gl, ul = model(
            torch.tensor(b["x"], device=device),
            torch.tensor(b["edge_type"], device=device),
            torch.tensor(b["valid_mask"], device=device),
        )
        pg = gl.argmax(dim=-1).cpu().numpy()
        pu = ul.argmax(dim=-1).cpu().numpy()
        for bi, it in enumerate(chunk):
            G = it["G"]
            sc = score_legal_navigation(it, pg[bi, :G].tolist(), int(pu[bi]))
            whole.append(sc["whole_seq_legal"])
            sat.append(sc["constraint_sat_rate"])
            ham.append(sc["hamming_gate_acc"])
            tp += sc["unsat_tp"]
            fp += sc["unsat_fp"]
            fn += sc["unsat_fn"]
            per_seed_whole[str(it["seed"])] = sc["whole_seq_legal"]
    f1 = (2.0 * tp) / max(1.0, 2.0 * tp + fp + fn)
    return (
        {
            "n": len(items),
            "whole_seq_legal": round(float(np.mean(whole)), 4),
            "constraint_sat_rate": round(float(np.mean(sat)), 4),
            "hamming_gate_acc": round(float(np.mean(ham)), 4),
            "unsat_f1": round(float(f1), 4),
        },
        per_seed_whole,
    )


def train_seed(
    arm: dict[str, Any],
    seed: int,
    splits: dict[str, list[dict[str, Any]]],
    device: torch.device,
    *,
    d_model: int = 96,
    n_heads: int = 4,
    epochs: int = 35,
    batch_size: int = 32,
    lr: float = 1.5e-3,
) -> dict[str, Any]:
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    rng = random.Random(seed)
    model = StagecraftTopologyModel(
        arch=arm["arch"],
        d_model=d_model,
        n_heads=n_heads,
        rows=arm["rows"],
        cols=arm["cols"],
        ticks=arm["ticks"],
        comm_rank=arm["comm_rank"],
        residual_scale=arm.get("residual_scale", 1.0),
    ).to(device)
    ledger = compute_cost_ledger(model, seq_len=16, batch_size=batch_size, dtype_bytes=4)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    total_steps = epochs * math.ceil(len(splits["train"]) / batch_size)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, total_steps), eta_min=lr * 0.05)

    sup_ticks = arm.get("sup_ticks")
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
            b = collate_batch(train_items[s : s + batch_size])
            x = torch.tensor(b["x"], device=device)
            e = torch.tensor(b["edge_type"], device=device)
            vm = torch.tensor(b["valid_mask"], device=device)
            tgt = torch.tensor(b["targets"], device=device)
            un = torch.tensor(b["unsat"], device=device)
            max_g = tgt.shape[1]

            if sup_ticks is not None:
                outs = model(x, e, vm, sup_ticks=sup_ticks)
                assert isinstance(outs, list)
                # Increasing weights toward final tick so late state carries strongest supervision
                ws = [float(i + 1) for i in range(len(outs))]
                wsum = sum(ws)
                loss = torch.zeros((), device=device)
                for w, (gl, ul) in zip(ws, outs):
                    g_l = F.cross_entropy(gl[:, :max_g, :].reshape(-1, gl.shape[-1]), tgt.reshape(-1), ignore_index=-100)
                    u_l = F.cross_entropy(ul, un)
                    loss = loss + (w / wsum) * (g_l + 0.5 * u_l)
            else:
                gl, ul = model(x, e, vm)  # type: ignore[misc]
                g_l = F.cross_entropy(gl[:, :max_g, :].reshape(-1, gl.shape[-1]), tgt.reshape(-1), ignore_index=-100)
                u_l = F.cross_entropy(ul, un)
                loss = g_l + 0.5 * u_l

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
    for sp_name in ("test_id", "test_ood_length", "test_ood_topology"):
        agg, pmap = eval_split_detailed(model, splits[sp_name], device, batch_size=batch_size)
        evals[sp_name] = agg
        per_seed_map[sp_name] = pmap

    del model, opt, sched
    torch.cuda.empty_cache()
    return {
        "arm": arm["name"],
        "seed": seed,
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
        raise RuntimeError(f"GPU busy ({used} MiB used > 300 MiB)!")
    device = torch.device("cuda")
    print(f"[START] Stagecraft-NNT-01 3-seed GPU sweep @ {datetime.now(LOCAL_TZ).isoformat()} (gpu_used={used} MiB, temp={temp}C)", flush=True)

    splits = build_all_splits(n_train=640, n_test_id=128, n_test_ood_len=128, n_test_ood_topo=128)
    seeds = (101, 202, 303)

    arms = [
        {"name": "serial_trm_ds_1x1_T32", "arch": "serial_trm", "rows": 2, "cols": 4, "ticks": 4, "comm_rank": 0, "residual_scale": 0.7071, "sup_ticks": (8, 16, 24, 32)},
        {"name": "nnt_disc_2x4_T4", "arch": "nnt_disconnected", "rows": 2, "cols": 4, "ticks": 4, "comm_rank": 0},
        {"name": "nnt_lowrank_2x4_T4_r4", "arch": "nnt_lowrank", "rows": 2, "cols": 4, "ticks": 4, "comm_rank": 4},
        {"name": "nnt_lowrank_2x4_T4_r8", "arch": "nnt_lowrank", "rows": 2, "cols": 4, "ticks": 4, "comm_rank": 8},
        {"name": "nnt_lowrank_2x4_T4_r16", "arch": "nnt_lowrank", "rows": 2, "cols": 4, "ticks": 4, "comm_rank": 16},
        {"name": "nnt_disc_4x4_T2", "arch": "nnt_disconnected", "rows": 4, "cols": 4, "ticks": 2, "comm_rank": 0},
        {"name": "nnt_lowrank_4x4_T2_r8", "arch": "nnt_lowrank", "rows": 4, "cols": 4, "ticks": 2, "comm_rank": 8},
        {"name": "nnt_lowrank_4x4_T2_r16", "arch": "nnt_lowrank", "rows": 4, "cols": 4, "ticks": 2, "comm_rank": 16},
        {"name": "nnt_dense_4x4_T2", "arch": "nnt_dense", "rows": 4, "cols": 4, "ticks": 2, "comm_rank": -1},
    ]

    runs: list[dict[str, Any]] = []
    for arm in arms:
        for sd in seeds:
            rec = train_seed(arm, sd, splits, device)
            runs.append(rec)
            print(
                f"  [{arm['name']:24s} s={sd}] wall={rec['train_wall_s']:5.1f}s peak={rec['peak_reserved_mib']:6.1f}M "
                f"loss={rec['loss_last']:.3f} id={rec['evals']['test_id']['whole_seq_legal']:.3f} "
                f"ood_len={rec['evals']['test_ood_length']['whole_seq_legal']:.3f} "
                f"ood_topo={rec['evals']['test_ood_topology']['whole_seq_legal']:.3f}",
                flush=True,
            )

    # Aggregate mean/std per arm across seeds + seed-averaged per-puzzle scores for paired bootstrap!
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
            # Average puzzle indicator across the 3 seeds (paired across exact same test puzzles!)
            p_keys = lst[0]["per_puzzle_whole_seq_legal"][sp].keys()
            puzzle_means[name][sp] = {
                pk: float(np.mean([x["per_puzzle_whole_seq_legal"][sp][pk] for x in lst])) for pk in p_keys
            }
        summary_by_arm[name] = {
            "ledger": lst[0]["ledger"],
            "mean_train_wall_s": round(float(np.mean([x["train_wall_s"] for x in lst])), 2),
            "max_peak_reserved_mib": round(max(x["peak_reserved_mib"] for x in lst), 2),
            "mean_loss_last": round(float(np.mean([x["loss_last"] for x in lst])), 4),
            "evals": agg_sp,
        }

    # Primary pre-specified paired contrasts (communication vs disconnected, low-rank vs dense, NNT vs fair serial TRM)
    pairs = [
        ("nnt_disc_2x4_T4", "nnt_lowrank_2x4_T4_r4"),
        ("nnt_disc_2x4_T4", "nnt_lowrank_2x4_T4_r8"),
        ("nnt_disc_2x4_T4", "nnt_lowrank_2x4_T4_r16"),
        ("nnt_disc_4x4_T2", "nnt_lowrank_4x4_T2_r8"),
        ("nnt_disc_4x4_T2", "nnt_lowrank_4x4_T2_r16"),
        ("nnt_lowrank_4x4_T2_r16", "nnt_dense_4x4_T2"),
        ("serial_trm_ds_1x1_T32", "nnt_lowrank_2x4_T4_r8"),
        ("serial_trm_ds_1x1_T32", "nnt_lowrank_4x4_T2_r8"),
        ("serial_trm_ds_1x1_T32", "nnt_disc_2x4_T4"),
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
        "schema": "STAGECRAFT-NNT-01/gpu_sweep/v1",
        "finished_local": datetime.now(LOCAL_TZ).isoformat(),
        "device": "cuda (RTX 3050 Laptop 4GB, FP32)",
        "config": {"d_model": 96, "n_heads": 4, "ff_mult": 4, "epochs": 35, "batch_size": 32, "lr": 1.5e-3, "seeds": list(seeds), "matched_block_calls": 32},
        "split_sizes": {k: len(v) for k, v in splits.items()},
        "projected_5gb_vram_d512_L256_B4": project_5gb_vram_table(),
        "summary_by_arm": summary_by_arm,
        "paired_contrasts_whole_seq_legal": contrasts,
        "holm_adjusted_p": holm_by_sp,
        "runs": [{k: v for k, v in r.items() if k != "per_puzzle_whole_seq_legal"} for r in runs],
    }
    out_path = ROOT / "artifacts" / "gpu_sweep_receipt.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    print("[DONE] Wrote", out_path, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
