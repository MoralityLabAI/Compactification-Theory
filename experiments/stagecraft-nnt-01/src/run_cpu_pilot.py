#!/usr/bin/env python3
"""CPU-only FLOP/memory-matched pilot: Serial TRM vs Disconnected NNT vs Low-Rank 2x4 & 4x4 NNT.

Runs strictly on CPU (`torch.device('cpu')`) so active RTX 3050 GPU jobs are never touched.
"""
from __future__ import annotations

import json
import random
import sys
import time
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


@torch.no_grad()
def evaluate_split(model: StagecraftTopologyModel, items: list[dict[str, Any]], batch_size: int = 16) -> dict[str, float]:
    model.eval()
    whole, sat, ham = [], [], []
    tp = fp = fn = 0.0
    for s in range(0, len(items), batch_size):
        chunk = items[s : s + batch_size]
        b = collate_batch(chunk)
        gl, ul = model(torch.tensor(b["x"]), torch.tensor(b["edge_type"]), torch.tensor(b["valid_mask"]))
        preds_g = gl.argmax(dim=-1).numpy()
        preds_u = ul.argmax(dim=-1).numpy()
        for bi, it in enumerate(chunk):
            G = it["G"]
            sc = score_legal_navigation(it, preds_g[bi, :G].tolist(), int(preds_u[bi]))
            whole.append(sc["whole_seq_legal"])
            sat.append(sc["constraint_sat_rate"])
            ham.append(sc["hamming_gate_acc"])
            tp += sc["unsat_tp"]
            fp += sc["unsat_fp"]
            fn += sc["unsat_fn"]
    f1 = (2.0 * tp) / max(1.0, 2.0 * tp + fp + fn)
    return {
        "n": len(items),
        "whole_seq_legal": round(float(np.mean(whole)), 4),
        "constraint_sat_rate": round(float(np.mean(sat)), 4),
        "hamming_gate_acc": round(float(np.mean(ham)), 4),
        "unsat_f1": round(float(f1), 4),
    }


def train_one_arm(
    cfg: dict[str, Any],
    splits: dict[str, list[dict[str, Any]]],
    *,
    d_model: int = 48,
    n_heads: int = 4,
    epochs: int = 12,
    batch_size: int = 16,
    lr: float = 2e-3,
    seed: int = 20261230,
) -> dict[str, Any]:
    torch.manual_seed(seed)
    rng = random.Random(seed)
    model = StagecraftTopologyModel(
        arch=cfg["arch"],
        d_model=d_model,
        n_heads=n_heads,
        rows=cfg["rows"],
        cols=cfg["cols"],
        ticks=cfg["ticks"],
        comm_rank=cfg["comm_rank"],
    )
    ledger = compute_cost_ledger(model, seq_len=16, batch_size=batch_size)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)

    t0 = time.perf_counter()
    losses: list[float] = []
    train_items = list(splits["train"])
    for _ep in range(epochs):
        model.train()
        rng.shuffle(train_items)
        ep_loss = 0.0
        n_b = 0
        for s in range(0, len(train_items), batch_size):
            b = collate_batch(train_items[s : s + batch_size])
            x = torch.tensor(b["x"])
            e = torch.tensor(b["edge_type"])
            vm = torch.tensor(b["valid_mask"])
            tgt = torch.tensor(b["targets"])
            un = torch.tensor(b["unsat"])
            max_g = tgt.shape[1]

            gl, ul = model(x, e, vm)
            gate_loss = F.cross_entropy(gl[:, :max_g, :].reshape(-1, gl.shape[-1]), tgt.reshape(-1), ignore_index=-100)
            unsat_loss = F.cross_entropy(ul, un)
            loss = gate_loss + 0.5 * unsat_loss
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            ep_loss += float(loss.item())
            n_b += 1
        losses.append(round(ep_loss / max(1, n_b), 4))
    wall_s = round(time.perf_counter() - t0, 2)

    evals = {
        sp_name: evaluate_split(model, splits[sp_name], batch_size=batch_size)
        for sp_name in ("test_id", "test_ood_length", "test_ood_topology")
    }
    return {
        "name": cfg["name"],
        "ledger": ledger,
        "train_wall_s_cpu": wall_s,
        "loss_first": losses[0],
        "loss_last": losses[-1],
        "evals": evals,
    }


def main() -> int:
    torch.set_num_threads(4)
    splits = build_all_splits(n_train=160, n_test_id=48, n_test_ood_len=48, n_test_ood_topo=48)
    # Exact matched C * T = 32 shared-block calls across EVERY arm!
    # Includes BOTH 2x4 (T=4) and 4x4 (T=2) with disconnected ablations + low-rank comm (r=8) + serial TRM!
    arms = [
        {"name": "serial_trm_1x1_T32", "arch": "serial_trm", "rows": 2, "cols": 4, "ticks": 4, "comm_rank": 0},
        {"name": "nnt_disc_2x4_T4", "arch": "nnt_disconnected", "rows": 2, "cols": 4, "ticks": 4, "comm_rank": 0},
        {"name": "nnt_lowrank_2x4_T4_r8", "arch": "nnt_lowrank", "rows": 2, "cols": 4, "ticks": 4, "comm_rank": 8},
        {"name": "nnt_disc_4x4_T2", "arch": "nnt_disconnected", "rows": 4, "cols": 4, "ticks": 2, "comm_rank": 0},
        {"name": "nnt_lowrank_4x4_T2_r8", "arch": "nnt_lowrank", "rows": 4, "cols": 4, "ticks": 2, "comm_rank": 8},
    ]
    results = [train_one_arm(arm, splits, d_model=48, n_heads=4, epochs=12, batch_size=16) for arm in arms]
    out = {
        "schema": "STAGECRAFT-NNT-01/cpu_pilot/v1",
        "device": "cpu",
        "note": "Matched C*T=32 shared-block calls across all arms; small CPU pilot to qualify harness before GPU scaling.",
        "split_sizes": {k: len(v) for k, v in splits.items()},
        "projected_5gb_vram_d512_L256_B4": project_5gb_vram_table(),
        "results": results,
    }
    out_path = ROOT / "artifacts" / "cpu_pilot_receipt.json"
    out_path.write_text(json.dumps(out, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
