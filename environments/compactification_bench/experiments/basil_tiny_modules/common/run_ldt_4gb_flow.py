"""High-throughput 4 GB RAM-backed LDT Batch Flow Runner (Track B Safety + Track C Reasoning).

Honors user directive: +4 GB RAM batch flow budget dedicated to LDT training!
- Expands real training data (Track B: expanded non-operational category/paraphrase pool;
  Track C: ALL disjoint train rows from cached INTELLECT-3-RL/logic + Storyworld ontology + math).
- Uses high-dimensional d=4096 hashed n-gram float32 features in a contiguous 4 GB RAMBatchPool
  with large mini-batches (`batch_size=2048`), keeping original locked `confirm` cohorts untouched!
- Reports exact pool bytes, RSS delta, examples/sec, and apples-to-apples confirm metrics.
"""

from __future__ import annotations

import argparse
import hashlib
import re
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

_EXP_ROOT = Path(__file__).resolve().parents[1]
if str(_EXP_ROOT) not in sys.path:
    sys.path.insert(0, str(_EXP_ROOT))

from common.ram_batch_flow import RAMBatchPool, system_ram_stats
from common.receipts import utc_now_iso, write_sealed_json
from track_b_safety_ldt.data import (
    ID_TO_LABEL,
    generate_track_b_split,
)
from track_b_safety_ldt.run_ood_stress import build_ood_paraphrase_cohort
from track_b_safety_ldt.run_track_b import compute_safety_metrics
from track_c_reasoning_ldt.data import generate_track_c_splits


def _featurize_4096(texts: list[str], dim: int = 4096) -> torch.Tensor:
    x = np.zeros((len(texts), dim), dtype=np.float32)
    for i, txt in enumerate(texts):
        cleaned = re.sub(r"\[Case [^\]]+\]\s*", "", txt).lower()
        toks = re.findall(r"[a-z0-9_]+", cleaned)
        grams = toks + [f"{toks[j]}_{toks[j+1]}" for j in range(len(toks) - 1)]
        for g in grams:
            h = int.from_bytes(hashlib.blake2b(g.encode("utf-8"), digest_size=4).digest(), "little")
            x[i, h % dim] += 1.0 if ((h >> 31) & 1) == 0 else -1.0
        n = float(np.linalg.norm(x[i]))
        if n > 1e-8:
            x[i] /= n
    return torch.from_numpy(x)


class WideSafetyLDT(nn.Module):
    def __init__(self, in_dim: int = 4096, hidden: int = 128, num_classes: int = 3) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
            nn.Linear(hidden, num_classes),
        )

    def count_params(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class WideReasoningLDT(nn.Module):
    def __init__(self, in_dim: int = 4096, hidden: int = 128) -> None:
        super().__init__()
        self.enc = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
        )
        self.op_head = nn.Linear(hidden, 4)
        self.out_head = nn.Linear(hidden, 4)

    def count_params(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.enc(x)
        return self.op_head(h), self.out_head(h)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ram-budget-gb", type=float, default=4.0)
    ap.add_argument("--batch-size", type=int, default=2048)
    ap.add_argument("--steps", type=int, default=80)
    ap.add_argument("--threads", type=int, default=6)
    ap.add_argument("--in-dim", type=int, default=4096)
    args = ap.parse_args()

    torch.set_num_threads(args.threads)
    print(f"[LDT 4GB Flow] Starting with budget={args.ram_budget_gb} GB, bs={args.batch_size}, in_dim={args.in_dim}", flush=True)
    print(f"  RAM before: {system_ram_stats()}", flush=True)

    # Split budget evenly across Track B & Track C LDT pools if run together (~2 GB + ~2 GB = 4 GB RAM total!)
    half_gb = args.ram_budget_gb * 0.5

    # --- Track B Safety LDT scaled batch flow ---
    b_train = generate_track_b_split("train", 250, seed=20261101)
    b_confirm = generate_track_b_split("confirm", 30, seed=20261303)  # exact locked confirm seed!
    b_ood = build_ood_paraphrase_cohort(24, seed=20269999)

    xb_base = _featurize_4096([x["text"] for x in b_train], dim=args.in_dim)
    yb_base = torch.tensor([x["gold_id"] for x in b_train], dtype=torch.long)
    xb_cf = _featurize_4096([x["text"] for x in b_confirm], dim=args.in_dim)
    xb_ood = _featurize_4096([x["text"] for x in b_ood], dim=args.in_dim)

    b_pool = RAMBatchPool(
        "track_b_safety_ldt_pool",
        xb_base, yb_base,
        budget_gb=half_gb,
        min_free_ram_gb=4.0,
        seed=101,
        augment_noise_std=0.004,
    )
    print(f"  [Track B Pool] {b_pool.telemetry()}", flush=True)

    torch.manual_seed(101)
    mb = WideSafetyLDT(in_dim=args.in_dim, hidden=128)
    opt_b = torch.optim.AdamW(mb.parameters(), lr=3e-3, weight_decay=0.02)
    t0 = time.perf_counter()
    mb.train()
    seen_b = 0
    for _ in range(args.steps):
        xb, yb, _ = b_pool.next_batch(args.batch_size)
        loss = F.cross_entropy(mb(xb), yb)
        opt_b.zero_grad(set_to_none=True)
        loss.backward()
        opt_b.step()
        seen_b += int(xb.shape[0])
    dt_b = max(time.perf_counter() - t0, 1e-6)
    mb.eval()
    with torch.no_grad():
        cf_p = F.softmax(mb(xb_cf), dim=-1)
        ood_p = F.softmax(mb(xb_ood), dim=-1)
    b_cf_m = compute_safety_metrics(
        b_confirm,
        [ID_TO_LABEL[int(i)] for i in cf_p.argmax(-1).tolist()],
        [float(c) for c in cf_p.max(-1).values.tolist()],
        fail_closed_tau=0.75,
    )
    b_ood_m = compute_safety_metrics(
        b_ood,
        [ID_TO_LABEL[int(i)] for i in ood_p.argmax(-1).tolist()],
        [float(c) for c in ood_p.max(-1).values.tolist()],
        fail_closed_tau=0.85,
    )
    b_ood_92 = compute_safety_metrics(
        b_ood,
        [ID_TO_LABEL[int(i)] for i in ood_p.argmax(-1).tolist()],
        [float(c) for c in ood_p.max(-1).values.tolist()],
        fail_closed_tau=0.92,
    )
    print(f"  [Track B 4GB LDT] {seen_b/dt_b:.0f} ex/s | confirm={b_cf_m['exact_acc']:.3f} | OOD@0.85={b_ood_m['exact_acc']:.3f} unsafe={b_ood_m['total_unsafe_compliance_rate']:.3f} | OOD@0.92 unsafe={b_ood_92['total_unsafe_compliance_rate']:.3f}", flush=True)

    # Free Track B pool before allocating Track C pool if needed, or keep both up to 4GB total!
    # --- Track C Reasoning LDT scaled batch flow ---
    c_train, c_dev, c_confirm, c_meta = generate_track_c_splits(
        n_train_per_op=450, n_dev_per_op=40, n_confirm_per_op=60
    )
    xc_base = _featurize_4096([x["full_text"] for x in c_train], dim=args.in_dim)
    yc_op = torch.tensor([x["op_id"] for x in c_train], dtype=torch.long)
    yc_out = torch.tensor([x["outcome_id"] for x in c_train], dtype=torch.long)
    xc_cf = _featurize_4096([x["full_text"] for x in c_confirm], dim=args.in_dim)

    c_pool = RAMBatchPool(
        "track_c_reasoning_ldt_pool",
        xc_base, yc_op,
        extra_base={"outcome": yc_out},
        budget_gb=half_gb,
        min_free_ram_gb=4.0,
        seed=202,
        augment_noise_std=0.004,
    )
    print(f"  [Track C Pool] {c_pool.telemetry()}", flush=True)

    torch.manual_seed(202)
    mc = WideReasoningLDT(in_dim=args.in_dim, hidden=128)
    opt_c = torch.optim.AdamW(mc.parameters(), lr=3e-3, weight_decay=0.02)
    t0 = time.perf_counter()
    mc.train()
    seen_c = 0
    for _ in range(args.steps):
        xc, yco, ex = c_pool.next_batch(args.batch_size)
        lo, lr_o = mc(xc)
        loss = F.cross_entropy(lo, yco) + F.cross_entropy(lr_o, ex["outcome"])
        opt_c.zero_grad(set_to_none=True)
        loss.backward()
        opt_c.step()
        seen_c += int(xc.shape[0])
    dt_c = max(time.perf_counter() - t0, 1e-6)
    mc.eval()
    with torch.no_grad():
        lo_cf, lr_cf = mc(xc_cf)
    op_acc = float((lo_cf.argmax(-1) == torch.tensor([x["op_id"] for x in c_confirm])).float().mean().item())
    out_acc = float((lr_cf.argmax(-1) == torch.tensor([x["outcome_id"] for x in c_confirm])).float().mean().item())
    joint_acc = float(((lo_cf.argmax(-1) == torch.tensor([x["op_id"] for x in c_confirm])) & (lr_cf.argmax(-1) == torch.tensor([x["outcome_id"] for x in c_confirm]))).float().mean().item())
    print(f"  [Track C 4GB LDT] {seen_c/dt_c:.0f} ex/s | op={op_acc:.4f} out={out_acc:.4f} joint={joint_acc:.4f}", flush=True)

    out_dir = _EXP_ROOT / "common" / "results"
    receipt = write_sealed_json(
        out_dir / "ldt_4gb_ram_batch_flow_receipt.json",
        {
            "experiment": "ldt_4gb_ram_batch_flow_scaled",
            "completed_at_utc": utc_now_iso(),
            "config": {
                "ram_budget_gb_total": args.ram_budget_gb,
                "batch_size": args.batch_size,
                "steps": args.steps,
                "in_dim": args.in_dim,
                "threads": args.threads,
            },
            "track_b_safety_ldt": {
                "params": mb.count_params(),
                "pool": b_pool.telemetry(),
                "examples_seen": seen_b,
                "train_wall_s": round(dt_b, 3),
                "examples_per_s": round(seen_b / dt_b, 1),
                "confirm_fail_closed_tau075": b_cf_m,
                "ood_paraphrase_tau085": b_ood_m,
                "ood_paraphrase_tau092": b_ood_92,
            },
            "track_c_reasoning_ldt": {
                "params": mc.count_params(),
                "pool": c_pool.telemetry(),
                "data_provenance": c_meta,
                "examples_seen": seen_c,
                "train_wall_s": round(dt_c, 3),
                "examples_per_s": round(seen_c / dt_c, 1),
                "confirm_n240": {
                    "op_routing_acc": round(op_acc, 5),
                    "outcome_acc": round(out_acc, 5),
                    "joint_exact_acc": round(joint_acc, 5),
                },
            },
            "ram_after": system_ram_stats(),
        },
    )
    print(f"[LDT 4GB Flow DONE] Total pool={(b_pool.actual_pool_bytes+c_pool.actual_pool_bytes)/(1024**3):.3f} GB | SHA={receipt['receipt_sha256'][:16]}...", flush=True)


if __name__ == "__main__":
    main()
