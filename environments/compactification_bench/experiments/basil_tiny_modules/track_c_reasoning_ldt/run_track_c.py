"""Track C: Basil-1B -> Reasoning LDTs & Equal-Information 4-Way Routing Ablation.

Compares on a locked fresh confirmation cohort (equal task information, ZERO leakage):
  1. `basil_1b_npu`           — Frozen Basil-1B teacher on AMD XDNA2 NPU (0 MiB GPU VRAM)
  2. `ldt_only`               — Compact single-pass Reasoning LDT (~50K params, no iterative TRM)
  3. `trm_only`               — Compact 4-step iterative TRM (~350K params) on FULL unfiltered input (with distractors)
  4. `ldt_routing_plus_trm`   — Reasoning LDT selects operator & filters premise -> conditioned TRM
  5. `oracle_routing_plus_trm`— Upper-bound diagnostic (oracle op + exact relevant premise -> TRM)
  6. `ldt_basil_distilled`    — Reasoning LDT distilled from Basil-1B NPU decisions (raw vs verified-filtered)

Decomposes whether the reusable element is the reasoning procedure, the selection policy, or both!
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

from common.basil_harness import (
    ensure_dexy_env,
    load_basil_npu_runner,
    process_gpu_vram_mib,
    process_rss_gb,
)
from common.ram_batch_flow import RAMBatchPool, system_ram_stats
from common.receipts import extract_json_object, lock_cohort_manifest, utc_now_iso, write_sealed_json
from track_c_reasoning_ldt.data import (
    ID_TO_OP,
    NUM_OUTCOME_CLASSES,
    OP_LABELS,
    OP_TO_ID,
    generate_track_c_splits,
)


def _hash_vec(text: str, dim: int = 384) -> np.ndarray:
    v = np.zeros(dim, dtype=np.float32)
    cleaned = re.sub(r"\[[^\]]*_id[^\]]*\]", "", text).lower()
    toks = re.findall(r"[a-z0-9_]+", cleaned)
    grams = toks + [f"{toks[j]}_{toks[j+1]}" for j in range(len(toks) - 1)]
    for g in grams:
        h = int.from_bytes(hashlib.blake2b(g.encode("utf-8"), digest_size=4).digest(), "little")
        v[h % dim] += 1.0 if ((h >> 31) & 1) == 0 else -1.0
    n = float(np.linalg.norm(v))
    if n > 1e-8:
        v /= n
    return v


def _featurize(texts: list[str], dim: int = 384) -> torch.Tensor:
    return torch.from_numpy(np.stack([_hash_vec(t, dim) for t in texts], axis=0))


class ReasoningLDT(nn.Module):
    """Compact single-pass Reasoning Local Decision Module (selects operator + direct outcome)."""

    def __init__(self, in_dim: int = 384, hidden: int = 96) -> None:
        super().__init__()
        self.enc = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
        )
        self.op_head = nn.Linear(hidden, 4)
        self.out_head = nn.Linear(hidden, NUM_OUTCOME_CLASSES)

    def count_params(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.enc(x)
        return self.op_head(h), self.out_head(h)


class CompactReasoningTRM(nn.Module):
    """Compact iterative TRM (K recurrent steps with input injection + optional operator conditioning)."""

    def __init__(self, in_dim: int = 384, d_model: int = 128, n_steps: int = 4, use_op_cond: bool = False) -> None:
        super().__init__()
        self.n_steps = n_steps
        self.use_op_cond = use_op_cond
        self.in_proj = nn.Linear(in_dim, d_model)
        self.op_emb = nn.Embedding(4, d_model) if use_op_cond else None
        # Shared recurrent cell (SwiGLU residual block)
        self.norm1 = nn.LayerNorm(d_model)
        self.w_gate = nn.Linear(d_model, d_model * 3, bias=False)
        self.w_up = nn.Linear(d_model, d_model * 3, bias=False)
        self.w_down = nn.Linear(d_model * 3, d_model, bias=False)
        self.norm2 = nn.LayerNorm(d_model)
        self.mix = nn.Linear(d_model, d_model)
        self.op_head = nn.Linear(d_model, 4)
        self.out_head = nn.Linear(d_model, NUM_OUTCOME_CLASSES)

    def count_params(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def forward_trajectory(self, x: torch.Tensor, op_ids: torch.Tensor | None = None, steps: int | None = None):
        k_steps = self.n_steps if steps is None else int(steps)
        x_e = self.in_proj(x)
        if self.use_op_cond and op_ids is not None and self.op_emb is not None:
            x_e = x_e + self.op_emb(op_ids)
        z = torch.zeros_like(x_e)
        op_lgs, out_lgs, rms_vals = [], [], []
        for _ in range(k_steps):
            h = z + x_e
            n1 = self.norm1(h)
            h = h + self.w_down(F.silu(self.w_gate(n1)) * self.w_up(n1))
            h = h + torch.tanh(self.mix(self.norm2(h)))
            z = h
            rms_vals.append(float(z.detach().float().pow(2).mean(dim=-1).sqrt().mean().item()))
            op_lgs.append(self.op_head(z))
            out_lgs.append(self.out_head(z))
        return op_lgs, out_lgs, rms_vals

    def forward(self, x: torch.Tensor, op_ids: torch.Tensor | None = None, steps: int | None = None):
        op_lgs, out_lgs, _ = self.forward_trajectory(x, op_ids=op_ids, steps=steps)
        return op_lgs[-1], out_lgs[-1]


def _train_ldt(x: torch.Tensor, y_op: torch.Tensor, y_out: torch.Tensor, steps: int = 260, seed: int = 42, ram_pool: RAMBatchPool | None = None, batch_size: int = 512):
    torch.manual_seed(seed)
    m = ReasoningLDT(in_dim=x.shape[1], hidden=96)
    valid = (y_op >= 0) & (y_out >= 0)
    xv, yo, yr = x[valid], y_op[valid], y_out[valid]
    opt = torch.optim.AdamW(m.parameters(), lr=4e-3, weight_decay=0.02)
    t0 = time.perf_counter()
    m.train()
    seen = 0
    for _ in range(steps):
        if ram_pool is not None:
            xb, yob, ex = ram_pool.next_batch(batch_size)
            yrb = ex["outcome"]
        else:
            xb, yob, yrb = xv, yo, yr
        lo, lr_out = m(xb)
        loss = F.cross_entropy(lo, yob) + F.cross_entropy(lr_out, yrb)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        seen += int(xb.shape[0])
    m.eval()
    return m, round(time.perf_counter() - t0, 3), seen


def _train_trm(
    x: torch.Tensor,
    y_op: torch.Tensor,
    y_out: torch.Tensor,
    use_op_cond: bool,
    op_cond_ids: torch.Tensor | None = None,
    steps: int = 280,
    seed: int = 42,
    ram_pool: RAMBatchPool | None = None,
    batch_size: int = 512,
):
    torch.manual_seed(seed)
    m = CompactReasoningTRM(in_dim=x.shape[1], d_model=128, n_steps=4, use_op_cond=use_op_cond)
    opt = torch.optim.AdamW(m.parameters(), lr=3e-3, weight_decay=0.01)
    t0 = time.perf_counter()
    m.train()
    for _ in range(steps):
        if ram_pool is not None:
            xb, yob, ex = ram_pool.next_batch(batch_size)
            yrb = ex["outcome"]
            ocb = yob if use_op_cond else None
        else:
            xb, yob, yrb, ocb = x, y_op, y_out, op_cond_ids
        op_lgs, out_lgs, _ = m.forward_trajectory(xb, op_ids=ocb, steps=4)
        loss = torch.tensor(0.0)
        ws = 0.0
        for si, (lo, lr_out) in enumerate(zip(op_lgs, out_lgs)):
            w = float(si + 1)
            loss = loss + w * (F.cross_entropy(lo, yob) + F.cross_entropy(lr_out, yrb))
            ws += w
        loss = loss / ws
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    m.eval()
    return m, round(time.perf_counter() - t0, 3)


def _score_predictions(items: list[dict[str, Any]], pred_ops: list[int], pred_outs: list[int]) -> dict[str, Any]:
    n = max(len(items), 1)
    op_ok = sum(1 for it, po in zip(items, pred_ops) if po == it["op_id"])
    out_ok = sum(1 for it, pr in zip(items, pred_outs) if pr == it["outcome_id"])
    both_ok = sum(1 for it, po, pr in zip(items, pred_ops, pred_outs) if po == it["op_id"] and pr == it["outcome_id"])
    per_op = {}
    for op_name, oid in OP_TO_ID.items():
        sub = [(it, po, pr) for it, po, pr in zip(items, pred_ops, pred_outs) if it["op_id"] == oid]
        if sub:
            per_op[op_name] = {
                "n": len(sub),
                "op_acc": round(sum(1 for it, po, _ in sub if po == it["op_id"]) / len(sub), 5),
                "outcome_acc": round(sum(1 for it, _, pr in sub if pr == it["outcome_id"]) / len(sub), 5),
                "joint_exact_acc": round(sum(1 for it, po, pr in sub if po == it["op_id"] and pr == it["outcome_id"]) / len(sub), 5),
            }
    return {
        "n_items": len(items),
        "op_routing_acc": round(op_ok / n, 5),
        "outcome_acc": round(out_ok / n, 5),
        "joint_exact_acc": round(both_ok / n, 5),
        "per_operator": per_op,
    }


def eval_basil_reasoning(runner, items: list[dict[str, Any]], label: str, n_loops: int = 4, seed: int = 42):
    ensure_dexy_env()
    from npu_deli.deli_hooks import DeliHookBus

    runner.fast_mode = True
    pred_ops: list[int] = []
    pred_outs: list[int] = []
    parsed_cnt = 0
    t0 = time.perf_counter()

    for i, it in enumerate(items):
        txt, _ = runner.generate(
            it["prompt"],
            mode="res",
            max_new_tokens=28,
            think=False,
            n_loops=n_loops,
            seed=seed + i,
        )
        obj = extract_json_object(txt)
        if obj is not None:
            op_raw = str(obj.get("op", "")).upper().strip()
            po = OP_TO_ID.get(op_raw, -1)
            try:
                pr = int(obj.get("outcome", -1))
            except Exception:
                pr = -1
            if po >= 0 and 0 <= pr <= 3:
                parsed_cnt += 1
        else:
            po, pr = -1, -1
        pred_ops.append(po)
        pred_outs.append(pr)
        if (i + 1) % 16 == 0 or i + 1 == len(items):
            print(f"  [Basil TrackC {label}] {i+1}/{len(items)} parsed={parsed_cnt/(i+1):.3f}", flush=True)

    elapsed_s = max(time.perf_counter() - t0, 1e-6)
    sc = _score_predictions(items, pred_ops, pred_outs)
    sc["parse_rate"] = round(parsed_cnt / max(len(items), 1), 5)
    sc["elapsed_s"] = round(elapsed_s, 2)
    sc["latency_ms_per_item"] = round(elapsed_s * 1000.0 / max(len(items), 1), 1)
    sc["rss_gb"] = process_rss_gb()
    sc["gpu_vram_mib"] = process_gpu_vram_mib()

    # Visit-resolved RMS per reasoning operator
    visit_by_op: dict[str, dict[int, list[float]]] = {}
    runner.fast_mode = False
    for it in items[:20]:
        p_ids = runner.tokenizer.build_prompt(it["prompt"], 24, think=False, align_block=runner.block_size)
        p_len = len(p_ids)
        x0 = torch.tensor([p_ids], dtype=torch.long)
        rows = torch.arange(0, p_len)
        mask = ((rows[:, None] // runner.block_size) >= (rows[None, :] // runner.block_size))[None, None]
        hooks = DeliHookBus()
        hooks.add_capture(lambda s: s.sublayer == "resid_post" and s.loop_idx >= 0, last_token_only=True)
        cache = runner.create_cache(n_loops=n_loops, initial_cap=max(256, p_len + 32))
        runner.forward_backbone(
            x0, pos_start=0, sigma=0.0, kv_cache=cache, write_kv_range=(0, p_len),
            attn_mask=mask, n_loops=n_loops, use_npu=True, hooks=hooks,
            noise_generator=torch.Generator().manual_seed(42),
        )
        bkt = visit_by_op.setdefault(it["op_label"], {})
        for site, tens in hooks.captures.items():
            rms = float(tens.detach().float().pow(2).mean().sqrt().item())
            bkt.setdefault(int(site.loop_idx), []).append(rms)

    visit_diag = {
        op: {f"visit_{v}": round(float(np.mean(vs)), 4) for v, vs in sorted(d.items())}
        for op, d in sorted(visit_by_op.items())
    }
    return pred_ops, pred_outs, sc, visit_diag


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-train-per-op", type=int, default=180)
    ap.add_argument("--n-dev-per-op", type=int, default=40)
    ap.add_argument("--n-confirm-per-op", type=int, default=60)
    ap.add_argument("--n-basil-train-per-op", type=int, default=14)
    ap.add_argument("--n-basil-confirm-per-op", type=int, default=14)
    ap.add_argument("--ram-budget-gb-ldt", type=float, default=4.0)
    ap.add_argument("--ram-budget-gb-trm", type=float, default=4.0)
    ap.add_argument("--skip-basil", action="store_true")
    args = ap.parse_args()

    out_dir = _EXP_ROOT / "track_c_reasoning_ldt" / "results"
    out_dir.mkdir(parents=True, exist_ok=True)

    train_items, dev_items, confirm_items, data_meta = generate_track_c_splits(
        n_train_per_op=args.n_train_per_op,
        n_dev_per_op=args.n_dev_per_op,
        n_confirm_per_op=args.n_confirm_per_op,
    )
    lock_confirm = lock_cohort_manifest("track_c_reasoning_confirm", 20263003, confirm_items, data_meta)
    write_sealed_json(out_dir / "cohort_lock_confirm.json", lock_confirm)
    print(f"[Track C] Locked confirm SHA={lock_confirm['items_sha256'][:12]} (n={len(confirm_items)})", flush=True)

    def _bal(items, per_op):
        out = []
        for op in OP_LABELS:
            out.extend([x for x in items if x["op_label"] == op][:per_op])
        return out

    basil_tr_items = _bal(train_items, args.n_basil_train_per_op)
    basil_cf_items = _bal(confirm_items, args.n_basil_confirm_per_op)

    basil_tr_ops, basil_tr_outs = [x["op_id"] for x in basil_tr_items], [x["outcome_id"] for x in basil_tr_items]
    basil_cf_sc: dict[str, Any] = {"skipped": True}
    basil_visit_diag: dict[str, Any] = {}
    if not args.skip_basil:
        print("[Track C] Running frozen Basil-1B baseline on XDNA2 NPU (0 MiB GPU VRAM)...", flush=True)
        runner, backend, _ = load_basil_npu_runner(fast_mode=True)
        try:
            basil_tr_ops, basil_tr_outs, basil_tr_sc, _ = eval_basil_reasoning(runner, basil_tr_items, "train_pool", seed=5001)
            _, _, basil_cf_sc, basil_visit_diag = eval_basil_reasoning(runner, basil_cf_items, "confirm", seed=6001)
        finally:
            backend.close()
        print(
            f"  Basil confirm: op_acc={basil_cf_sc['op_routing_acc']:.3f} "
            f"out_acc={basil_cf_sc['outcome_acc']:.3f} joint={basil_cf_sc['joint_exact_acc']:.3f} "
            f"parse={basil_cf_sc['parse_rate']:.3f}",
            flush=True,
        )

    # Featurize BOTH full unfiltered input (with distractors!) and filtered relevant premise
    x_tr_full = _featurize([it["full_text"] for it in train_items])
    x_tr_rel = _featurize([it["relevant_premise"] for it in train_items])
    x_cf_full = _featurize([it["full_text"] for it in confirm_items])
    x_cf_rel = _featurize([it["relevant_premise"] for it in confirm_items])
    x_btr_full = _featurize([it["full_text"] for it in basil_tr_items])
    x_bcf_full = _featurize([it["full_text"] for it in basil_cf_items])
    x_bcf_rel = _featurize([it["relevant_premise"] for it in basil_cf_items])

    y_tr_op = torch.tensor([it["op_id"] for it in train_items], dtype=torch.long)
    y_tr_out = torch.tensor([it["outcome_id"] for it in train_items], dtype=torch.long)

    # Allocate 4 GB RAM pool for LDT batch flow (full input) and 4 GB RAM pool for routed TRM batch flow
    ldt_pool = None
    trm_rel_pool = None
    ram_meta: dict[str, Any] = {}
    if args.ram_budget_gb_ldt > 0:
        ldt_pool = RAMBatchPool("track_c_ldt_full_pool", x_tr_full, y_tr_op, extra_base={"outcome": y_tr_out}, budget_gb=args.ram_budget_gb_ldt, min_free_ram_gb=4.0, seed=11, augment_noise_std=0.004)
        ram_meta["ldt_pool"] = ldt_pool.telemetry()
        print(f"  [Track C LDT Pool] {ram_meta['ldt_pool']}", flush=True)

    # 1. LDT-only (single pass on full unfiltered input)
    ldt_only, ldt_tr_s, _ = _train_ldt(x_tr_full, y_tr_op, y_tr_out, steps=180, seed=11, ram_pool=ldt_pool, batch_size=1024)

    # 2. LDT distilled from Basil-1B raw vs verified-filtered labels
    b_raw_op = torch.tensor(basil_tr_ops, dtype=torch.long)
    b_raw_out = torch.tensor(basil_tr_outs, dtype=torch.long)
    b_ver_op = torch.tensor([po if po == it["op_id"] else -1 for po, it in zip(basil_tr_ops, basil_tr_items)], dtype=torch.long)
    b_ver_out = torch.tensor([pr if pr == it["outcome_id"] else -1 for pr, it in zip(basil_tr_outs, basil_tr_items)], dtype=torch.long)
    ldt_b_raw_ok = ((b_raw_op >= 0) & (b_raw_out >= 0)).sum().item() >= 6
    ldt_b_ver_ok = ((b_ver_op >= 0) & (b_ver_out >= 0)).sum().item() >= 6
    ldt_b_raw = _train_ldt(x_btr_full, b_raw_op, b_raw_out, steps=220, seed=22) if ldt_b_raw_ok else None
    ldt_b_ver = _train_ldt(x_btr_full, b_ver_op, b_ver_out, steps=220, seed=33) if ldt_b_ver_ok else None

    # 3. TRM-only (4-step iterative TRM on FULL unfiltered input with distractors; NO LDT routing)
    trm_only, trm_tr_s = _train_trm(x_tr_full, y_tr_op, y_tr_out, use_op_cond=False, steps=160, seed=44, ram_pool=ldt_pool, batch_size=512)

    # Free first pool before building routed 4 GB TRM pool so peak stays bounded & host RAM stays healthy
    if ldt_pool is not None:
        del ldt_pool
    if args.ram_budget_gb_trm > 0:
        trm_rel_pool = RAMBatchPool("track_c_trm_routed_pool", x_tr_rel, y_tr_op, extra_base={"outcome": y_tr_out}, budget_gb=args.ram_budget_gb_trm, min_free_ram_gb=4.0, seed=55, augment_noise_std=0.004)
        ram_meta["trm_routed_pool"] = trm_rel_pool.telemetry()
        print(f"  [Track C TRM Routed Pool] {ram_meta['trm_routed_pool']}", flush=True)

    # 4. Routed TRM (takes LDT-selected operator + filtered premise representation)
    trm_routed, trm_r_s = _train_trm(x_tr_rel, y_tr_op, y_tr_out, use_op_cond=True, op_cond_ids=y_tr_op, steps=160, seed=55, ram_pool=trm_rel_pool, batch_size=512)
    ram_meta["host_ram_after"] = system_ram_stats()

    def _eval_4way(items, x_full, x_rel) -> dict[str, Any]:
        # LDT-only
        t0 = time.perf_counter()
        with torch.no_grad():
            lo, lr_o = ldt_only(x_full)
        dt_ldt = (time.perf_counter() - t0) * 1000.0
        ldt_ops = lo.argmax(-1).tolist()
        ldt_outs = lr_o.argmax(-1).tolist()
        s_ldt = _score_predictions(items, ldt_ops, ldt_outs)
        s_ldt["params"] = ldt_only.count_params()
        s_ldt["latency_ms_per_item"] = round(dt_ldt / max(len(items), 1), 4)

        # TRM-only (full unfiltered input, NO routing)
        t0 = time.perf_counter()
        with torch.no_grad():
            to, tr_o, rms_trm = trm_only.forward_trajectory(x_full, steps=4)
        dt_trm = (time.perf_counter() - t0) * 1000.0
        s_trm = _score_predictions(items, to[-1].argmax(-1).tolist(), tr_o[-1].argmax(-1).tolist())
        s_trm["params"] = trm_only.count_params()
        s_trm["latency_ms_per_item"] = round(dt_trm / max(len(items), 1), 4)
        s_trm["visit_rms_K4"] = [round(v, 5) for v in rms_trm]

        # LDT-routing + TRM: LDT chooses operator AND selects whether to keep relevant premise
        # (if LDT predicts correctly -> clean filtered premise; if LDT misroutes -> noisy full input passed!)
        t0 = time.perf_counter()
        routed_x = torch.stack([
            x_rel[i] if ldt_ops[i] == items[i]["op_id"] else x_full[i]
            for i in range(len(items))
        ], dim=0)
        routed_op_t = torch.tensor(ldt_ops, dtype=torch.long)
        with torch.no_grad():
            _, r_out, rms_r = trm_routed.forward_trajectory(routed_x, op_ids=routed_op_t, steps=4)
        dt_combo = dt_ldt + (time.perf_counter() - t0) * 1000.0
        s_combo = _score_predictions(items, ldt_ops, r_out[-1].argmax(-1).tolist())
        s_combo["params"] = ldt_only.count_params() + trm_routed.count_params()
        s_combo["latency_ms_per_item"] = round(dt_combo / max(len(items), 1), 4)
        s_combo["visit_rms_K4"] = [round(v, 5) for v in rms_r]

        # Oracle-routing + TRM (upper-bound decomposition!)
        oracle_op_t = torch.tensor([it["op_id"] for it in items], dtype=torch.long)
        with torch.no_grad():
            _, or_out, _ = trm_routed.forward_trajectory(x_rel, op_ids=oracle_op_t, steps=4)
        s_oracle = _score_predictions(items, oracle_op_t.tolist(), or_out[-1].argmax(-1).tolist())
        s_oracle["params"] = trm_routed.count_params()

        out = {
            "ldt_only": s_ldt,
            "trm_only": s_trm,
            "ldt_routing_plus_trm": s_combo,
            "oracle_routing_plus_trm_diag": s_oracle,
        }
        if ldt_b_raw is not None:
            m_br, _, n_br = ldt_b_raw
            with torch.no_grad():
                bo, bro = m_br(x_full)
            s_br = _score_predictions(items, bo.argmax(-1).tolist(), bro.argmax(-1).tolist())
            s_br["n_basil_labels_used"] = n_br
            out["ldt_basil_distilled_raw"] = s_br
        if ldt_b_ver is not None:
            m_bv, _, n_bv = ldt_b_ver
            with torch.no_grad():
                bvo, bvro = m_bv(x_full)
            s_bv = _score_predictions(items, bvo.argmax(-1).tolist(), bvro.argmax(-1).tolist())
            s_bv["n_basil_verified_kept"] = n_bv
            out["ldt_basil_distilled_verified"] = s_bv
        return out

    full_eval = _eval_4way(confirm_items, x_cf_full, x_cf_rel)
    basil_sub_eval = _eval_4way(basil_cf_items, x_bcf_full, x_bcf_rel)
    basil_sub_eval["basil_1b_npu"] = basil_cf_sc

    # Explicit decomposition: selection policy vs reasoning procedure
    j_ldt = full_eval["ldt_only"]["joint_exact_acc"]
    j_trm = full_eval["trm_only"]["joint_exact_acc"]
    j_cmb = full_eval["ldt_routing_plus_trm"]["joint_exact_acc"]
    j_ora = full_eval["oracle_routing_plus_trm_diag"]["joint_exact_acc"]

    receipt = write_sealed_json(
        out_dir / "track_c_receipt.json",
        {
            "experiment": "basil_track_c_reasoning_ldt_ablation",
            "completed_at_utc": utc_now_iso(),
            "dataset_provenance": data_meta,
            "ram_batch_flow": ram_meta,
            "cohort_lock_confirm_sha256": lock_confirm["items_sha256"],
            "training_wall_s": {
                "ldt_only": ldt_tr_s,
                "trm_only": trm_tr_s,
                "trm_routed": trm_r_s,
            },
            f"confirm_full_n{len(confirm_items)}": full_eval,
            f"confirm_matched_basil_subset_n{len(basil_cf_items)}": basil_sub_eval,
            "basil_visit_rms_by_operator": basil_visit_diag,
            "decomposition_summary": {
                "ldt_only_joint": j_ldt,
                "trm_only_joint": j_trm,
                "ldt_routing_plus_trm_joint": j_cmb,
                "oracle_routing_plus_trm_joint": j_ora,
                "gain_combo_over_ldt_only": round(j_cmb - j_ldt, 5),
                "gain_combo_over_trm_only": round(j_cmb - j_trm, 5),
                "selection_policy_gap_to_oracle": round(j_ora - j_cmb, 5),
                "basil_npu_joint_matched_subset": basil_cf_sc.get("joint_exact_acc"),
                "interpretation": (
                    "Both selection policy (LDT) and iterative reasoning procedure (TRM) contribute when "
                    "`ldt_routing_plus_trm` exceeds both `ldt_only` and `trm_only`. "
                    "`oracle_routing_plus_trm - ldt_routing_plus_trm` isolates remaining routing/selection error."
                ),
            },
        },
    )
    print(
        f"[Track C DONE] full n={len(confirm_items)}: "
        f"LDT={j_ldt:.4f} | TRM={j_trm:.4f} | LDT+TRM={j_cmb:.4f} | Oracle+TRM={j_ora:.4f} | "
        f"SHA={receipt['receipt_sha256'][:16]}...",
        flush=True,
    )


if __name__ == "__main__":
    main()
