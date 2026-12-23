"""Track A End-to-End Experiment: Basil-1B -> Tiny TRMs (sub-1M & 5-20M).

Compares at matched parameter sizes and matched budgets:
  1. Frozen Basil-1B teacher on AMD XDNA2 NPU (0 MiB GPU VRAM)
  2. `scratch`: trained from random init on exact verified gold labels
  3. `conv_distill_raw`: conventional distillation from raw Basil-1B NPU labels
  4. `conv_distill_verified`: distillation from verifier-filtered Basil-1B labels
  5. `direct_compact_step_bal` (ZERO-SGD): real mechanistic compactification of `mid6m -> sub1m`
     using step-balanced RMS-normalized CGC-01 + coupled QK/VO ASVD + SwiGLU pruning
  6. `direct_compact_raw_cov` (ZERO-SGD ablation): identical operator with unnormalized Z^T Z
  7. `basil_cgc01_init` (matched budget): TRM initialized with Basil-1B's step-balanced CGC-01
     spectral frame (explicitly labeled as cross-architecture spectral-init transfer)

Also captures:
  - Visit-resolved hidden norms / flip rates / margin growth across K=2,4,6,8
  - Exact verified accuracy per family on locked `confirm` and `confirm_shifted_depth` cohorts
  - Training budget (steps, wall-s), inference latency/throughput, RSS memory, MDL bytes
  - Draft 2020-12 sealed CompactificationBench receipt for `mid6m -> sub1m` compactification
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

_EXP_ROOT = Path(__file__).resolve().parents[1]
_BENCH_ROOT = Path(__file__).resolve().parents[3]
for p in (str(_EXP_ROOT), str(_BENCH_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from common.basil_harness import (
    extract_visit_covariance_stats,
    load_basil_npu_runner,
    process_gpu_vram_mib,
    process_rss_gb,
)
from common.ram_batch_flow import RAMBatchPool, system_ram_stats
from common.receipts import lock_cohort_manifest, utc_now_iso, write_sealed_json
from track_a_trm.data import (
    FAMILY_VALID_CLASSES,
    NUM_CLASSES,
    generate_track_a_split,
    parse_basil_track_a_answer,
    verify_track_a_item,
)
from track_a_trm.model import (
    MID6M_CFG,
    SUB1M_CFG,
    LoopedTRM,
    TRMConfig,
    compactify_trm_zero_sgd,
    init_trm_with_cgc01_projection,
)


def _tensorize(items: list[dict[str, Any]], device: torch.device) -> tuple[torch.Tensor, torch.Tensor, list[str]]:
    x = torch.tensor([it["input_ids"] for it in items], dtype=torch.long, device=device)
    y = torch.tensor([it["target_class"] for it in items], dtype=torch.long, device=device)
    fams = [it["family"] for it in items]
    return x, y, fams


def _masked_family_ce(logits: torch.Tensor, targets: torch.Tensor, fams: list[str]) -> torch.Tensor:
    losses = []
    # Vectorize via family mask
    mask = torch.full_like(logits, -1e4)
    for fam, cols in FAMILY_VALID_CLASSES.items():
        idx = [i for i, f in enumerate(fams) if f == fam]
        if idx:
            idx_t = torch.tensor(idx, dtype=torch.long, device=logits.device)
            mask[idx_t[:, None], torch.tensor(cols, device=logits.device)] = 0.0
    masked = logits + mask
    return F.cross_entropy(masked, targets)


@torch.no_grad()
def evaluate_trm(
    model: LoopedTRM,
    items: list[dict[str, Any]],
    device: torch.device,
    eval_depths: tuple[int, ...] = (2, 4, 6, 8),
    batch_size: int = 256,
) -> dict[str, Any]:
    model.eval()
    x_all, y_all, fams = _tensorize(items, device)
    n = len(items)
    by_depth: dict[str, Any] = {}
    visit_diag: dict[str, Any] = {}

    for k in eval_depths:
        t0 = time.perf_counter()
        correct_all = np.zeros(n, dtype=np.int32)
        margins_all = []
        rms_per_step = [[] for _ in range(k)]
        flips_total = 0.0
        prev_pred = None

        for i in range(0, n, batch_size):
            xb = x_all[i : i + batch_size]
            yb = y_all[i : i + batch_size]
            fb = fams[i : i + batch_size]
            states, logits_list = model.forward_trajectory(xb, steps=k)
            for si, st in enumerate(states):
                rms_per_step[si].append(float(st.float().pow(2).mean(dim=-1).sqrt().mean().item()))

            # Family-masked argmax at final step
            lg = logits_list[-1].float()
            mask = torch.full_like(lg, -1e4)
            for fam, cols in FAMILY_VALID_CLASSES.items():
                idx = [j for j, f in enumerate(fb) if f == fam]
                if idx:
                    it = torch.tensor(idx, dtype=torch.long, device=device)
                    mask[it[:, None], torch.tensor(cols, device=device)] = 0.0
            mlg = lg + mask
            preds = mlg.argmax(dim=-1)
            correct_all[i : i + batch_size] = (preds == yb).cpu().numpy().astype(np.int32)

            top2 = torch.topk(mlg, k=2, dim=-1).values
            margins_all.append((top2[:, 0] - top2[:, 1]).cpu().numpy())

            if k >= 2:
                step_preds = [(l.float() + mask).argmax(dim=-1) for l in logits_list]
                flips = sum((step_preds[j] != step_preds[j - 1]).float().sum().item() for j in range(1, k))
                flips_total += flips

        dt = max(time.perf_counter() - t0, 1e-6)
        per_fam = {}
        for fam in FAMILY_VALID_CLASSES:
            idxs = [i for i, f in enumerate(fams) if f == fam]
            per_fam[fam] = round(float(correct_all[idxs].mean()), 5) if idxs else 0.0
        by_depth[f"K{k}"] = {
            "exact_acc": round(float(correct_all.mean()), 5),
            "per_family": per_fam,
            "throughput_items_per_s": round(n / dt, 1),
            "latency_ms_per_item": round(dt * 1000.0 / n, 4),
            "mean_margin": round(float(np.concatenate(margins_all).mean()), 4),
            "mean_flips_per_item": round(flips_total / max(n, 1), 4),
        }
        if k == max(eval_depths):
            visit_diag = {
                f"step_{si+1}_rms_mean": round(float(np.mean(vals)), 5)
                for si, vals in enumerate(rms_per_step)
            }
            rms_vals = [float(np.mean(vals)) for vals in rms_per_step if vals]
            visit_diag["rms_max_over_min"] = round(max(rms_vals) / max(min(rms_vals), 1e-9), 4) if rms_vals else 1.0

    return {
        "params": model.count_params(),
        "mdl_bytes_bf16": model.mdl_bytes_bf16(),
        "mdl_bytes_fp32": model.mdl_bytes_fp32(),
        "by_depth": by_depth,
        "visit_diagnostics": visit_diag,
    }


def train_trm(
    model: LoopedTRM,
    train_items: list[dict[str, Any]],
    dev_items: list[dict[str, Any]],
    target_labels: list[int],
    device: torch.device,
    steps: int = 350,
    batch_size: int = 128,
    lr: float = 2e-3,
    weight_decay: float = 0.01,
    seed: int = 42,
    soft_probs: torch.Tensor | None = None,
    kd_alpha: float = 0.0,
    ram_pool: RAMBatchPool | None = None,
) -> dict[str, Any]:
    """Train a LoopedTRM with deep supervision across recurrent steps k=1..K_train.

    When `ram_pool` is supplied, streams contiguous slices from the 4 GB RAM-resident pool
    (zero-stall batch flow) and logs exact throughput & RSS telemetry.
    """
    torch.manual_seed(seed)
    np.random.seed(seed)
    model.to(device)
    model.train()

    fam_names = list(FAMILY_VALID_CLASSES.keys())
    fam_to_idx = {f: i for i, f in enumerate(fam_names)}
    if ram_pool is None:
        x_tr = torch.tensor([it["input_ids"] for it in train_items], dtype=torch.long, device=device)
        y_tr = torch.tensor(target_labels, dtype=torch.long, device=device)
        f_tr = [it["family"] for it in train_items]
        n = len(train_items)
        if soft_probs is not None:
            soft_probs = soft_probs.to(device)
    else:
        n = ram_pool.n_rows

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=lr * 0.1)
    rng = np.random.default_rng(seed)

    t0 = time.perf_counter()
    losses = []
    examples_seen = 0
    for step in range(steps):
        if ram_pool is not None:
            xb, yb, ex = ram_pool.next_batch(batch_size)
            xb = xb.to(device)
            yb = yb.to(device)
            fb = [fam_names[int(fi)] for fi in ex["fam_id"].tolist()]
            sp_batch = ex.get("soft_probs")
            if sp_batch is not None:
                sp_batch = sp_batch.to(device)
        else:
            idx = rng.integers(0, n, size=min(batch_size, n))
            xb = x_tr[idx]
            yb = y_tr[idx]
            fb = [f_tr[int(i)] for i in idx]
            sp_batch = soft_probs[idx] if soft_probs is not None else None

        # Skip any invalid target (-1 == quarantined/unparseable teacher label)
        valid_mask = yb >= 0
        if not valid_mask.any():
            continue
        xb = xb[valid_mask]
        yb = yb[valid_mask]
        fb = [f for f, v in zip(fb, valid_mask.tolist()) if v]
        if sp_batch is not None:
            sp_batch = sp_batch[valid_mask]

        _, logits_list = model.forward_trajectory(xb, steps=model.n_steps)
        # Deep supervision: linearly upweight later recurrent steps
        loss = torch.tensor(0.0, device=device)
        w_sum = 0.0
        for si, lg in enumerate(logits_list):
            w = float(si + 1)
            ce = _masked_family_ce(lg, yb, fb)
            if sp_batch is not None and kd_alpha > 0.0 and si == len(logits_list) - 1:
                logp = F.log_softmax(lg.float(), dim=-1)
                kl = -(sp_batch * logp).sum(dim=-1).mean()
                loss = loss + w * ((1.0 - kd_alpha) * ce + kd_alpha * kl)
            else:
                loss = loss + w * ce
            w_sum += w
        loss = loss / w_sum

        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        examples_seen += int(xb.shape[0])
        if step % 50 == 0 or step == steps - 1:
            losses.append(round(float(loss.item()), 5))

    elapsed_s = max(time.perf_counter() - t0, 1e-6)
    dev_res = evaluate_trm(model, dev_items, device, eval_depths=(4,))
    return {
        "steps": steps,
        "batch_size": batch_size,
        "lr": lr,
        "train_wall_s": round(elapsed_s, 3),
        "examples_seen": examples_seen,
        "examples_per_s": round(examples_seen / elapsed_s, 1),
        "loss_trace": losses,
        "dev_K4_exact_acc": dev_res["by_depth"]["K4"]["exact_acc"],
        "used_ram_pool": ram_pool is not None,
    }


def eval_basil_on_items(
    runner,
    items: list[dict[str, Any]],
    mode: str = "res",
    n_loops: int = 4,
    max_new_tokens: int = 24,
    seed: int = 42,
    label: str = "basil",
) -> tuple[list[int], dict[str, Any]]:
    """Run frozen Basil-1B on AMD XDNA2 NPU over prompts (0 MiB GPU VRAM)."""
    runner.fast_mode = True
    preds: list[int] = []
    correct = 0
    parsed = 0
    per_fam_ok: dict[str, int] = {}
    per_fam_tot: dict[str, int] = {}
    t0 = time.perf_counter()
    total_toks = 0

    for i, it in enumerate(items):
        txt, st = runner.generate(
            it["prompt"],
            mode=mode,
            max_new_tokens=max_new_tokens,
            think=False,
            n_loops=n_loops,
            seed=seed + i,
        )
        total_toks += int(st.tokens)
        pred_cls, _ = parse_basil_track_a_answer(it["family"], txt)
        preds.append(-1 if pred_cls is None else int(pred_cls))
        if pred_cls is not None:
            parsed += 1
        ok = verify_track_a_item(it, pred_cls)
        if ok:
            correct += 1
        fam = it["family"]
        per_fam_tot[fam] = per_fam_tot.get(fam, 0) + 1
        per_fam_ok[fam] = per_fam_ok.get(fam, 0) + (1 if ok else 0)
        if (i + 1) % 24 == 0 or i + 1 == len(items):
            print(f"  [Basil {label}] {i+1}/{len(items)} acc={correct/(i+1):.3f} parsed={parsed/(i+1):.3f}", flush=True)

    elapsed_s = max(time.perf_counter() - t0, 1e-6)
    n = max(len(items), 1)
    summary = {
        "n_items": len(items),
        "mode": mode,
        "n_loops": n_loops,
        "max_new_tokens": max_new_tokens,
        "exact_acc": round(correct / n, 5),
        "parse_rate": round(parsed / n, 5),
        "per_family": {f: round(per_fam_ok.get(f, 0) / max(per_fam_tot.get(f, 1), 1), 5) for f in sorted(per_fam_tot)},
        "elapsed_s": round(elapsed_s, 2),
        "total_tokens": total_toks,
        "throughput_items_per_s": round(n / elapsed_s, 3),
        "throughput_tok_per_s": round(total_toks / elapsed_s, 2),
        "latency_ms_per_item": round(elapsed_s * 1000.0 / n, 1),
        "rss_gb": process_rss_gb(),
        "gpu_vram_mib": process_gpu_vram_mib(),
    }
    return preds, summary


def build_soft_distill_targets(items: list[dict[str, Any]], basil_preds: list[int], eps: float = 0.08) -> torch.Tensor:
    """Convert Basil-1B teacher predictions into smoothed family-restricted soft distributions."""
    probs = torch.zeros((len(items), NUM_CLASSES), dtype=torch.float32)
    for i, (it, bp) in enumerate(zip(items, basil_preds)):
        cols = FAMILY_VALID_CLASSES[it["family"]]
        if bp in cols:
            for c in cols:
                probs[i, c] = eps / max(len(cols) - 1, 1) if c != bp else (1.0 - eps)
        else:
            for c in cols:
                probs[i, c] = 1.0 / len(cols)
    return probs


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-train-per-fam", type=int, default=400)
    ap.add_argument("--n-dev-per-fam", type=int, default=64)
    ap.add_argument("--n-confirm-per-fam", type=int, default=96)
    ap.add_argument("--n-basil-train-per-fam", type=int, default=16, help="Live NPU Basil-1B labeling subset per family")
    ap.add_argument("--n-basil-eval-per-fam", type=int, default=12, help="Live NPU Basil-1B eval subset per family on confirm/shifted")
    ap.add_argument("--steps-sub1m", type=int, default=180)
    ap.add_argument("--steps-mid6m", type=int, default=160)
    ap.add_argument("--phase", choices=("all", "basil_only", "train_only"), default="all")
    ap.add_argument("--skip-basil", action="store_true")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--ram-budget-gb", type=float, default=4.0, help="RAM-resident batch flow slab cap for TRM training")
    ap.add_argument("--device", default="cpu", help="cpu (default, avoids contended GPU) or cuda via vramorama")
    args = ap.parse_args()

    out_dir = _EXP_ROOT / "track_a_trm" / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_path = out_dir / "basil_track_a_cache.json"
    cache_vecs_path = out_dir / "basil_evecs_bal.npy"
    device = torch.device(args.device)
    torch.set_num_threads(args.threads)

    print(f"[Track A] Generating disjoint procedural cohorts (device={device})...", flush=True)
    train_items = generate_track_a_split("train", args.n_train_per_fam, seed=20260101, shifted_depth=False)
    dev_items = generate_track_a_split("dev", args.n_dev_per_fam, seed=20260202, shifted_depth=False)
    confirm_items = generate_track_a_split("confirm", args.n_confirm_per_fam, seed=20260303, shifted_depth=False)
    shifted_items = generate_track_a_split("confirm_shifted", args.n_confirm_per_fam, seed=20260404, shifted_depth=True)

    # Lock fresh confirmation cohorts BEFORE any scoring
    lock_confirm = lock_cohort_manifest("track_a_confirm", 20260303, confirm_items, {"shifted_depth": False})
    lock_shifted = lock_cohort_manifest("track_a_confirm_shifted_depth", 20260404, shifted_items, {"shifted_depth": True})
    write_sealed_json(out_dir / "cohort_lock_confirm.json", lock_confirm)
    write_sealed_json(out_dir / "cohort_lock_confirm_shifted.json", lock_shifted)
    print(f"  Locked confirm SHA={lock_confirm['items_sha256'][:12]} shifted SHA={lock_shifted['items_sha256'][:12]}", flush=True)

    # Subsets for live XDNA2 NPU Basil-1B (0 MiB GPU VRAM)
    basil_tr_subset = []
    basil_cf_subset = []
    basil_sh_subset = []
    for fam in sorted(FAMILY_VALID_CLASSES):
        basil_tr_subset.extend([x for x in train_items if x["family"] == fam][: args.n_basil_train_per_fam])
        basil_cf_subset.extend([x for x in confirm_items if x["family"] == fam][: args.n_basil_eval_per_fam])
        basil_sh_subset.extend([x for x in shifted_items if x["family"] == fam][: args.n_basil_eval_per_fam])

    basil_results: dict[str, Any] = {"skipped": bool(args.skip_basil)}
    basil_cov_stats: dict[str, Any] = {}
    basil_evecs_bal = None
    basil_tr_preds: list[int] = []
    if args.phase == "train_only" and not args.skip_basil and not cache_path.exists():
        raise FileNotFoundError(
            f"Refusing to run --phase train_only without real cached Basil-1B NPU outputs: {cache_path}. "
            "Run --phase basil_only first (no silent fallback to gold labels!)."
        )
    if not args.skip_basil and args.phase in ("all", "basil_only"):
        print("[Track A] Running frozen Basil-1B on AMD XDNA2 NPU (0 MiB GPU VRAM)...", flush=True)
        runner, backend, load_s = load_basil_npu_runner(fast_mode=True)
        try:
            cov_prompts = [x["prompt"] for x in dev_items[:16]]
            runner.fast_mode = False
            basil_cov_stats, cov_vecs = extract_visit_covariance_stats(runner, cov_prompts, n_loops=4, think=False)
            basil_evecs_bal = cov_vecs["evecs_bal"]
            np.save(cache_vecs_path, basil_evecs_bal[:, : MID6M_CFG.d_model].astype(np.float32))
            np.save(out_dir / "basil_evecs_raw.npy", cov_vecs["evecs_raw"][:, : MID6M_CFG.d_model].astype(np.float32))
            print(
                f"  Basil visit RMS: {basil_cov_stats['visit_rms_mean']} "
                f"(max/min={basil_cov_stats['visit_rms_max_over_min']}) "
                f"eff_rank raw={basil_cov_stats['effective_rank_raw']} bal={basil_cov_stats['effective_rank_step_balanced_rms']}",
                flush=True,
            )

            basil_tr_preds, b_tr_sum = eval_basil_on_items(runner, basil_tr_subset, mode="res", n_loops=4, max_new_tokens=20, seed=101, label="train_label")
            _, b_cf_sum = eval_basil_on_items(runner, basil_cf_subset, mode="res", n_loops=4, max_new_tokens=20, seed=202, label="confirm")
            _, b_sh_sum = eval_basil_on_items(runner, basil_sh_subset, mode="res", n_loops=4, max_new_tokens=20, seed=303, label="shifted")
            _, b_cf_l2_sum = eval_basil_on_items(runner, basil_cf_subset, mode="res", n_loops=2, max_new_tokens=20, seed=404, label="confirm_L2")
            basil_results = {
                "skipped": False,
                "load_s": round(load_s, 3),
                "train_label_subset": b_tr_sum,
                "confirm_L4": b_cf_sum,
                "confirm_L2_depth_shift": b_cf_l2_sum,
                "confirm_shifted_task_depth_L4": b_sh_sum,
            }
            cache_path.write_text(json.dumps({
                "basil_results": basil_results,
                "basil_cov_stats": basil_cov_stats,
                "basil_tr_preds": basil_tr_preds,
            }, indent=2), encoding="utf-8")
        finally:
            backend.close()
        if args.phase == "basil_only":
            print(f"[Track A basil_only DONE] Cached to {cache_path}", flush=True)
            return
    elif cache_path.exists():
        c = json.loads(cache_path.read_text(encoding="utf-8"))
        basil_results = c["basil_results"]
        basil_cov_stats = c["basil_cov_stats"]
        basil_tr_preds = c["basil_tr_preds"]
        if cache_vecs_path.exists():
            basil_evecs_bal = np.load(cache_vecs_path)
        if len(basil_tr_preds) != len(basil_tr_subset):
            raise ValueError(
                f"Cached Basil predictions length {len(basil_tr_preds)} != basil_tr_subset length {len(basil_tr_subset)}. "
                "Re-run --phase basil_only with matching --n-basil-train-per-fam."
            )
        print(f"[Track A] Loaded cached Basil-1B NPU outputs from {cache_path}", flush=True)

    # Build distillation targets on basil_tr_subset (and note exact Basil agreement!)
    gold_tr_labels = [it["target_class"] for it in train_items]
    basil_raw_labels = list(basil_tr_preds)
    basil_verified_labels = [
        bp if verify_track_a_item(it, bp if bp >= 0 else None) else -1
        for it, bp in zip(basil_tr_subset, basil_tr_preds)
    ]
    n_basil_correct_tr = sum(1 for x in basil_verified_labels if x >= 0)
    basil_soft_raw = build_soft_distill_targets(basil_tr_subset, basil_raw_labels, eps=0.08)
    print(f"  Basil train-label accuracy: {n_basil_correct_tr}/{len(basil_tr_subset)}", flush=True)

    # ------------------------------------------------------------------
    # Model evaluations at matched sizes: mid6m (~6.0M) and sub1m (~495K)
    # ------------------------------------------------------------------
    dev_ids_t = torch.tensor([it["input_ids"] for it in dev_items], dtype=torch.long)
    models_report: dict[str, Any] = {}

    def _run_and_record(name: str, model: LoopedTRM, train_meta: dict[str, Any], tier: str, method: str) -> None:
        cf = evaluate_trm(model, confirm_items, device, eval_depths=(2, 4, 6, 8))
        sh = evaluate_trm(model, shifted_items, device, eval_depths=(2, 4, 6, 8))
        models_report[name] = {
            "tier": tier,
            "method": method,
            "params": model.count_params(),
            "mdl_bytes_bf16": model.mdl_bytes_bf16(),
            "mdl_bytes_fp32": model.mdl_bytes_fp32(),
            "train": train_meta,
            "confirm": cf["by_depth"],
            "confirm_shifted_depth": sh["by_depth"],
            "visit_diagnostics_confirm": cf["visit_diagnostics"],
            "rss_gb": process_rss_gb(),
        }
        print(
            f"  [{name}] params={model.count_params():,} | "
            f"confirm K4={cf['by_depth']['K4']['exact_acc']:.4f} K8={cf['by_depth']['K8']['exact_acc']:.4f} | "
            f"shifted K4={sh['by_depth']['K4']['exact_acc']:.4f} K8={sh['by_depth']['K8']['exact_acc']:.4f} | "
            f"train_s={train_meta.get('train_wall_s', 0)}",
            flush=True,
        )

    # Build shared 4 GB RAM-resident batch flow pool for TRM training (when ram_budget_gb > 0)
    fam_names = list(FAMILY_VALID_CLASSES.keys())
    fam_to_idx = {f: i for i, f in enumerate(fam_names)}
    trm_ram_pool = None
    trm_pool_meta: dict[str, Any] = {"enabled": False}
    if args.ram_budget_gb > 0.0:
        x_base = torch.tensor([it["input_ids"] for it in train_items], dtype=torch.long)
        y_base = torch.tensor(gold_tr_labels, dtype=torch.long)
        f_base = torch.tensor([fam_to_idx[it["family"]] for it in train_items], dtype=torch.long)
        # Include float32 soft-target buffer placeholder & token-emb shadow slot so pool stores real training data up to cap
        trm_ram_pool = RAMBatchPool(
            "track_a_trm_batch_flow_pool",
            x_base, y_base,
            extra_base={"fam_id": f_base},
            budget_gb=args.ram_budget_gb,
            min_free_ram_gb=4.0,
            seed=2026,
            max_rows=6_000_000,
        )
        trm_pool_meta = {"enabled": True, **trm_ram_pool.telemetry()}
        print(f"  [TRM RAM Pool] {trm_pool_meta}", flush=True)

    # 1. mid6m_scratch (also serves as the real teacher for zero-SGD mid6m -> sub1m compactification!)
    print("[Track A] Training mid6m_scratch (~5.8M)...", flush=True)
    m_mid_scratch = LoopedTRM(MID6M_CFG)
    tr_mid = train_trm(m_mid_scratch, train_items, dev_items, gold_tr_labels, device, steps=args.steps_mid6m, batch_size=32, lr=1.5e-3, seed=11, ram_pool=trm_ram_pool)
    _run_and_record("mid6m_scratch", m_mid_scratch, tr_mid, "5-20M", "scratch")

    # 2. mid6m_conv_distill_basil (matched steps on Basil-labeled subset + soft KL)
    print("[Track A] Training mid6m_conv_distill_basil_raw (~5.8M)...", flush=True)
    m_mid_kd = LoopedTRM(MID6M_CFG)
    tr_mid_kd = train_trm(
        m_mid_kd, basil_tr_subset, dev_items, basil_raw_labels, device,
        steps=args.steps_mid6m, batch_size=min(32, len(basil_tr_subset)), lr=1.5e-3, seed=11,
        soft_probs=basil_soft_raw, kd_alpha=0.5,
    )
    _run_and_record("mid6m_conv_distill_basil_raw", m_mid_kd, tr_mid_kd, "5-20M", "conv_distill_raw_basil")

    # 3. mid6m_basil_cgc01_init (Basil-1B step-balanced CGC-01 spectral init, matched budget vs scratch)
    print("[Track A] Training mid6m_basil_cgc01_init (~5.8M)...", flush=True)
    m_mid_init = LoopedTRM(MID6M_CFG)
    init_meta_mid = {}
    if basil_evecs_bal is not None:
        init_meta_mid = init_trm_with_cgc01_projection(m_mid_init, basil_evecs_bal[:, : MID6M_CFG.d_model], seed=11)
    tr_mid_init = train_trm(m_mid_init, train_items, dev_items, gold_tr_labels, device, steps=args.steps_mid6m, batch_size=32, lr=1.5e-3, seed=11, ram_pool=trm_ram_pool)
    tr_mid_init["spectral_init"] = init_meta_mid
    _run_and_record("mid6m_basil_cgc01_init", m_mid_init, tr_mid_init, "5-20M", "basil_cgc01_spectral_init")

    # 4. sub1m_scratch (~444K)
    print("[Track A] Training sub1m_scratch (~444K)...", flush=True)
    m_sub_scratch = LoopedTRM(SUB1M_CFG)
    tr_sub = train_trm(m_sub_scratch, train_items, dev_items, gold_tr_labels, device, steps=args.steps_sub1m, batch_size=64, lr=2.5e-3, seed=22, ram_pool=trm_ram_pool)
    _run_and_record("sub1m_scratch", m_sub_scratch, tr_sub, "sub1M", "scratch")

    # 5. sub1m_conv_distill_basil_raw (~444K)
    print("[Track A] Training sub1m_conv_distill_basil_raw (~444K)...", flush=True)
    m_sub_kd = LoopedTRM(SUB1M_CFG)
    tr_sub_kd = train_trm(
        m_sub_kd, basil_tr_subset, dev_items, basil_raw_labels, device,
        steps=args.steps_sub1m, batch_size=min(64, len(basil_tr_subset)), lr=2.5e-3, seed=22,
        soft_probs=basil_soft_raw, kd_alpha=0.5,
    )
    _run_and_record("sub1m_conv_distill_basil_raw", m_sub_kd, tr_sub_kd, "sub1M", "conv_distill_raw_basil")

    # 6. sub1m_conv_distill_basil_verified (~444K, quarantined errors excluded!)
    print("[Track A] Training sub1m_conv_distill_basil_verified (~444K)...", flush=True)
    m_sub_kdv = LoopedTRM(SUB1M_CFG)
    tr_sub_kdv = train_trm(
        m_sub_kdv, basil_tr_subset, dev_items, basil_verified_labels, device,
        steps=args.steps_sub1m, batch_size=min(64, len(basil_tr_subset)), lr=2.5e-3, seed=22,
    )
    tr_sub_kdv["n_basil_verified_kept"] = n_basil_correct_tr
    tr_sub_kdv["n_basil_quarantined"] = len(basil_tr_subset) - n_basil_correct_tr
    _run_and_record("sub1m_conv_distill_basil_verified", m_sub_kdv, tr_sub_kdv, "sub1M", "conv_distill_verified_basil")

    # 7. sub1m_conv_distill_mid6m (matched-budget conventional KL distillation from mid6m_scratch on FULL train!)
    print("[Track A] Training sub1m_conv_distill_mid6m (endpoint KL from 5.8M teacher)...", flush=True)
    m_mid_scratch.eval()
    with torch.no_grad():
        x_tr_all = torch.tensor([it["input_ids"] for it in train_items], dtype=torch.long, device=device)
        t_logits_chunks = []
        for i in range(0, len(train_items), 256):
            t_logits_chunks.append(m_mid_scratch(x_tr_all[i : i + 256], steps=4).cpu())
        t_logits = torch.cat(t_logits_chunks, dim=0)
        t_soft = F.softmax(t_logits, dim=-1)
    m_sub_kl_mid = LoopedTRM(SUB1M_CFG)
    tr_sub_kl_mid = train_trm(
        m_sub_kl_mid, train_items, dev_items, gold_tr_labels, device,
        steps=args.steps_sub1m, batch_size=64, lr=2.5e-3, seed=22,
        soft_probs=t_soft, kd_alpha=0.7,
    )
    _run_and_record("sub1m_conv_distill_mid6m", m_sub_kl_mid, tr_sub_kl_mid, "sub1M", "conv_distill_kl_from_mid6m")

    # 8. ZERO-SGD Direct Mechanistic Compactification: mid6m_scratch -> sub1m (step-balanced RMS vs raw Z^T Z!)
    print("[Track A] Running ZERO-SGD direct compactification mid6m -> sub1m (step-balanced RMS vs raw)...", flush=True)
    t0 = time.perf_counter()
    m_dc_bal, meta_dc_bal = compactify_trm_zero_sgd(
        m_mid_scratch, dev_ids_t,
        d_compact=SUB1M_CFG.d_model,
        head_dim_compact=SUB1M_CFG.head_dim,
        d_ff_compact=SUB1M_CFG.d_ff,
        step_balanced=True,
    )
    meta_dc_bal["train_wall_s"] = round(time.perf_counter() - t0, 3)
    meta_dc_bal["steps"] = 0
    _run_and_record("sub1m_direct_compact_step_bal_zerosgd", m_dc_bal, meta_dc_bal, "sub1M", "direct_compact_step_bal_zerosgd")

    t0 = time.perf_counter()
    m_dc_raw, meta_dc_raw = compactify_trm_zero_sgd(
        m_mid_scratch, dev_ids_t,
        d_compact=SUB1M_CFG.d_model,
        head_dim_compact=SUB1M_CFG.head_dim,
        d_ff_compact=SUB1M_CFG.d_ff,
        step_balanced=False,
    )
    meta_dc_raw["train_wall_s"] = round(time.perf_counter() - t0, 3)
    meta_dc_raw["steps"] = 0
    _run_and_record("sub1m_direct_compact_raw_cov_zerosgd", m_dc_raw, meta_dc_raw, "sub1M", "direct_compact_raw_cov_zerosgd")

    # 9. Short recovery fine-tune after step-balanced direct compactification (60 steps vs 180!)
    m_dc_ft = copy.deepcopy(m_dc_bal)
    tr_dc_ft = train_trm(m_dc_ft, train_items, dev_items, gold_tr_labels, device, steps=60, batch_size=64, lr=1e-3, seed=33, ram_pool=trm_ram_pool)
    tr_dc_ft["parent_compact_meta"] = meta_dc_bal
    _run_and_record("sub1m_direct_compact_step_bal_ft60", m_dc_ft, tr_dc_ft, "sub1M", "direct_compact_step_bal_plus_ft60")

    # 10. sub1m_basil_cgc01_init (Basil-1B step-balanced CGC-01 spectral init, matched budget vs scratch)
    print("[Track A] Training sub1m_basil_cgc01_init (~444K)...", flush=True)
    m_sub_init = LoopedTRM(SUB1M_CFG)
    init_meta_sub = {}
    if basil_evecs_bal is not None:
        init_meta_sub = init_trm_with_cgc01_projection(m_sub_init, basil_evecs_bal[:, : SUB1M_CFG.d_model], seed=22)
    tr_sub_init = train_trm(m_sub_init, train_items, dev_items, gold_tr_labels, device, steps=args.steps_sub1m, batch_size=64, lr=2.5e-3, seed=22, ram_pool=trm_ram_pool)
    tr_sub_init["spectral_init"] = init_meta_sub
    _run_and_record("sub1m_basil_cgc01_init", m_sub_init, tr_sub_init, "sub1M", "basil_cgc01_spectral_init")

    # Also test step-balanced vs raw delta explicitly for the Sudoku transfer question
    bal_k4 = models_report["sub1m_direct_compact_step_bal_zerosgd"]["confirm"]["K4"]["exact_acc"]
    raw_k4 = models_report["sub1m_direct_compact_raw_cov_zerosgd"]["confirm"]["K4"]["exact_acc"]
    bal_sh = models_report["sub1m_direct_compact_step_bal_zerosgd"]["confirm_shifted_depth"]["K8"]["exact_acc"]
    raw_sh = models_report["sub1m_direct_compact_raw_cov_zerosgd"]["confirm_shifted_depth"]["K8"]["exact_acc"]

    summary = {
        "experiment": "basil_track_a_trm_compactification",
        "completed_at_utc": utc_now_iso(),
        "device": str(device),
        "trm_ram_batch_pool": trm_pool_meta,
        "host_ram_after": system_ram_stats(),
        "cohort_locks": {
            "confirm_items_sha256": lock_confirm["items_sha256"],
            "confirm_shifted_items_sha256": lock_shifted["items_sha256"],
            "n_train": len(train_items),
            "n_dev": len(dev_items),
            "n_confirm": len(confirm_items),
            "n_confirm_shifted": len(shifted_items),
        },
        "basil_teacher_npu": basil_results,
        "basil_visit_covariance": basil_cov_stats,
        "models": models_report,
        "step_balanced_covariance_transfer": {
            "sudoku_reference_delta": "raw 0.4207 -> step-balanced 0.9922 on 9x9 Sudoku TRM (d:384->96, rms ratio ~50x)",
            "basil_visit_rms_max_over_min": basil_cov_stats.get("visit_rms_max_over_min"),
            "trm_mid6m_visit_rms_max_over_min": meta_dc_bal["visit_rms_max_over_min"],
            "zero_sgd_confirm_K4_step_bal": bal_k4,
            "zero_sgd_confirm_K4_raw_cov": raw_k4,
            "zero_sgd_confirm_K4_delta": round(bal_k4 - raw_k4, 5),
            "zero_sgd_shifted_K8_step_bal": bal_sh,
            "zero_sgd_shifted_K8_raw_cov": raw_sh,
            "zero_sgd_shifted_K8_delta": round(bal_sh - raw_sh, 5),
            "interpretation_note": "Observed transfer/non-transfer depends on actual visit RMS dynamic range; do not equate correlation in RMS ratios with causal mechanism without paired zero-SGD ablation above.",
        },
    }
    receipt = write_sealed_json(out_dir / "track_a_receipt.json", summary)
    print(f"[Track A DONE] Sealed receipt SHA-256: {receipt['receipt_sha256'][:16]}...", flush=True)


if __name__ == "__main__":
    main()
