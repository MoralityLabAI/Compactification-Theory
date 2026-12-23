"""Focused Converged-Teacher Zero-SGD Compactification Check (CPU, ~90s).

Follow-up to Track A's 120-140 step budget receipt (`5b2947b435a9d2f6`), where the 4-task mixed
teacher (`mid6m_scratch`) remained near chance (`0.2760` confirm K4). Here we train a compact
TRM (`d_model=128, n_heads=4, d_ff=384, n_layers=2, K=4`, `443,550` params) to high convergence
on `logic_bool` + `state_track` (disjoint `train/dev/confirm` + `shifted_depth`), then run paired
zero-SGD direct mechanistic compactification (`d: 128 -> 64`, `hd: 32 -> 16`, `d_ff: 384 -> 160`)
comparing **step-balanced RMS-normalized CGC-01** vs **raw unnormalized covariance**, plus
`scratch` and `kl_distilled` at the matched compact size!
"""

from __future__ import annotations

import copy
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

_EXP_ROOT = Path(__file__).resolve().parents[1]
if str(_EXP_ROOT) not in sys.path:
    sys.path.insert(0, str(_EXP_ROOT))

from common.receipts import lock_cohort_manifest, utc_now_iso, write_sealed_json
from track_a_trm.data import FAMILY_VALID_CLASSES, generate_track_a_split
from track_a_trm.model import SUB1M_CFG, LoopedTRM, TRMConfig, compactify_trm_zero_sgd
from track_a_trm.run_track_a import _masked_family_ce, evaluate_trm


def _filter_fams(items, fams=("logic_bool", "state_track")):
    return [x for x in items if x["family"] in fams]


def _train_fast(model, tr, dv, targets, steps=450, bs=64, lr=4e-3, seed=42, soft=None, kd_alpha=0.0):
    torch.manual_seed(seed)
    np.random.seed(seed)
    x_tr = torch.tensor([it["input_ids"] for it in tr], dtype=torch.long)
    y_tr = torch.tensor(targets, dtype=torch.long)
    f_tr = [it["family"] for it in tr]
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=lr * 0.05)
    rng = np.random.default_rng(seed)
    t0 = time.perf_counter()
    model.train()
    for step in range(steps):
        idx = rng.integers(0, len(tr), size=bs)
        xb, yb = x_tr[idx], y_tr[idx]
        fb = [f_tr[int(i)] for i in idx]
        _, lgs = model.forward_trajectory(xb, steps=model.n_steps)
        loss = torch.tensor(0.0)
        ws = 0.0
        for si, lg in enumerate(lgs):
            w = float(si + 1)
            ce = _masked_family_ce(lg, yb, fb)
            if soft is not None and kd_alpha > 0.0 and si == len(lgs) - 1:
                sp = soft[idx]
                kl = -(sp * F.log_softmax(lg.float(), dim=-1)).sum(dim=-1).mean()
                loss = loss + w * ((1.0 - kd_alpha) * ce + kd_alpha * kl)
            else:
                loss = loss + w * ce
            ws += w
        loss = loss / ws
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
    dt = time.perf_counter() - t0
    return {"steps": steps, "train_wall_s": round(dt, 3)}


def main() -> None:
    torch.set_num_threads(6)
    out_dir = _EXP_ROOT / "track_a_trm" / "results"
    tr = _filter_fams(generate_track_a_split("train", 600, seed=20265101))
    dv = _filter_fams(generate_track_a_split("dev", 128, seed=20265202))
    cf = _filter_fams(generate_track_a_split("confirm", 160, seed=20265303))
    sh = _filter_fams(generate_track_a_split("confirm_shifted", 160, seed=20265404, shifted_depth=True))
    lock_cf = lock_cohort_manifest("track_a_converged_confirm", 20265303, cf)
    y_tr = [x["target_class"] for x in tr]
    dv_ids = torch.tensor([x["input_ids"] for x in dv], dtype=torch.long)

    # Compact config for matched scratch & KL baselines
    small_cfg = TRMConfig(d_model=64, n_heads=4, head_dim=16, d_ff=160, n_layers=2, n_steps=4)

    print("[Converged Check] Training teacher TRM (444K) on logic_bool + state_track...", flush=True)
    teacher = LoopedTRM(SUB1M_CFG)
    t_tr = _train_fast(teacher, tr, dv, y_tr, steps=380, bs=64, lr=3.5e-3, seed=7)
    t_cf = evaluate_trm(teacher, cf, torch.device("cpu"), eval_depths=(2, 4, 6, 8))
    t_sh = evaluate_trm(teacher, sh, torch.device("cpu"), eval_depths=(2, 4, 6, 8))
    print(f"  Teacher confirm K4={t_cf['by_depth']['K4']['exact_acc']:.4f} K8={t_cf['by_depth']['K8']['exact_acc']:.4f} shifted K4={t_sh['by_depth']['K4']['exact_acc']:.4f} rms_ratio={t_cf['visit_diagnostics']['rms_max_over_min']}", flush=True)

    # Zero-SGD direct compactification: step-balanced vs raw covariance
    m_bal, meta_bal = compactify_trm_zero_sgd(teacher, dv_ids, d_compact=64, head_dim_compact=16, d_ff_compact=160, step_balanced=True)
    m_raw, meta_raw = compactify_trm_zero_sgd(teacher, dv_ids, d_compact=64, head_dim_compact=16, d_ff_compact=160, step_balanced=False)

    bal_cf = evaluate_trm(m_bal, cf, torch.device("cpu"), eval_depths=(2, 4, 6, 8))
    bal_sh = evaluate_trm(m_bal, sh, torch.device("cpu"), eval_depths=(2, 4, 6, 8))
    raw_cf = evaluate_trm(m_raw, cf, torch.device("cpu"), eval_depths=(2, 4, 6, 8))
    raw_sh = evaluate_trm(m_raw, sh, torch.device("cpu"), eval_depths=(2, 4, 6, 8))

    # Short recovery fine-tune (40 steps)
    m_bal_ft = copy.deepcopy(m_bal)
    ft_meta = _train_fast(m_bal_ft, tr, dv, y_tr, steps=40, bs=64, lr=1.5e-3, seed=9)
    ft_cf = evaluate_trm(m_bal_ft, cf, torch.device("cpu"), eval_depths=(2, 4, 6, 8))
    ft_sh = evaluate_trm(m_bal_ft, sh, torch.device("cpu"), eval_depths=(2, 4, 6, 8))

    # Matched-size scratch & KL distillation baselines
    m_scr = LoopedTRM(small_cfg)
    scr_meta = _train_fast(m_scr, tr, dv, y_tr, steps=380, bs=64, lr=4e-3, seed=11)
    scr_cf = evaluate_trm(m_scr, cf, torch.device("cpu"), eval_depths=(2, 4, 6, 8))
    scr_sh = evaluate_trm(m_scr, sh, torch.device("cpu"), eval_depths=(2, 4, 6, 8))

    with torch.no_grad():
        x_tr_t = torch.tensor([it["input_ids"] for it in tr], dtype=torch.long)
        soft = F.softmax(teacher(x_tr_t, steps=4), dim=-1)
    m_kl = LoopedTRM(small_cfg)
    kl_meta = _train_fast(m_kl, tr, dv, y_tr, steps=380, bs=64, lr=4e-3, seed=11, soft=soft, kd_alpha=0.7)
    kl_cf = evaluate_trm(m_kl, cf, torch.device("cpu"), eval_depths=(2, 4, 6, 8))
    kl_sh = evaluate_trm(m_kl, sh, torch.device("cpu"), eval_depths=(2, 4, 6, 8))

    rows = {
        "teacher_444k": {"train": t_tr, "params": teacher.count_params(), "confirm": t_cf["by_depth"], "shifted": t_sh["by_depth"], "visit_diag": t_cf["visit_diagnostics"]},
        "zero_sgd_step_bal": {"meta": meta_bal, "params": m_bal.count_params(), "confirm": bal_cf["by_depth"], "shifted": bal_sh["by_depth"]},
        "zero_sgd_raw_cov": {"meta": meta_raw, "params": m_raw.count_params(), "confirm": raw_cf["by_depth"], "shifted": raw_sh["by_depth"]},
        "step_bal_plus_ft40": {"train": ft_meta, "params": m_bal_ft.count_params(), "confirm": ft_cf["by_depth"], "shifted": ft_sh["by_depth"]},
        "matched_scratch": {"train": scr_meta, "params": m_scr.count_params(), "confirm": scr_cf["by_depth"], "shifted": scr_sh["by_depth"]},
        "matched_kl_distill": {"train": kl_meta, "params": m_kl.count_params(), "confirm": kl_cf["by_depth"], "shifted": kl_sh["by_depth"]},
    }
    for k, v in rows.items():
        print(f"  [{k:20s}] p={v['params']:>7,} | cfK4={v['confirm']['K4']['exact_acc']:.4f} cfK8={v['confirm']['K8']['exact_acc']:.4f} | shK4={v['shifted']['K4']['exact_acc']:.4f}", flush=True)

    sealed = write_sealed_json(
        out_dir / "track_a_converged_compact_check.json",
        {
            "experiment": "track_a_converged_trm_step_balanced_check",
            "completed_at_utc": utc_now_iso(),
            "cohort_lock_confirm_sha256": lock_cf["items_sha256"],
            "tasks": ["logic_bool", "state_track"],
            "models": rows,
            "step_bal_minus_raw_confirm_K4": round(bal_cf["by_depth"]["K4"]["exact_acc"] - raw_cf["by_depth"]["K4"]["exact_acc"], 5),
        },
    )
    print(f"[Converged Check DONE] SHA={sealed['receipt_sha256'][:16]}...", flush=True)


if __name__ == "__main__":
    main()
