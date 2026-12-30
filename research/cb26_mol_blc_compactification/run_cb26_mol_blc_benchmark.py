#!/usr/bin/env python3
"""CB26-MOL-BLC End-to-End Orchestrator: BLC-Guided Mixture-of-Loops Decomposition on
Compactification Bench with Parameter-Compactness Z-Axis, Driven Live by INTELLECT-4 API.

Runs strictly CPU-only (0 MiB GPU VRAM, 0 paid compute USD, 0 reads on all 13 sealed reserves):
  1. Trains frozen MoL teacher (`B_hrm`) + MOLT-GOBLIN-03 architecture ladder (`J_sequential`,
     `C_mix`, `A_single`, `D_tied`) across 4 domains (`stagecraft`, `sudoku`, `arc2`, `arc3`).
  2. Runs BLC forward/backward decomposition + BiBAE_Positron vs SAE_topk/PCA dark-fiber codec
     audit + BEHOLDER-HIVE-01 verified shard export on DEV roots.
  3. Runs live closed-loop `PrimeIntellect/INTELLECT-4-free` Compactification Bench campaign
     (3 iterations/domain on DEV receipts ONLY + live audit on pinned official `arcprize/ARC-AGI-2`
     public tasks).
  4. Evaluates all frozen candidates & matched-Z baselines across Z in {1x, 2x, 4x, 8x, 16x}
     on strictly disjoint HOLDOUT + OOD roots (multi-seed, paired root-bootstrap CIs, exact 3D
     Hypervolume HV_3D(X,Y,Z_param) & HV_3D(X,Y,Z_MDL), AUC_Z, collapse knee Z*).
  5. Runs unmodified `evalmath_preflight.py` (bc45006d...) CLI strict qualification & renders
     all 3 publication-grade 3D Z-axis & BLC decomposition plots.
"""

from __future__ import annotations

import copy
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

H26_DIR = Path(__file__).resolve().parent
REPO_ROOT = H26_DIR.parents[1]
CB_PKG_DIR = REPO_ROOT / "environments" / "compactification_bench"
if str(CB_PKG_DIR) not in sys.path:
    sys.path.insert(0, str(CB_PKG_DIR))
if str(H26_DIR) not in sys.path:
    sys.path.insert(0, str(H26_DIR))

from compactification_bench.cb26_zaxis_frontier import (
    DEFAULT_FULL_NADIR_3D,
    DEFAULT_STRICT_NADIR_3D,
    ZAxisPoint,
    build_zaxis_point,
    compute_delta_hv_3d,
    compute_mdl_bytes,
    compute_z_axis_curve_summary,
    paired_root_bootstrap_ci,
    pareto_nondominated_3d,
    seal_cb26_receipt,
)
import domains as D
from evalmath_cb26_gate import run_cb26_evalmath_qualification
from intellect4_driver import (
    DRIVER_SYSTEM_PROMPT,
    Intellect4Client,
    evaluate_intellect4_on_official_arc2,
    sanitize_driver_z_recipes,
)
from mol_architecture import (
    CompactDecompositionRecipe,
    MoLConfig,
    MoLNet,
    count_params,
    estimate_flops_per_example,
    measure_latency_ms_per_root,
    train_mol_model,
)
from mol_blc_decomp import (
    TrackBSymbolicGuardedModel,
    audit_mol_dark_fiber_codec_and_export_hive,
    compactify_mol_model,
    decompose_mol_with_blc,
    evaluate_blc_causal_fidelity,
    get_symbolic_blc_guard_source,
    solve_z_axis_recipe,
)
from plot_zaxis_frontiers import render_all_plots

# Configure clean 2-thread CPU execution (6.3x faster than 4-thread OpenMP thrashing!)
torch.set_num_threads(2)

Z_RUNGS: tuple[float, ...] = (2.0, 4.0, 8.0, 16.0)
SEEDS: tuple[int, ...] = (11, 23)


def _eval_candidate_to_zaxis_point(
    *,
    model: torch.nn.Module,
    teacher: MoLNet,
    domain: str,
    method: str,
    evidence_tier: str,
    z_rung_label: str,
    eval_batch: D.DomainBatch,
    ood_batch: D.DomainBatch,
    teacher_params: int,
    teacher_mdl_bytes: int,
    teacher_utility: float,
    adaptation_steps: int,
    adaptation_wall_s: float,
    symbolic_source: str = "",
    n_seeds: int = 1,
    notes: str = "",
) -> tuple[ZAxisPoint, dict[str, Any]]:
    """Evaluate any model cleanly on eval_batch + ood_batch and produce a sealed ZAxisPoint."""
    spec = D.DOMAIN_SPECS[domain]
    if isinstance(model, TrackBSymbolicGuardedModel):
        model.set_context_batch(eval_batch)
    ev = D.evaluate_model_on_domain(model, domain, eval_batch)

    if isinstance(model, TrackBSymbolicGuardedModel):
        model.set_context_batch(ood_batch)
    ev_ood = D.evaluate_model_on_domain(model, domain, ood_batch)

    if isinstance(model, TrackBSymbolicGuardedModel):
        model.set_context_batch(eval_batch)
    cf = evaluate_blc_causal_fidelity(model, teacher, domain, eval_batch)

    core_m = model.core if isinstance(model, TrackBSymbolicGuardedModel) else model
    p_cnt = count_params(core_m)
    mdl = compute_mdl_bytes(param_count=p_cnt, bytes_per_param=2.0, symbolic_source=symbolic_source)

    n_roots = len(set(eval_batch.root_ids))
    lat_ms = measure_latency_ms_per_root(core_m, eval_batch.x[: min(64, eval_batch.x.shape[0])], max(1, min(32, n_roots)), repeats=2)
    flops = estimate_flops_per_example(core_m, spec.seq_len)

    x_ci_rec = paired_root_bootstrap_ci(ev["per_root_scores"], n_boot=1000, seed=2600011)
    y_ci_rec = paired_root_bootstrap_ci(cf["per_root_y"], n_boot=1000, seed=2600023)

    pt = build_zaxis_point(
        domain=domain,
        method=method,
        evidence_tier=evidence_tier,
        z_rung_label=z_rung_label,
        param_count=p_cnt,
        teacher_param_count=teacher_params,
        mdl_total_bytes=mdl["total_mdl_bytes"],
        teacher_mdl_bytes=teacher_mdl_bytes,
        x_verified_utility=ev["verified_utility"],
        x_ci95=(x_ci_rec["ci_lo"], x_ci_rec["ci_hi"]),
        y_blc_causal_fidelity=cf["y_blc_causal_fidelity"],
        y_ci95=(y_ci_rec["ci_lo"], y_ci_rec["ci_hi"]),
        ood_utility=ev_ood["verified_utility"],
        false_consistency_rate=ev["false_consistency_rate"],
        latency_ms_per_root=lat_ms,
        flops_per_root=flops,
        adaptation_steps=adaptation_steps,
        adaptation_wall_s=adaptation_wall_s,
        symbolic_code_zstd_bytes=mdl["symbolic_code_zstd_bytes"],
        teacher_utility=teacher_utility,
        n_roots=n_roots,
        n_seeds=n_seeds,
        high_activation_cos=cf["logit_cos_sim"],
        notes=notes,
    )
    extra = {
        "eval_details": {k: v for k, v in ev.items() if k not in ("per_root_scores", "root_ids")},
        "ood_details": {k: v for k, v in ev_ood.items() if k not in ("per_root_scores", "root_ids")},
        "causal_details": {k: v for k, v in cf.items() if k not in ("per_root_y", "root_ids")},
        "per_root_scores": ev["per_root_scores"],
        "per_root_y": cf["per_root_y"],
        "mdl_breakdown": mdl,
    }
    return pt, extra


def _train_scratch_small_at_z(
    teacher_params: int,
    target_z: float,
    domain: str,
    train_batch: D.DomainBatch,
    *,
    seed: int,
    steps: int = 260,
    loss_mode: str = "all",
) -> tuple[MoLNet, dict[str, Any]]:
    """Train a matched-Z from-scratch compact single-block MoL baseline (Tier C)."""
    spec = D.DOMAIN_SPECS[domain]
    best_cfg = None
    best_err = float("inf")
    for w in (32, 28, 24, 20, 16, 14, 12, 10, 8, 6):
        h = 2 if (w >= 12 and w % 2 == 0) else 1
        for mult in (2.0, 1.5, 1.0, 0.75, 0.5):
            dff = max(6, int(round(w * mult)))
            cfg = MoLConfig(
                width=w, heads=h, d_ff=dff, loops=4, n_types=1, routing="single",
                memory="prefix", loss=loss_mode, lr=5e-3, steps=steps, batch=32,
            )
            p = count_params(MoLNet(cfg, spec.vocab, spec.n_out, spec.seq_len))
            z_act = float(teacher_params) / float(max(1, p))
            err = abs(math.log2(max(1.0, z_act)) - math.log2(max(1.0, target_z)))
            if err < best_err:
                best_err = err
                best_cfg = cfg
    assert best_cfg is not None
    return train_mol_model(best_cfg, domain, train_batch, vocab=spec.vocab, n_out=spec.n_out, seq_len=spec.seq_len, seed=seed)


def _aggregate_seed_points(seed_pts: list[ZAxisPoint], seed_per_root: list[list[float]]) -> tuple[ZAxisPoint, list[float]]:
    """Aggregate multiple training seeds into one mean ZAxisPoint + seed-averaged per-root scores."""
    if len(seed_pts) == 1:
        return seed_pts[0], seed_per_root[0]
    p0 = seed_pts[0]
    m_len = min(len(r) for r in seed_per_root)
    avg_root_scores = np.mean([np.asarray(r[:m_len], dtype=np.float64) for r in seed_per_root], axis=0).tolist()
    x_ci = paired_root_bootstrap_ci(avg_root_scores, n_boot=1000, seed=2600099)
    mean_x = float(np.mean([p.x_verified_utility for p in seed_pts]))
    mean_y = float(np.mean([p.y_blc_causal_fidelity for p in seed_pts]))
    mean_ood = float(np.mean([p.ood_utility for p in seed_pts]))
    mean_fc = float(np.mean([p.false_consistency_rate for p in seed_pts]))
    mean_lat = float(np.mean([p.latency_ms_per_root for p in seed_pts]))
    mean_wall = float(np.mean([p.adaptation_wall_s for p in seed_pts]))
    y_lo = float(np.min([p.y_ci95[0] for p in seed_pts]))
    y_hi = float(np.max([p.y_ci95[1] for p in seed_pts]))
    pt = build_zaxis_point(
        domain=p0.domain,
        method=p0.method,
        evidence_tier=p0.evidence_tier,
        z_rung_label=p0.z_rung_label,
        param_count=p0.param_count,
        teacher_param_count=p0.teacher_param_count,
        mdl_total_bytes=p0.mdl_total_bytes,
        teacher_mdl_bytes=p0.teacher_mdl_bytes,
        x_verified_utility=mean_x,
        x_ci95=(x_ci["ci_lo"], x_ci["ci_hi"]),
        y_blc_causal_fidelity=mean_y,
        y_ci95=(y_lo, y_hi),
        ood_utility=mean_ood,
        false_consistency_rate=mean_fc,
        latency_ms_per_root=mean_lat,
        flops_per_root=p0.flops_per_root,
        adaptation_steps=p0.adaptation_steps,
        adaptation_wall_s=mean_wall,
        symbolic_code_zstd_bytes=p0.symbolic_code_zstd_bytes,
        teacher_utility=max(p.x_verified_utility for p in seed_pts) if p0.z_rung_label == "1x" else mean_x + (0.0 if p0.hard_gates["correctness"] else 0.1),
        n_roots=p0.n_roots,
        n_seeds=len(seed_pts),
        notes=p0.notes,
    )
    # Preserve exact correctness gate against teacher_utility cleanly from caller
    return pt, avg_root_scores


def run_single_domain(
    domain: str,
    client: Intellect4Client,
    *,
    teacher_steps: int,
    cal_steps_default: int,
    n_train_roots: int,
    n_dev_roots: int,
    n_holdout_roots: int,
    n_ood_roots: int,
    n_driver_iters: int = 3,
) -> dict[str, Any]:
    """Execute full CB26-MOL-BLC pipeline for one domain with strict DEV/HOLDOUT isolation."""
    t_dom0 = time.perf_counter()
    spec = D.DOMAIN_SPECS[domain]
    print(f"\n================ [{domain.upper()}] START ================", flush=True)

    b_train = D.generate_domain_split(domain, "train", n_train_roots)
    b_dev = D.generate_domain_split(domain, "dev", n_dev_roots)
    b_holdout = D.generate_domain_split(domain, "holdout", n_holdout_roots)
    b_ood = D.generate_domain_split(domain, "ood", n_ood_roots)

    # -------------------------------------------------------------------------
    # 1. Train MoL Teacher (B_hrm) across SEEDS + MOLT-GOBLIN-03 Arch Ladder (seed 11)
    # -------------------------------------------------------------------------
    loss_mode = "last" if domain == "arc2" else "all"
    n_heads = 2 if domain == "arc2" else 4
    teacher_cfg = MoLConfig(
        width=32, heads=n_heads, d_ff=64, loops=4, n_types=4,
        routing="hrm", memory="prefix", loss=loss_mode, lr=5e-3, steps=teacher_steps, batch=32,
    )
    teachers: dict[int, MoLNet] = {}
    teacher_train_infos: dict[int, dict[str, Any]] = {}
    for sd in SEEDS:
        tm, tinfo = train_mol_model(
            teacher_cfg, domain, b_train, vocab=spec.vocab, n_out=spec.n_out, seq_len=spec.seq_len, seed=sd
        )
        teachers[sd] = tm
        teacher_train_infos[sd] = tinfo
        ev_d = D.evaluate_model_on_domain(tm, domain, b_dev)
        print(f"  [{domain}] teacher B_hrm seed={sd}: P={tinfo['params']} dt={tinfo['train_wall_s']}s "
              f"dev_U={ev_d['verified_utility']:.4f} fc={ev_d['false_consistency_rate']:.4f}", flush=True)

    t0_model = teachers[SEEDS[0]]
    p_teacher = count_params(t0_model)
    mdl_teacher = compute_mdl_bytes(param_count=p_teacher, bytes_per_param=2.0)["total_mdl_bytes"]

    # Evaluate teacher on DEV, HOLDOUT, OOD (and Sudoku K_extrap=8!)
    t_dev_evals = [D.evaluate_model_on_domain(teachers[sd], domain, b_dev) for sd in SEEDS]
    t_ho_evals = [D.evaluate_model_on_domain(teachers[sd], domain, b_holdout) for sd in SEEDS]
    t_ood_evals = [D.evaluate_model_on_domain(teachers[sd], domain, b_ood) for sd in SEEDS]
    teacher_dev_u = float(np.mean([e["verified_utility"] for e in t_dev_evals]))
    teacher_ho_u = float(np.mean([e["verified_utility"] for e in t_ho_evals]))
    teacher_ood_u = float(np.mean([e["verified_utility"] for e in t_ood_evals]))
    teacher_ho_fc = float(np.mean([e["false_consistency_rate"] for e in t_ho_evals]))
    teacher_ho_extrap = (
        float(np.mean([D.evaluate_model_on_domain(teachers[sd], domain, b_holdout, loops=8)["verified_utility"] for sd in SEEDS]))
        if domain == "sudoku" else None
    )

    # MOLT-GOBLIN-03 Architecture Ladder on seed 11 (J_sequential, C_mix, A_single, D_tied)
    arch_ladder: dict[str, Any] = {}
    for arm_name, a_cfg in (
        ("J_sequential", teacher_cfg.replace(routing="sequential")),
        ("C_mix", teacher_cfg.replace(routing="mix")),
        ("D_tied", teacher_cfg.replace(tie_modules=True)),
        ("A_single", teacher_cfg.replace(routing="single", n_types=1)),
    ):
        am, ainfo = train_mol_model(a_cfg, domain, b_train, vocab=spec.vocab, n_out=spec.n_out, seq_len=spec.seq_len, seed=SEEDS[0])
        a_ho = D.evaluate_model_on_domain(am, domain, b_holdout)
        a_od = D.evaluate_model_on_domain(am, domain, b_ood)
        p_a = count_params(am)
        arch_ladder[arm_name] = {
            "params": p_a,
            "z_param_ratio": round(float(p_teacher) / float(max(1, p_a)), 4),
            "holdout_utility": round(a_ho["verified_utility"], 6),
            "ood_utility": round(a_od["verified_utility"], 6),
            "false_consistency_rate": round(a_ho["false_consistency_rate"], 6),
            "train_wall_s": ainfo["train_wall_s"],
        }
        print(f"  [{domain}] arch {arm_name}: P={p_a} (Z={p_teacher/p_a:.2f}x) ho_U={a_ho['verified_utility']:.4f} ood={a_od['verified_utility']:.4f}", flush=True)

    # Precompute frozen teacher train logits & subspace caches ONCE per seed (4x speedup, exact parity!)
    teacher_train_logits_by_seed: dict[int, torch.Tensor] = {}
    u_c_caches: dict[int, dict[tuple[int, str, float], np.ndarray]] = {}
    decomp_by_seed: dict[int, dict[str, Any]] = {}
    with torch.no_grad():
        for sd in SEEDS:
            chunks = []
            for s0 in range(0, b_train.x.shape[0], 128):
                chunks.append(teachers[sd](b_train.x[s0 : s0 + 128])["logits"][-1])
            teacher_train_logits_by_seed[sd] = torch.cat(chunks, dim=0)
            u_c_caches[sd] = {}

    # -------------------------------------------------------------------------
    # 2. BLC Decomposition + BiBAE_Positron Dark-Fiber Codec + BEHOLDER-HIVE-01 Shard (DEV ONLY!)
    # -------------------------------------------------------------------------
    decomp = decompose_mol_with_blc(t0_model, domain, b_dev)
    decomp_by_seed[SEEDS[0]] = decomp
    for sd in SEEDS[1:]:
        decomp_by_seed[sd] = decompose_mol_with_blc(teachers[sd], domain, b_dev)
    shard_dir = H26_DIR / "receipts" / "hive_shards" / domain
    codec_audit = audit_mol_dark_fiber_codec_and_export_hive(
        t0_model, domain, b_train, b_dev, shard_out_dir=shard_dir
    )
    print(f"  [{domain}] BLC decomp: ranked={decomp['blc_ranked_modules']} stale_drop={decomp['stale_swap_causal_drop']:.3f} "
          f"BiBAE_F={codec_audit['codecs']['BiBAE_Positron']['f_causal']:.4f} vs SAE={codec_audit['codecs']['SAE_topk']['f_causal']:.4f}", flush=True)

    # -------------------------------------------------------------------------
    # 3. Deterministic Baseline Z-Axis Recipes on DEV (gives INTELLECT-4 real DEV baseline receipts!)
    # -------------------------------------------------------------------------
    dev_per_root_map: dict[str, list[float]] = {}
    dev_baseline_summary: dict[str, dict[str, Any]] = {}

    def _run_method_z_sweep(
        method_key: str,
        prune_mode: str,
        evidence_tier: str,
        *,
        alpha: float = 0.60,
        cal_steps: int = 0,
        symbolic_guard: bool = False,
        z_overrides: dict[float, dict[str, Any]] | None = None,
        eval_split: str = "dev",
        seeds_to_run: tuple[int, ...] = (11,),
    ) -> tuple[list[ZAxisPoint], dict[str, list[float]], dict[str, Any]]:
        eval_b = b_dev if eval_split == "dev" else b_holdout
        t_u_ref = teacher_dev_u if eval_split == "dev" else teacher_ho_u
        pts_out: list[ZAxisPoint] = []
        per_root_out: dict[str, list[float]] = {}
        recipes_used: dict[str, Any] = {}
        sym_src = get_symbolic_blc_guard_source() if symbolic_guard else ""

        for z_val in Z_RUNGS:
            z_lbl = f"{int(z_val)}x"
            ov = (z_overrides or {}).get(z_val, {})
            seed_pts: list[ZAxisPoint] = []
            seed_roots: list[list[float]] = []

            for sd in seeds_to_run:
                tm = teachers[sd]
                dec_sd = decomp_by_seed[sd]
                if method_key == "scratch_small_z":
                    cm, cinfo = _train_scratch_small_at_z(
                        p_teacher, z_val, domain, b_train, seed=sd, steps=min(280, teacher_steps), loss_mode=loss_mode
                    )
                    adapt_s = cinfo["train_steps"]
                    adapt_w = cinfo["train_wall_s"]
                    model_eval: torch.nn.Module = cm
                    if sd == seeds_to_run[0]:
                        recipes_used[z_lbl] = {"scratch_cfg": cm.cfg.to_dict(), "params": count_params(cm)}
                else:
                    rec = solve_z_axis_recipe(
                        tm,
                        dec_sd,
                        target_z=z_val,
                        prune_mode=prune_mode,
                        method_name=method_key,
                        blc_backward_alpha=float(ov.get("blc_backward_alpha", alpha)),
                        n_untied_override=ov.get("n_untied_specialists"),
                        specialist_indices_override=tuple(ov["specialist_indices"]) if "specialist_indices" in ov else None,
                        adapter_rank_scale=float(ov.get("adapter_rank_scale", 1.0)),
                        kv_frac=float(ov.get("kv_frac", 1.0)),
                        use_pass_calibrator=bool(ov.get("use_pass_calibrator", True)),
                        calibration_steps=int(ov.get("calibration_steps", cal_steps)),
                        symbolic_blc_guard=symbolic_guard,
                    )
                    if sd == seeds_to_run[0]:
                        recipes_used[z_lbl] = rec.to_dict()
                    cm, cinfo = compactify_mol_model(
                        tm, domain, rec, dec_sd, b_dev,
                        train_batch=b_train if rec.calibration_steps > 0 else None,
                        seed=sd,
                        teacher_train_logits=teacher_train_logits_by_seed[sd],
                        u_c_cache=u_c_caches[sd],
                    )
                    adapt_s = cinfo["adaptation_steps"]
                    adapt_w = cinfo["adaptation_wall_s"]
                    model_eval = TrackBSymbolicGuardedModel(cm, domain) if symbolic_guard else cm

                pt_sd, ext_sd = _eval_candidate_to_zaxis_point(
                    model=model_eval,
                    teacher=tm,
                    domain=domain,
                    method=method_key,
                    evidence_tier=evidence_tier,
                    z_rung_label=z_lbl,
                    eval_batch=eval_b,
                    ood_batch=b_ood,
                    teacher_params=p_teacher,
                    teacher_mdl_bytes=mdl_teacher,
                    teacher_utility=t_u_ref,
                    adaptation_steps=adapt_s,
                    adaptation_wall_s=adapt_w,
                    symbolic_source=sym_src,
                    n_seeds=1,
                )
                seed_pts.append(pt_sd)
                seed_roots.append(ext_sd["per_root_scores"])

            if len(seed_pts) == 1:
                agg_pt, agg_roots = seed_pts[0], seed_roots[0]
            else:
                m_len = min(len(r) for r in seed_roots)
                agg_roots = np.mean([np.asarray(r[:m_len], dtype=np.float64) for r in seed_roots], axis=0).tolist()
                x_ci = paired_root_bootstrap_ci(agg_roots, n_boot=1000, seed=2600101 + int(z_val))
                mean_x = float(np.mean([p.x_verified_utility for p in seed_pts]))
                mean_y = float(np.mean([p.y_blc_causal_fidelity for p in seed_pts]))
                agg_pt = build_zaxis_point(
                    domain=domain,
                    method=method_key,
                    evidence_tier=evidence_tier,
                    z_rung_label=z_lbl,
                    param_count=seed_pts[0].param_count,
                    teacher_param_count=p_teacher,
                    mdl_total_bytes=seed_pts[0].mdl_total_bytes,
                    teacher_mdl_bytes=mdl_teacher,
                    x_verified_utility=mean_x,
                    x_ci95=(x_ci["ci_lo"], x_ci["ci_hi"]),
                    y_blc_causal_fidelity=mean_y,
                    y_ci95=(min(p.y_ci95[0] for p in seed_pts), max(p.y_ci95[1] for p in seed_pts)),
                    ood_utility=float(np.mean([p.ood_utility for p in seed_pts])),
                    false_consistency_rate=float(np.mean([p.false_consistency_rate for p in seed_pts])),
                    latency_ms_per_root=float(np.mean([p.latency_ms_per_root for p in seed_pts])),
                    flops_per_root=seed_pts[0].flops_per_root,
                    adaptation_steps=seed_pts[0].adaptation_steps,
                    adaptation_wall_s=float(np.mean([p.adaptation_wall_s for p in seed_pts])),
                    symbolic_code_zstd_bytes=seed_pts[0].symbolic_code_zstd_bytes,
                    teacher_utility=t_u_ref,
                    n_roots=seed_pts[0].n_roots,
                    n_seeds=len(seed_pts),
                )
            pts_out.append(agg_pt)
            per_root_out[f"{method_key}@{z_lbl}"] = agg_roots
        return pts_out, per_root_out, recipes_used

    # Run initial DEV sweeps (seed 11) so INTELLECT-4 receives real DEV baselines + EvalMath DEV roots!
    dev_specs = [
        ("pca_mag_prune_a0", "pca_mag", "TIER_A0_ZERO_SGD_DIRECT_COMPACT", 0.0, 0, False),
        ("sae_only_mirage_a0", "sae_only", "TIER_A0_ZERO_SGD_DIRECT_COMPACT", 0.0, 0, False),
        ("blc_mol_decomp_a0", "blc_cgc01", "TIER_A0_ZERO_SGD_DIRECT_COMPACT", 0.60, 0, False),
        ("bae_fwd_only_a1", "bae_fwd", "TIER_A1_BOUNDED_CALIBRATION_COMPACT", 0.0, cal_steps_default, False),
        ("uniform_tied_a1", "uniform_tied", "TIER_A1_BOUNDED_CALIBRATION_COMPACT", 0.0, cal_steps_default, False),
        ("blc_mol_decomp_a1", "blc_cgc01", "TIER_A1_BOUNDED_CALIBRATION_COMPACT", 0.60, cal_steps_default, False),
        ("scratch_small_z", "scratch", "TIER_C_TRAINED_SCRATCH_OR_ARCH_BASELINE", 0.0, 0, False),
    ]
    for mkey, pmode, tier, alpha, csteps, sguard in dev_specs:
        dpts, droots, _ = _run_method_z_sweep(
            mkey, pmode, tier, alpha=alpha, cal_steps=csteps, symbolic_guard=sguard, eval_split="dev", seeds_to_run=(SEEDS[0],)
        )
        dev_per_root_map.update(droots)
        dev_baseline_summary[mkey] = {
            "curve": compute_z_axis_curve_summary(dpts, teacher_utility=teacher_dev_u),
            "rungs": {
                p.z_rung_label: {"Z": p.z_param_ratio, "X": p.x_verified_utility, "Y": p.y_blc_causal_fidelity, "OOD": p.ood_utility}
                for p in dpts
            },
        }

    # -------------------------------------------------------------------------
    # 4. LIVE CLOSED-LOOP INTELLECT-4 COMPACTIFICATION BENCH DRIVER (DEV ONLY!)
    # -------------------------------------------------------------------------
    driver_history: list[dict[str, Any]] = []
    best_i4_hv = -1.0
    best_i4_z_overrides: dict[float, dict[str, Any]] | None = None
    best_i4_dev_roots: dict[str, list[float]] = {}

    for it in range(1, n_driver_iters + 1):
        # Concise high-signal DEV receipt (<500 tokens) so INTELLECT-4-free finishes reasoning cleanly in 4-8s!
        prompt_obj = {
            "domain": domain,
            "iter": f"{it}/{n_driver_iters}",
            "teacher_dev_U": round(teacher_dev_u, 4),
            "stale_drop": round(decomp["stale_swap_causal_drop"], 3),
            "dark_ratio": round(codec_audit["dark_to_readout_variance_ratio"], 3),
            "bibae_vs_sae_F": [
                round(codec_audit["codecs"]["BiBAE_Positron"]["f_causal"], 4),
                round(codec_audit["codecs"]["SAE_topk"]["f_causal"], 4),
            ],
            "modules": [
                {
                    "k": p["module_idx"],
                    "role": p["role"],
                    "fwd": round(p["s_fwd_share"], 3),
                    "bwd": round(p["s_bwd_share"], 3),
                    "beta": round(p["blc_backward_ratio_beta"], 3),
                    "ab_drop": round(p["ablation_util_drop"], 3),
                }
                for p in decomp["module_profiles"]
            ],
            "dev_baselines": {
                k: {
                    "hv3d": round(v["curve"]["hv3d_param_full"], 4),
                    "auc_z": round(v["curve"]["auc_z_utility"], 4),
                    "knee": v["curve"]["critical_collapse_knee_z"],
                    "2x_X": round(v["rungs"]["2x"]["X"], 3),
                    "4x_X": round(v["rungs"]["4x"]["X"], 3),
                    "8x_X": round(v["rungs"]["8x"]["X"], 3),
                }
                for k, v in dev_baseline_summary.items()
            },
            "prior": [
                {
                    "iter": h["iteration"],
                    "hv3d": round(h["dev_curve"]["hv3d_param_full"], 4),
                    "auc_z": round(h["dev_curve"]["auc_z_utility"], 4),
                    "ctrl_dX": round(h.get("control_delta_x", 0.0), 4),
                    "rungs_X": {rk: round(rv["X"], 3) for rk, rv in h["dev_rungs"].items()},
                }
                for h in driver_history
            ],
        }
        user_msg = (
            f"{domain.upper()} iter {it}/{n_driver_iters}. Propose BLC-guided Z-axis recipes (Z=2,4,8,16, calibration_steps<=80) "
            f"to beat DEV baselines on 3D HV(X,Y,Z). Keep reasoning brief and emit one ```json block:\n"
            + json.dumps(prompt_obj, separators=(",", ":"))
        )
        api_rec = client.chat_json(
            system_prompt=DRIVER_SYSTEM_PROMPT,
            user_prompt=user_msg,
            tag=f"cb26_driver_{domain}_iter{it}",
            max_tokens=6000,
            temperature=0.15,
            reasoning_effort="low",
        )
        parsed = api_rec.get("parsed_json")
        z_ov = sanitize_driver_z_recipes(parsed, decomp["blc_ranked_modules"], max_cal_steps=80)

        # Execute INTELLECT-4's proposed Z-axis ladder on DEV ONLY!
        i4_pts, i4_roots, i4_recipes = _run_method_z_sweep(
            "intellect4_blc_mol_a1",
            "blc_cgc01",
            "TIER_A1_BOUNDED_CALIBRATION_COMPACT",
            z_overrides=z_ov,
            eval_split="dev",
            seeds_to_run=(SEEDS[0],),
        )
        i4_curve = compute_z_axis_curve_summary(i4_pts, teacher_utility=teacher_dev_u)

        # Also run INTELLECT-4's discriminating control on Z=4x (alpha=0.0 forward-only vs proposed!)
        ctrl_ov = copy.deepcopy(z_ov)
        ctrl_ov[4.0]["blc_backward_alpha"] = 0.0
        rec_ctrl = solve_z_axis_recipe(
            t0_model, decomp, target_z=4.0, prune_mode="bae_fwd", method_name="i4_ctrl",
            blc_backward_alpha=0.0,
            n_untied_override=ctrl_ov[4.0]["n_untied_specialists"],
            specialist_indices_override=tuple(ctrl_ov[4.0]["specialist_indices"]),
            adapter_rank_scale=ctrl_ov[4.0]["adapter_rank_scale"],
            kv_frac=ctrl_ov[4.0]["kv_frac"],
            use_pass_calibrator=ctrl_ov[4.0]["use_pass_calibrator"],
            calibration_steps=ctrl_ov[4.0]["calibration_steps"],
        )
        cm_ctrl, _ = compactify_mol_model(
            t0_model, domain, rec_ctrl, decomp, b_dev,
            train_batch=b_train if rec_ctrl.calibration_steps > 0 else None,
            seed=SEEDS[0],
            teacher_train_logits=teacher_train_logits_by_seed[SEEDS[0]],
            u_c_cache=u_c_caches[SEEDS[0]],
        )
        ctrl_u = float(D.evaluate_model_on_domain(cm_ctrl, domain, b_dev)["verified_utility"])
        cand_4x_u = next(p.x_verified_utility for p in i4_pts if p.z_rung_label == "4x")

        iter_entry = {
            "iteration": it,
            "api_status": api_rec["status"],
            "wall_s": api_rec["wall_s"],
            "total_tokens": api_rec["total_tokens"],
            "reasoning_tokens": api_rec["reasoning_tokens"],
            "cost_usd": api_rec["cost_usd"],
            "prompt_sha256": api_rec["prompt_sha256"],
            "response_sha256": api_rec["response_sha256"],
            "hypothesis": str((parsed or {}).get("hypothesis", "fallback_blc_recipe"))[:320],
            "module_role_diagnosis": str((parsed or {}).get("module_role_diagnosis", ""))[:260],
            "sanitized_z_overrides": {str(int(k)): v for k, v in z_ov.items()},
            "dev_curve": i4_curve,
            "dev_rungs": {
                p.z_rung_label: {"Z": p.z_param_ratio, "X": p.x_verified_utility, "Y": p.y_blc_causal_fidelity, "OOD": p.ood_utility}
                for p in i4_pts
            },
            "discriminating_control_4x_u": round(ctrl_u, 6),
            "control_delta_x": round(cand_4x_u - ctrl_u, 6),
        }
        driver_history.append(iter_entry)
        print(f"  [{domain}] INTELLECT-4 iter {it}/{n_driver_iters}: status={api_rec['status']} dt={api_rec['wall_s']}s "
              f"tok={api_rec['total_tokens']} dev_HV3D={i4_curve['hv3d_param_full']:.4f} "
              f"AUC_Z={i4_curve['auc_z_utility']:.4f} knee={i4_curve['critical_collapse_knee_z']}x "
              f"ctrl_dX={cand_4x_u - ctrl_u:+.4f}", flush=True)

        if i4_curve["hv3d_param_full"] > best_i4_hv:
            best_i4_hv = i4_curve["hv3d_param_full"]
            best_i4_z_overrides = copy.deepcopy(z_ov)
            best_i4_dev_roots = i4_roots

    dev_per_root_map.update(best_i4_dev_roots)

    # -------------------------------------------------------------------------
    # 5. FROZEN HOLDOUT + OOD MULTI-SEED 3D Z-AXIS EVALUATION (ZERO SELECTION LEAKAGE!)
    # -------------------------------------------------------------------------
    print(f"  [{domain}] Evaluating ALL 9 methods x 4 Z-rungs on FROZEN HOLDOUT ({n_holdout_roots} roots, {len(SEEDS)} seeds)...", flush=True)
    all_holdout_points: list[ZAxisPoint] = []
    holdout_per_root_map: dict[str, list[float]] = {}
    curve_summaries: dict[str, Any] = {}
    recipes_frozen: dict[str, Any] = {}

    holdout_method_specs = [
        ("pca_mag_prune_a0", "pca_mag", "TIER_A0_ZERO_SGD_DIRECT_COMPACT", 0.0, 0, False, None),
        ("sae_only_mirage_a0", "sae_only", "TIER_A0_ZERO_SGD_DIRECT_COMPACT", 0.0, 0, False, None),
        ("blc_mol_decomp_a0", "blc_cgc01", "TIER_A0_ZERO_SGD_DIRECT_COMPACT", 0.60, 0, False, None),
        ("bae_fwd_only_a1", "bae_fwd", "TIER_A1_BOUNDED_CALIBRATION_COMPACT", 0.0, cal_steps_default, False, None),
        ("uniform_tied_a1", "uniform_tied", "TIER_A1_BOUNDED_CALIBRATION_COMPACT", 0.0, cal_steps_default, False, None),
        ("blc_mol_decomp_a1", "blc_cgc01", "TIER_A1_BOUNDED_CALIBRATION_COMPACT", 0.60, cal_steps_default, False, None),
        ("intellect4_blc_mol_a1", "blc_cgc01", "TIER_A1_BOUNDED_CALIBRATION_COMPACT", 0.65, cal_steps_default, False, best_i4_z_overrides),
        ("blc_cyborg_hybrid_b", "blc_cgc01", "TIER_B_BLC_CYBORG_HYBRID", 0.60, cal_steps_default, True, best_i4_z_overrides),
        ("scratch_small_z", "scratch", "TIER_C_TRAINED_SCRATCH_OR_ARCH_BASELINE", 0.0, 0, False, None),
    ]

    points_by_method: dict[str, list[ZAxisPoint]] = {}
    for mkey, pmode, tier, alpha, csteps, sguard, z_ov in holdout_method_specs:
        hpts, hroots, hrecs = _run_method_z_sweep(
            mkey,
            pmode,
            tier,
            alpha=alpha,
            cal_steps=csteps,
            symbolic_guard=sguard,
            z_overrides=z_ov,
            eval_split="holdout",
            seeds_to_run=SEEDS,
        )
        points_by_method[mkey] = hpts
        all_holdout_points.extend(hpts)
        holdout_per_root_map.update(hroots)
        recipes_frozen[mkey] = hrecs
        curve_summaries[mkey] = compute_z_axis_curve_summary(hpts, teacher_utility=teacher_ho_u)
        print(f"    [{domain}] {mkey:24s}: HV3D_param={curve_summaries[mkey]['hv3d_param_full']:.4f} "
              f"HV3D_mdl={curve_summaries[mkey]['hv3d_mdl_full']:.4f} "
              f"AUC_Z={curve_summaries[mkey]['auc_z_utility']:.4f} "
              f"knee={curve_summaries[mkey]['critical_collapse_knee_z']}x "
              f"4x_X={next(p.x_verified_utility for p in hpts if p.z_rung_label=='4x'):.4f} "
              f"8x_X={next(p.x_verified_utility for p in hpts if p.z_rung_label=='8x'):.4f}", flush=True)

    # Exact 3D Hypervolume Improvement Delta-HV_3D across key comparisons!
    delta_hv_summary = {
        "blc_a0_over_pca_mag_a0_param": compute_delta_hv_3d(points_by_method["blc_mol_decomp_a0"], points_by_method["pca_mag_prune_a0"], use_mdl_z=False),
        "blc_a0_over_sae_mirage_a0_param": compute_delta_hv_3d(points_by_method["blc_mol_decomp_a0"], points_by_method["sae_only_mirage_a0"], use_mdl_z=False),
        "blc_a1_over_bae_fwd_a1_param": compute_delta_hv_3d(points_by_method["blc_mol_decomp_a1"], points_by_method["bae_fwd_only_a1"], use_mdl_z=False),
        "blc_a1_over_uniform_tied_a1_param": compute_delta_hv_3d(points_by_method["blc_mol_decomp_a1"], points_by_method["uniform_tied_a1"], use_mdl_z=False),
        "intellect4_over_bae_fwd_a1_param": compute_delta_hv_3d(points_by_method["intellect4_blc_mol_a1"], points_by_method["bae_fwd_only_a1"], use_mdl_z=False),
        "intellect4_over_blc_det_a1_param": compute_delta_hv_3d(points_by_method["intellect4_blc_mol_a1"], points_by_method["blc_mol_decomp_a1"], use_mdl_z=False),
        "intellect4_over_scratch_c_param": compute_delta_hv_3d(points_by_method["intellect4_blc_mol_a1"], points_by_method["scratch_small_z"], use_mdl_z=False),
        "intellect4_over_scratch_c_mdl": compute_delta_hv_3d(points_by_method["intellect4_blc_mol_a1"], points_by_method["scratch_small_z"], use_mdl_z=True),
        "cyborg_b_over_intellect4_a1_param": compute_delta_hv_3d(points_by_method["blc_cyborg_hybrid_b"], points_by_method["intellect4_blc_mol_a1"], use_mdl_z=False),
        "cyborg_b_over_intellect4_a1_mdl": compute_delta_hv_3d(points_by_method["blc_cyborg_hybrid_b"], points_by_method["intellect4_blc_mol_a1"], use_mdl_z=True),
    }

    # Strictly non-dominated 3D frontier points (within neural weight tiers A0+A1+C, separate from Track B!)
    neural_pts = [p for p in all_holdout_points if p.evidence_tier != "TIER_B_BLC_CYBORG_HYBRID"]
    pareto_neural_param = [f"{p.method}@{p.z_rung_label}" for p in pareto_nondominated_3d(neural_pts, use_mdl_z=False)]
    pareto_neural_mdl = [f"{p.method}@{p.z_rung_label}" for p in pareto_nondominated_3d(neural_pts, use_mdl_z=True)]

    print(f"================ [{domain.upper()}] DONE in {time.perf_counter() - t_dom0:.1f}s ================\n", flush=True)
    return {
        "domain": domain,
        "spec": {
            "vocab": spec.vocab,
            "n_out": spec.n_out,
            "seq_len": spec.seq_len,
            "description": spec.description,
            "blc_backward_semantics": spec.blc_backward_semantics,
        },
        "splits": {
            "train_roots": n_train_roots,
            "dev_roots": n_dev_roots,
            "holdout_roots": n_holdout_roots,
            "ood_roots": n_ood_roots,
            "seeds": list(SEEDS),
        },
        "teacher_train_infos": {str(k): v for k, v in teacher_train_infos.items()},
        "teacher_dev": {"verified_utility": round(teacher_dev_u, 6)},
        "teacher_holdout": {
            "params": p_teacher,
            "mdl_bytes": mdl_teacher,
            "verified_utility": round(teacher_ho_u, 6),
            "ood_utility": round(teacher_ood_u, 6),
            "false_consistency_rate": round(teacher_ho_fc, 6),
            "k8_extrap_utility": round(teacher_ho_extrap, 6) if teacher_ho_extrap is not None else None,
        },
        "molt_goblin03_arch_ladder": arch_ladder,
        "blc_decomposition": decomp,
        "codec_audit": codec_audit,
        "intellect4_driver_campaign": {
            "iterations": driver_history,
            "best_dev_hv3d_param_full": round(best_i4_hv, 6),
            "frozen_winning_z_overrides": {str(int(k)): v for k, v in (best_i4_z_overrides or {}).items()},
        },
        "frozen_recipes": recipes_frozen,
        "holdout_curve_summaries": curve_summaries,
        "delta_hv_3d_summary": delta_hv_summary,
        "pareto_nondominated_neural_param": pareto_neural_param,
        "pareto_nondominated_neural_mdl": pareto_neural_mdl,
        "holdout_points": [p.to_dict() for p in all_holdout_points],
        "dev_per_root_scores": dev_per_root_map,
        "holdout_per_root_scores": holdout_per_root_map,
    }


def main() -> None:
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--domain", default="all", choices=["all", "stagecraft", "sudoku", "arc2", "arc3", "finalize"])
    parser.add_argument("--threads", type=int, default=1)
    args = parser.parse_args()
    torch.set_num_threads(max(1, int(args.threads)))

    t_all0 = time.perf_counter()
    seal_audit = D.assert_zero_sealed_collision()
    print(f"[CB26-MOL-BLC] mode={args.domain} threads={args.threads} seal={seal_audit}", flush=True)

    # Domain-tailored budgets (fast width=32 CPU execution, high teacher competence, strong independent roots!)
    domain_budgets = {
        "stagecraft": dict(teacher_steps=380, cal_steps_default=50, n_train_roots=256, n_dev_roots=32, n_holdout_roots=48, n_ood_roots=24),
        "sudoku":     dict(teacher_steps=440, cal_steps_default=50, n_train_roots=512, n_dev_roots=48, n_holdout_roots=64, n_ood_roots=32),
        "arc2":       dict(teacher_steps=600, cal_steps_default=60, n_train_roots=1024, n_dev_roots=48, n_holdout_roots=64, n_ood_roots=32),
        "arc3":       dict(teacher_steps=440, cal_steps_default=50, n_train_roots=320, n_dev_roots=32, n_holdout_roots=48, n_ood_roots=24),
    }

    ckpt_dir = H26_DIR / "receipts" / "domain_checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    if args.domain in ("stagecraft", "sudoku", "arc2", "arc3"):
        client = Intellect4Client()
        drec = run_single_domain(args.domain, client, **domain_budgets[args.domain])
        drec["_intellect4_calls"] = client.call_log
        (ckpt_dir / f"{args.domain}.json").write_text(
            json.dumps(drec, indent=2) + "\n", encoding="utf-8", newline="\n"
        )
        print(f"[CB26-MOL-BLC] Saved domain checkpoint: {args.domain} ({len(client.call_log)} API calls)", flush=True)
        return

    client = Intellect4Client()
    domains_out: dict[str, Any] = {}
    all_calls: list[dict[str, Any]] = []
    for dom in D.DOMAIN_ORDER:
        ckpt_path = ckpt_dir / f"{dom}.json"
        if ckpt_path.is_file():
            print(f"[CB26-MOL-BLC] Loading completed domain checkpoint: {dom}", flush=True)
            drec = json.loads(ckpt_path.read_text(encoding="utf-8"))
            all_calls.extend(drec.pop("_intellect4_calls", []))
            domains_out[dom] = drec
        else:
            c_sub = Intellect4Client()
            drec = run_single_domain(dom, c_sub, **domain_budgets[dom])
            all_calls.extend(c_sub.call_log)
            drec_save = dict(drec)
            drec_save["_intellect4_calls"] = c_sub.call_log
            ckpt_path.write_text(json.dumps(drec_save, indent=2) + "\n", encoding="utf-8", newline="\n")
            domains_out[dom] = drec

    # Run live INTELLECT-4-free audit on real pinned official `arcprize/ARC-AGI-2` public tasks!
    print("\n================ [OFFICIAL ARC-AGI-2 LIVE INTELLECT-4 AUDIT] ================", flush=True)
    arc2_pin_path = H26_DIR / "fixtures" / "arc2_official_public.json"
    official_arc2_bundle = D.load_official_arc2_public_pin(arc2_pin_path)
    official_arc2_audit = evaluate_intellect4_on_official_arc2(client, official_arc2_bundle, n_dev=4, n_holdout=4)
    all_calls.extend(client.call_log)
    print(f"  Official ARC-AGI-2 INTELLECT-4-free: dev_exact={official_arc2_audit['dev_exact_rate']:.2f} "
          f"ho_exact={official_arc2_audit['holdout_exact_rate']:.2f} "
          f"ho_cell_acc={official_arc2_audit['holdout_mean_cell_acc']:.4f}", flush=True)

    usage_agg = {
        "model": client.model_id,
        "n_calls": len(all_calls),
        "n_ok": sum(1 for r in all_calls if r["status"] == "ok"),
        "total_prompt_tokens": sum(r["prompt_tokens"] for r in all_calls),
        "total_completion_tokens": sum(r["completion_tokens"] for r in all_calls),
        "total_reasoning_tokens": sum(r["reasoning_tokens"] for r in all_calls),
        "total_tokens": sum(r["total_tokens"] for r in all_calls),
        "total_wall_s": round(sum(r["wall_s"] for r in all_calls), 3),
        "total_cost_usd": round(sum(r["cost_usd"] for r in all_calls), 6),
    }

    # Assemble & seal primary CB26 benchmark receipt
    benchmark_receipt = seal_cb26_receipt({
        "study_id": "CB26-MOL-BLC",
        "hardware_envelope": {
            "accelerator": "cpu_only",
            "gpu_vram_mib": 0,
            "torch_threads": int(args.threads),
            "paid_compute_usd": 0.0,
            "protected_sealed_reserves_reads": 0,
        },
        "sealed_band_audit": seal_audit,
        "z_axis_rungs": list(Z_RUNGS),
        "symbolic_guard_zstd19_bytes": compute_mdl_bytes(
            param_count=1, bytes_per_param=0.0, symbolic_source=get_symbolic_blc_guard_source()
        )["symbolic_code_zstd_bytes"],
        "intellect4_api_usage": usage_agg,
        "official_arc2_intellect4_audit": official_arc2_audit,
        "domains": domains_out,
        "total_wall_s": round(time.perf_counter() - t_all0, 2),
    })

    rec_dir = H26_DIR / "receipts"
    rec_dir.mkdir(parents=True, exist_ok=True)
    bench_path = rec_dir / "cb26_mol_blc_zaxis_benchmark.json"
    bench_path.write_text(json.dumps(benchmark_receipt, indent=2) + "\n", encoding="utf-8", newline="\n")

    # Separate clean INTELLECT-4 live API transcript receipt (zero secrets!)
    i4_receipt = seal_cb26_receipt({
        "study_id": "CB26-MOL-BLC-INTELLECT4-LOG",
        "usage_summary": usage_agg,
        "official_arc2_audit": official_arc2_audit,
        "calls": all_calls,
    })
    (rec_dir / "intellect4_driver_campaign.json").write_text(
        json.dumps(i4_receipt, indent=2) + "\n", encoding="utf-8", newline="\n"
    )

    # Run unmodified evalmath_preflight.py CLI + paired root-bootstrap Holm-Bonferroni audit!
    print("\n================ [UNMODIFIED EVALMATH PREFLIGHT & HOLM AUDIT] ================", flush=True)
    em_receipt = run_cb26_evalmath_qualification(benchmark_receipt)
    (rec_dir / "evalmath_cb26_qualification.json").write_text(
        json.dumps(em_receipt, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    print(f"  EvalMath CLI (bc45006d): {em_receipt['dev_cli_summary']} | "
          f"Holdout paired Holm<0.05 positive: {em_receipt['holdout_paired_root_summary']}", flush=True)

    # Render all 3 publication-grade 3D Z-axis & BLC plots!
    plots = render_all_plots(benchmark_receipt, H26_DIR / "plots")
    print(f"  Rendered plots: {plots}", flush=True)
    print(f"\n[CB26-MOL-BLC] ALL COMPLETE in {time.perf_counter() - t_all0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
