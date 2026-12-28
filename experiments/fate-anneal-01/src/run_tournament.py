#!/usr/bin/env python3
"""End-to-end FATE-ANNEAL-01 Tournament Orchestrator & Analyzer.

Each GPU stage runs in a fresh OS subprocess so CUDA memory is cleanly freed between arms.
Respects VRAMorama/exclusive GPU admission (never displaces existing jobs!) and soft/hard
stop deadlines (07:05 / 07:40 Manila, ending well before 08:00 Manila).

When called with `--analyze-only`, aggregates all completed evaluation JSONLs,
produces paired root-level bootstrap CIs, McNemar rewrite invariance stats, 2x3
recurrence-vs-selection decomposition, MAM-02 frontier report, degradation curves
& SVG plots, and `REPORT.md`.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.model_loader import HARD_STOP_ISO, LOCAL_TZ, SOFT_STOP_ISO, check_gpu_admission
from src.stats_and_frontier import (
    aggregate_root_scores,
    decompose_recurrence_vs_selection,
    mam02_frontier_check,
    mcnemar_exact,
    paired_root_bootstrap,
    render_degradation_svg,
)


ARMS_ORDER = ("30m_q1_ord", "30m_q2_ord", "stock_qwen08b")
SELECTORS_ORDER = ("A_uniform", "B_greedy", "C_qubo_sa", "R_rco")


def _past_soft_stop() -> bool:
    return bool(SOFT_STOP_ISO) and datetime.now(LOCAL_TZ) >= datetime.fromisoformat(SOFT_STOP_ISO)


def _run_py(cmd: list[str], log_path: Path) -> int:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("w", encoding="utf-8", newline="\n") as lf:
        proc = subprocess.run([sys.executable] + cmd, stdout=lf, stderr=subprocess.STDOUT, text=True)
    return proc.returncode


def _load_preds(path: Path) -> list[dict[str, Any]]:
    return [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


def _summarize_records(records: list[dict[str, Any]]) -> dict[str, Any]:
    by_split: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_task_band: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_depth_bin: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_root_pair: dict[str, dict[str, int]] = defaultdict(dict)
    for r in records:
        by_split[r["split_file"]].append(r)
        by_task_band[f"{r['task']}:{r['band']}"].append(r)
        d = int(r["depth"])
        db = f"d{d:02d}"
        by_depth_bin[db].append(r)
        slot = "rw" if r["is_rewrite"] else "orig"
        by_root_pair[r["root_id"]][slot] = int(r["final_correct"])

    def _agg(rows: list[dict[str, Any]]) -> dict[str, Any]:
        if not rows:
            return {"n": 0}
        return {
            "n": len(rows),
            "final_acc": round(float(np.mean([r["final_correct"] for r in rows])), 4),
            "node_acc": round(float(np.mean([r["node_accuracy"] for r in rows])), 4),
            "transition_acc": round(float(np.mean([r["verified_transition_accuracy"] for r in rows])), 4),
            "parse_ok_rate": round(float(np.mean([1.0 if r["parse_ok"] else 0.0 for r in rows])), 4),
            "type1_rate": round(float(np.mean([r["type1_rate"] for r in rows])), 4),
            "type2_rate": round(float(np.mean([r["type2_rate"] for r in rows])), 4),
            "type3_rate": round(float(np.mean([r["type3_rate"] for r in rows])), 4),
            "prop_share": round(float(np.mean([r["error_propagation_share"] for r in rows])), 4),
            "recovery_rate": round(float(np.mean([r["error_recovery_rate"] for r in rows])), 4),
            "mean_gen_tok": round(float(np.mean([r["gen_tokens"] for r in rows])), 2),
            "mean_visits_exec": round(float(np.mean([r["executed_block_visits"] for r in rows])), 1),
            "mean_wall_s": round(float(np.mean([r["wall_s"] for r in rows])), 3),
        }

    pairs = [(v["orig"], v["rw"]) for v in by_root_pair.values() if "orig" in v and "rw" in v]
    rw_stats = mcnemar_exact(pairs) if pairs else {"n_pairs": 0}
    return {
        "overall": _agg(records),
        "by_split": {k: _agg(v) for k, v in sorted(by_split.items())},
        "by_task_band": {k: _agg(v) for k, v in sorted(by_task_band.items())},
        "by_depth": {k: _agg(v) for k, v in sorted(by_depth_bin.items())},
        "rewrite_invariance": rw_stats,
    }


def analyze_all(artifacts_dir: Path, data_dir: Path) -> dict[str, Any]:
    evals_dir = artifacts_dir / "evals"
    adapters_dir = artifacts_dir / "adapters"
    sel_merged = artifacts_dir / "selector" / "selector_receipt_merged.json"
    sel_path = sel_merged if sel_merged.is_file() else (artifacts_dir / "selector" / "selector_receipt.json")
    sel_receipt = json.loads(sel_path.read_text(encoding="utf-8"))
    analysis_dir = artifacts_dir / "analysis"
    analysis_dir.mkdir(parents=True, exist_ok=True)

    models_preds: dict[str, list[dict[str, Any]]] = {}
    summaries: dict[str, Any] = {}
    eval_receipts: dict[str, Any] = {}
    for p in sorted(evals_dir.glob("preds_*.jsonl")):
        lbl = p.stem[len("preds_"):]
        rows = _load_preds(p)
        if not rows:
            continue
        models_preds[lbl] = rows
        summaries[lbl] = _summarize_records(rows)
        rp = evals_dir / f"receipt_{lbl}.json"
        if rp.is_file():
            eval_receipts[lbl] = json.loads(rp.read_text(encoding="utf-8"))

    # Pairwise baseline contrasts
    baseline_contrasts: dict[str, Any] = {}
    for sa, sb in (("30m_q1_ord__base", "30m_q2_ord__base"), ("stock_qwen08b__base", "30m_q1_ord__base"), ("stock_qwen08b__base", "30m_q2_ord__base")):
        if sa in models_preds and sb in models_preds:
            for sp_name, sf in (("all_eval", {"test_id", "test_ood_motif", "test_ood_band"}), ("ood_combined", {"test_ood_motif", "test_ood_band"}), ("test_id", {"test_id"}), ("eval_replay", {"eval_replay"})):
                a = aggregate_root_scores(models_preds[sa], "final_correct", split_filter=sf)
                b = aggregate_root_scores(models_preds[sb], "final_correct", split_filter=sf)
                baseline_contrasts[f"{sb}_minus_{sa}__{sp_name}__final"] = paired_root_bootstrap(a, b)
                at = aggregate_root_scores(models_preds[sa], "verified_transition_accuracy", split_filter=sf)
                bt = aggregate_root_scores(models_preds[sb], "verified_transition_accuracy", split_filter=sf)
                baseline_contrasts[f"{sb}_minus_{sa}__{sp_name}__trans"] = paired_root_bootstrap(at, bt)

    # 2x3 Tournament factorial decomposition (adapter labels: `{arm}__{sel}`)
    eval_by_arm_sel: dict[tuple[str, str], list[dict[str, Any]]] = {}
    train_receipts: dict[str, Any] = {}
    for arm in ARMS_ORDER:
        for sel in SELECTORS_ORDER:
            lbl = f"{arm}__{sel}"
            if lbl in models_preds:
                eval_by_arm_sel[(arm, sel)] = models_preds[lbl]
            trp = adapters_dir / lbl / "train_receipt.json"
            if trp.is_file():
                train_receipts[lbl] = json.loads(trp.read_text(encoding="utf-8"))

    # Also compute exact paired root-level contrasts between EVERY trained adapter on same arm (incl. R_rco!)
    adapter_contrasts: dict[str, Any] = {}
    adapter_p_final: dict[str, float] = {}
    adapter_p_trans: dict[str, float] = {}
    for arm in ARMS_ORDER:
        avail_sels = [s for s in ("A_uniform", "B_greedy", "C_qubo_sa", "R_rco") if f"{arm}__{s}" in models_preds]
        for i in range(len(avail_sels)):
            for j in range(i + 1, len(avail_sels)):
                sa, sb = avail_sels[i], avail_sels[j]
                la, lb = f"{arm}__{sa}", f"{arm}__{sb}"
                for sp_name, sf_set in (("ood_combined", {"test_ood_motif", "test_ood_band"}), ("test_id", {"test_id"}), ("eval_replay", {"eval_replay"}), ("all_eval", {"test_id", "test_ood_motif", "test_ood_band"})):
                    af = aggregate_root_scores(models_preds[la], "final_correct", split_filter=sf_set)
                    bf = aggregate_root_scores(models_preds[lb], "final_correct", split_filter=sf_set)
                    at = aggregate_root_scores(models_preds[la], "verified_transition_accuracy", split_filter=sf_set)
                    bt = aggregate_root_scores(models_preds[lb], "verified_transition_accuracy", split_filter=sf_set)
                    kf = f"{sb}_minus_{sa}__{arm}__{sp_name}__final"
                    kt = f"{sb}_minus_{sa}__{arm}__{sp_name}__trans"
                    adapter_contrasts[kf] = paired_root_bootstrap(af, bf)
                    adapter_contrasts[kt] = paired_root_bootstrap(at, bt)
                    if sp_name == "ood_combined":
                        adapter_p_final[kf] = adapter_contrasts[kf]["p_signflip"]
                        adapter_p_trans[kt] = adapter_contrasts[kt]["p_signflip"]
    from src.stats_and_frontier import holm_bonferroni
    adapter_holm_ood = {
        "final": holm_bonferroni(adapter_p_final) if adapter_p_final else {},
        "trans": holm_bonferroni(adapter_p_trans) if adapter_p_trans else {},
    }

    fac_ood_final = decompose_recurrence_vs_selection(eval_by_arm_sel, "final_correct", {"test_ood_motif", "test_ood_band"})
    fac_ood_trans = decompose_recurrence_vs_selection(eval_by_arm_sel, "verified_transition_accuracy", {"test_ood_motif", "test_ood_band"})

    # Improvement per charged machine-hour & MAM-02 Frontier
    mam_cands: list[dict[str, Any]] = []
    gain_per_hr: dict[str, Any] = {}
    for lbl, summ in summaries.items():
        if "__base" in lbl or lbl.endswith("loop44"):
            continue
        arm = lbl.split("__")[0]
        base_lbl = f"{arm}__base"
        tr = train_receipts.get(lbl)
        if not tr or base_lbl not in summaries:
            continue
        base_ood = summaries[base_lbl]["by_split"].get("test_ood_band", {}).get("final_acc", 0.0)
        base_motif = summaries[base_lbl]["by_split"].get("test_ood_motif", {}).get("final_acc", 0.0)
        cur_ood = summ["by_split"].get("test_ood_band", {}).get("final_acc", 0.0)
        cur_motif = summ["by_split"].get("test_ood_motif", {}).get("final_acc", 0.0)
        cur_ood_comb = 0.5 * (cur_ood + cur_motif)
        base_ood_comb = 0.5 * (base_ood + base_motif)
        cur_rep = summ["by_split"].get("eval_replay", {}).get("final_acc", 0.0)
        base_rep = summaries[base_lbl]["by_split"].get("eval_replay", {}).get("final_acc", 0.0)
        cur_trans = summ["by_split"].get("test_ood_band", {}).get("transition_acc", 0.0)
        charged_hr = max(1e-6, float(tr["total_charged_s_incl_selector"]) / 3600.0)
        gain = cur_ood_comb - base_ood_comb
        gain_per_hr[lbl] = {
            "delta_ood_comb": round(gain, 5),
            "delta_retention": round(cur_rep - base_rep, 5),
            "charged_machine_hours": round(charged_hr, 5),
            "gain_per_machine_hour": round(gain / charged_hr, 4),
            "selector_s": tr["selector_runtime_s"],
            "train_s": tr["train_wall_s"],
            "rejected_unverified": tr["selector_rejected_unverified"],
            "rejected_unselected": tr["selector_rejected_unselected"],
        }
        mam_cands.append({
            "name": lbl,
            "utility": round(cur_ood_comb, 5),
            "cost": round(charged_hr, 5),
            "hard_feasible": bool(tr["base_weights_unchanged"]),
            "robustness": {
                "retention": round(cur_rep, 5),
                "rewrite_agreement": round(float(summ["rewrite_invariance"].get("agreement_rate", 0.0)), 5),
                "ood_transition_acc": round(cur_trans, 5),
            },
        })

    mam02 = mam02_frontier_check(
        mam_cands,
        floors={"retention": 0.40, "rewrite_agreement": 0.50},
    ) if mam_cands else {"status": "NO_TRAINED_ADAPTERS_YET"}

    # Render SVG degradation curves
    for metric, fname, title in (
        ("final_acc", "degradation_depth_final_acc.svg", "FATE-ANNEAL-01: Final Accuracy vs Graph Depth"),
        ("transition_acc", "degradation_depth_transition_acc.svg", "FATE-ANNEAL-01: Verified Transition Acc vs Depth"),
        ("node_acc", "degradation_depth_node_acc.svg", "FATE-ANNEAL-01: Node Accuracy vs Graph Depth"),
    ):
        ser: dict[str, list[tuple[str, float]]] = {}
        for lbl, summ in sorted(summaries.items()):
            pts = [(dk, dv[metric]) for dk, dv in sorted(summ["by_depth"].items()) if dv.get("n", 0) > 0]
            if pts:
                ser[lbl] = pts
        if ser:
            render_degradation_svg(ser, title, metric, analysis_dir / fname)

    out = {
        "schema": "FATE-ANNEAL-01/analysis_summary/v1",
        "generated_local": datetime.now(LOCAL_TZ).isoformat(),
        "models_evaluated": sorted(models_preds.keys()),
        "summaries": summaries,
        "eval_receipts": eval_receipts,
        "baseline_contrasts": baseline_contrasts,
        "adapter_pairwise_contrasts": adapter_contrasts,
        "adapter_holm_ood": adapter_holm_ood,
        "factorial_ood_final": fac_ood_final,
        "factorial_ood_transition": fac_ood_trans,
        "improvement_per_charged_machine_hour": gain_per_hr,
        "mam02_frontier": mam02,
        "selector_summary": {
            k: {
                "runtime_s": v["selector_runtime_s"],
                "raw_feas": v["raw_feasibility"]["feasible"],
                "final_feas": v["final_feasibility"]["feasible"],
                "n_selected": v["final_feasibility"]["n_selected"],
                "comp_tokens": v["final_feasibility"]["total_completion_tokens"],
                "replay_tokens": v["final_feasibility"]["replay_completion_tokens"],
                "repair_edits": v["repair_edits"],
            }
            for k, v in sel_receipt["selectors"].items()
        },
    }
    (analysis_dir / "analysis_summary.json").write_text(json.dumps(out, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    return out


def run_queue(args: argparse.Namespace) -> int:
    adm = check_gpu_admission()
    queue_state_path = args.artifacts_dir / "gpu_queue_state.json"
    if not adm["admitted"]:
        queue = {
            "schema": "FATE-ANNEAL-01/gpu_queue/v1",
            "status": "QUEUED_GPU_ADMISSION_FAILED",
            "admission_check": adm,
            "commands_queued": [
                "python src/run_tournament.py --run-gpu",
            ],
            "note": "CPU generators, root-disjoint splits, and QUBO selector qualification are COMPLETE. Re-run once GPU is idle.",
        }
        queue_state_path.write_text(json.dumps(queue, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
        print(json.dumps(queue, indent=2))
        return 2

    log_dir = args.artifacts_dir / "logs"
    stages: list[dict[str, Any]] = []

    def _exec(name: str, cmd: list[str]) -> bool:
        if _past_soft_stop():
            stages.append({"name": name, "status": "SKIPPED_SOFT_STOP"})
            return False
        t0 = time.perf_counter()
        print(f"[STAGE START] {name} @ {datetime.now(LOCAL_TZ).isoformat()}", flush=True)
        rc = _run_py(cmd, log_dir / f"{name}.log")
        dt = round(time.perf_counter() - t0, 2)
        stages.append({"name": name, "rc": rc, "elapsed_s": dt})
        print(f"[STAGE END] {name}: rc={rc} elapsed={dt}s", flush=True)
        return rc == 0

    evals_dir = args.artifacts_dir / "evals"
    adapters_dir = args.artifacts_dir / "adapters"
    sel_rec = args.artifacts_dir / "selector" / "selector_receipt.json"

    # 1. Frozen baseline evals (Q1 & Q2 first because unconfounded!, then Stock + optional matched-44v Stock ablation)
    eval_splits = ["test_id", "test_ood_motif", "test_ood_band", "eval_replay"]
    for arm in ARMS_ORDER:
        cmd = [str(ROOT / "src" / "evaluate.py"), "--arm", arm, "--label", f"{arm}__base",
               "--data-dir", str(args.data_dir), "--out-dir", str(evals_dir),
               "--splits", *eval_splits,
               "--capture-acts-split", "test_id", "--capture-max-items", "24"]
        if args.stratified_pairs_per_task > 0:
            cmd += ["--stratified-pairs-per-task", str(args.stratified_pairs_per_task)]
        elif args.max_eval_per_split > 0:
            cmd += ["--max-items-per-split", str(args.max_eval_per_split)]
        _exec(f"eval_{arm}__base", cmd)

    # Secondary matched-block-budget ablation: Stock executed under Q1 44v schedule (zero-shot recurrence)
    if not _past_soft_stop() and not args.skip_stock_loop_ablation:
        cmd = [str(ROOT / "src" / "evaluate.py"), "--arm", "stock_qwen08b", "--label", "stock_qwen08b__q1_loop44_zeroshot",
               "--schedule-override", "Q1", "--data-dir", str(args.data_dir), "--out-dir", str(evals_dir),
               "--splits", "test_id", "test_ood_band",
               "--stratified-pairs-per-task", str(args.stratified_pairs_per_task or 3)]
        _exec("eval_stock__q1_loop44_zeroshot", cmd)

    # 2. Matched 3x3 Adapter Tournament (prioritize unconfounded Q1/Q2 x {A,B,C} first, then Stock x {A,B,C}!)
    for arm in ARMS_ORDER:
        for sel in SELECTORS_ORDER:
            if _past_soft_stop():
                break
            lbl = f"{arm}__{sel}"
            adapter_file = adapters_dir / lbl / "adapter.safetensors"
            if not adapter_file.is_file():
                ok_tr = _exec(f"train_{lbl}", [
                    str(ROOT / "src" / "train_adapter.py"), "--arm", arm, "--selector", sel,
                    "--data-dir", str(args.data_dir), "--selector-receipt", str(sel_rec),
                    "--out-dir", str(adapters_dir),
                    "--epochs", str(args.epochs), "--lr", str(args.lr), "--grad-accum", str(args.grad_accum),
                    "--max-seq-len", str(args.max_seq_len),
                ])
                if not ok_tr:
                    continue
            cmd_ev = [
                str(ROOT / "src" / "evaluate.py"), "--arm", arm, "--label", lbl,
                "--adapter", str(adapter_file),
                "--data-dir", str(args.data_dir), "--out-dir", str(evals_dir),
                "--splits", *eval_splits,
            ]
            if args.stratified_pairs_per_task > 0:
                cmd_ev += ["--stratified-pairs-per-task", str(args.stratified_pairs_per_task)]
            elif args.max_eval_per_split > 0:
                cmd_ev += ["--max-items-per-split", str(args.max_eval_per_split)]
            _exec(f"eval_{lbl}", cmd_ev)

    analysis = analyze_all(args.artifacts_dir, args.data_dir)
    queue_state_path.write_text(json.dumps({
        "schema": "FATE-ANNEAL-01/gpu_queue/v1",
        "status": "FINISHED",
        "finished_local": datetime.now(LOCAL_TZ).isoformat(),
        "stages": stages,
        "models_evaluated": analysis["models_evaluated"],
    }, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, default=ROOT / "data")
    ap.add_argument("--artifacts-dir", type=Path, default=ROOT / "artifacts")
    ap.add_argument("--run-gpu", action="store_true")
    ap.add_argument("--analyze-only", action="store_true")
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--lr", type=float, default=2.0e-4)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--max-seq-len", type=int, default=576)
    ap.add_argument("--max-eval-per-split", type=int, default=0)
    ap.add_argument("--stratified-pairs-per-task", type=int, default=0)
    ap.add_argument("--skip-stock-loop-ablation", action="store_true")
    args = ap.parse_args()
    if args.analyze_only:
        res = analyze_all(args.artifacts_dir, args.data_dir)
        print(json.dumps({"models_evaluated": res["models_evaluated"]}, indent=2))
        return 0
    if args.run_gpu:
        return run_queue(args)
    adm = check_gpu_admission()
    print(json.dumps(adm, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
