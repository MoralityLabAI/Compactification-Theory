#!/usr/bin/env python3
"""Matched-prompt, matched-decoding, resume-safe evaluator for FATE-ANNEAL-01.

Scores every example with:
  - exact final correctness
  - intermediate node correctness & node coverage
  - Faith & Fate error taxonomy: type1 (local), type2 (propagated), type3 (recovery)
  - verified transition accuracy = (correct + type2) / n_non_base_nodes
  - rewrite invariance pairs (orig vs rewrite)
  - generated tokens, executed layer-visits (`tokens * num_visits`), wall seconds
  - optional visit-indexed activation capture (fp16, last prompt token, BAE-corpus schema)
    WITHOUT touching training gradients or objectives!
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.dataset import evaluate_item, load_split
from src.model_loader import (
    ACTIVATION_PROBE_VISITS,
    DEFAULT_LORA_TARGETS,
    ThermalGuard,
    ThermalStop,
    attach_lora,
    check_gpu_admission,
    cleanup_cuda,
    greedy_generate,
    load_lora_adapter,
    sha256_file,
    verify_and_load_model,
    verify_cache_parity,
)


MAX_NEW_TOKENS_BY_TASK = {
    "multiplication": 384,
    "dynamic_programming": 640,
    "einstein": 288,
    "stagecraft": 512,
    "replay": 80,
}


def _select_stratified_pairs(items: list[dict[str, Any]], pairs_per_task: int) -> list[dict[str, Any]]:
    """Select up to `pairs_per_task` root groups evenly across tasks and bands (preserving rewrite pairs!)."""
    if pairs_per_task <= 0:
        return items
    by_task_band: dict[str, dict[str, list[dict[str, Any]]]] = defaultdict(lambda: defaultdict(list))
    for it in items:
        by_task_band[f"{it['task']}::{it['band']}"][it["root_id"]].append(it)
    by_task_keys: dict[str, list[str]] = defaultdict(list)
    for tb in sorted(by_task_band.keys()):
        by_task_keys[tb.split("::", 1)[0]].append(tb)

    selected: list[dict[str, Any]] = []
    for task in sorted(by_task_keys.keys()):
        t_bands = by_task_keys[task]
        # Round-robin root_ids across all bands within this task
        band_roots = {tb: sorted(by_task_band[tb].keys()) for tb in t_bands}
        ptrs = {tb: 0 for tb in t_bands}
        picked_roots = 0
        made_progress = True
        while made_progress and picked_roots < pairs_per_task:
            made_progress = False
            for tb in t_bands:
                if ptrs[tb] < len(band_roots[tb]) and picked_roots < pairs_per_task:
                    rid = band_roots[tb][ptrs[tb]]
                    ptrs[tb] += 1
                    selected.extend(by_task_band[tb][rid])
                    picked_roots += 1
                    made_progress = True
    return selected


def run_eval(
    arm_key: str,
    label: str,
    data_dir: Path,
    out_dir: Path,
    *,
    splits: list[str],
    adapter_path: Path | None = None,
    schedule_override: str | None = None,
    capture_activations_split: str | None = None,
    capture_max_items: int = 32,
    max_items_per_split: int = 0,
    stratified_pairs_per_task: int = 0,
    skip_admission: bool = False,
) -> dict[str, Any]:
    if not skip_admission:
        adm = check_gpu_admission()
        if not adm["admitted"]:
            raise RuntimeError(f"GPU admission failed: {adm}")

    out_dir.mkdir(parents=True, exist_ok=True)
    pred_jsonl = out_dir / f"preds_{label}.jsonl"
    done_ids: set[str] = set()
    if pred_jsonl.is_file():
        for line in pred_jsonl.read_text(encoding="utf-8").splitlines():
            if line.strip():
                done_ids.add(json.loads(line)["item_id"])

    backbone, tok, sched, ver = verify_and_load_model(arm_key, device="cuda", schedule_override=schedule_override)
    lora_wrapped = None
    if adapter_path is not None:
        lora_wrapped, n_tr = attach_lora(backbone, r=8, alpha=16.0, dropout=0.0, targets=DEFAULT_LORA_TARGETS)
        load_lora_adapter(lora_wrapped, adapter_path)
        backbone.eval()

    parity = verify_cache_parity(backbone, sched, tok)
    use_cache = bool(parity["top1_match"] and parity["max_abs_logit_diff"] < 0.5)
    guard = ThermalGuard(out_dir / f"thermal_{label}.jsonl", sample_every=2, base_pace_s=0.03)

    cap_visits = ACTIVATION_PROBE_VISITS.get(arm_key) if (capture_activations_split and schedule_override is None) else None
    act_rows: list[np.ndarray] = []
    act_meta: list[dict[str, Any]] = []

    stopped_early = False
    stop_reason = None
    n_new = 0
    total_wall = 0.0
    total_gen_tok = 0
    total_prompt_tok = 0
    total_visits_exec = 0

    try:
        for sname in splits:
            items = load_split(data_dir, sname)
            if stratified_pairs_per_task > 0 and sname != "eval_replay":
                items = _select_stratified_pairs(items, stratified_pairs_per_task)
            elif max_items_per_split > 0:
                items = items[:max_items_per_split]
            for it in items:
                iid = it["item_id"]
                if iid in done_ids:
                    continue
                guard.check(f"{label}/{sname}/{iid}")
                do_cap = (cap_visits is not None and sname == capture_activations_split and len(act_rows) < capture_max_items)
                base_cap = MAX_NEW_TOKENS_BY_TASK.get(it["task"], 256)
                # Non-truncating dynamic cap: prevents 640-tok babble on short prompts while keeping >=25%+24 headroom over gold!
                dyn_cap = int(1.25 * int(it.get("completion_tokens", base_cap))) + 24
                max_new = max(48, min(base_cap, max(dyn_cap, 64)))
                pred_text, n_gen, wall_s, cap_dict = greedy_generate(
                    backbone, sched, tok, it["prompt"], max_new_tokens=max_new, use_cache=use_cache,
                    capture_visits=cap_visits if do_cap else None,
                )
                scored = evaluate_item(it, pred_text)
                n_prompt = int(it["prompt_tokens"])
                visits_exec = int((n_prompt + n_gen) * sched["num_visits"])
                rec = {
                    "label": label,
                    "arm_key": arm_key,
                    "schedule_arm": sched["arm"],
                    "num_visits": sched["num_visits"],
                    "split_file": sname,
                    "item_id": iid,
                    "root_id": it["root_id"],
                    "task": it["task"],
                    "band": it["band"],
                    "motif": it["motif"],
                    "is_rewrite": bool(it["is_rewrite"]),
                    "depth": int(it["graph_metrics"]["depth"]),
                    "topo_width": int(it["graph_metrics"]["topo_width"]),
                    "avg_parallelism": float(it["graph_metrics"]["avg_parallelism"]),
                    "primal_treewidth": it["graph_metrics"].get("primal_treewidth"),
                    "prompt_tokens": n_prompt,
                    "gen_tokens": int(n_gen),
                    "executed_block_visits": visits_exec,
                    "wall_s": round(wall_s, 4),
                    "use_cache": use_cache,
                    "pred_text": pred_text,
                    **scored,
                }
                with pred_jsonl.open("a", encoding="utf-8", newline="\n") as f:
                    f.write(json.dumps(rec, sort_keys=True, ensure_ascii=False) + "\n")
                done_ids.add(iid)
                n_new += 1
                total_wall += wall_s
                total_gen_tok += n_gen
                total_prompt_tok += n_prompt
                total_visits_exec += visits_exec

                if do_cap and cap_dict and len(cap_dict) == len(cap_visits):
                    mat = np.stack([cap_dict[v].numpy()[0] for v in cap_visits], axis=0)  # [V, 1024] fp16
                    act_rows.append(mat)
                    act_meta.append({
                        "item_id": iid,
                        "root_id": it["root_id"],
                        "task": it["task"],
                        "band": it["band"],
                        "motif": it["motif"],
                        "final_correct": scored["final_correct"],
                        "visits": list(cap_visits),
                        "phys_layers": [sched["physical_order"][v] for v in cap_visits],
                        "model_revision": ver["weights_sha256"],
                    })
    except ThermalStop as exc:
        stopped_early = True
        stop_reason = str(exc)

    if act_rows:
        act_dir = out_dir / "activations"
        act_dir.mkdir(parents=True, exist_ok=True)
        arr = np.stack(act_rows, axis=0)  # [N, V, D] fp16
        np.savez(act_dir / f"{label}_visit_acts.npz", hidden_states=arr, visits=np.asarray(cap_visits, dtype=np.int32))
        (act_dir / f"{label}_visit_acts_meta.json").write_text(
            json.dumps({"label": label, "arm_key": arm_key, "shape": list(arr.shape), "dtype": str(arr.dtype), "rows": act_meta}, indent=2) + "\n",
            encoding="utf-8", newline="\n",
        )

    post_sha = sha256_file(Path(ver["weights_path"]))
    assert post_sha == ver["weights_sha256"], f"Base weights mutated during eval! {post_sha}"
    peak_alloc = float(torch.cuda.max_memory_allocated() / (1024 ** 2)) if torch.cuda.is_available() else 0.0
    peak_res = float(torch.cuda.max_memory_reserved() / (1024 ** 2)) if torch.cuda.is_available() else 0.0

    del backbone
    cleanup_cuda()

    summary = {
        "schema": "FATE-ANNEAL-01/eval_receipt/v1",
        "label": label,
        "arm_key": arm_key,
        "schedule_arm": sched["arm"],
        "schedule_override": schedule_override,
        "num_visits": sched["num_visits"],
        "adapter_path": None if adapter_path is None else str(adapter_path),
        "weights_sha256_pre": ver["weights_sha256"],
        "weights_sha256_post": post_sha,
        "base_weights_unchanged": True,
        "cache_parity": parity,
        "use_cache": use_cache,
        "n_new_items": n_new,
        "n_total_records": len(done_ids),
        "wall_s_new": round(total_wall, 3),
        "prompt_tokens_new": total_prompt_tok,
        "gen_tokens_new": total_gen_tok,
        "executed_block_visits_new": total_visits_exec,
        "peak_alloc_mib": round(peak_alloc, 2),
        "peak_reserved_mib": round(peak_res, 2),
        "max_temp_c": round(guard.max_temp_c, 1),
        "n_cooldowns": guard.cooldowns,
        "stopped_early": stopped_early,
        "stop_reason": stop_reason,
        "activations_captured": len(act_rows),
        "preds_file": str(pred_jsonl),
    }
    (out_dir / f"receipt_{label}.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    return summary


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True, choices=["stock_qwen08b", "30m_q1_ord", "30m_q2_ord"])
    ap.add_argument("--label", required=True)
    ap.add_argument("--data-dir", type=Path, default=ROOT / "data")
    ap.add_argument("--out-dir", type=Path, default=ROOT / "artifacts" / "evals")
    ap.add_argument("--splits", nargs="+", default=["test_id", "test_ood_motif", "test_ood_band", "eval_replay"])
    ap.add_argument("--adapter", type=Path, default=None)
    ap.add_argument("--schedule-override", type=str, default=None)
    ap.add_argument("--capture-acts-split", type=str, default=None)
    ap.add_argument("--capture-max-items", type=int, default=32)
    ap.add_argument("--max-items-per-split", type=int, default=0)
    ap.add_argument("--stratified-pairs-per-task", type=int, default=0)
    ap.add_argument("--skip-admission", action="store_true")
    args = ap.parse_args()
    res = run_eval(
        args.arm, args.label, args.data_dir, args.out_dir,
        splits=args.splits, adapter_path=args.adapter, schedule_override=args.schedule_override,
        capture_activations_split=args.capture_acts_split, capture_max_items=args.capture_max_items,
        max_items_per_split=args.max_items_per_split,
        stratified_pairs_per_task=args.stratified_pairs_per_task,
        skip_admission=args.skip_admission,
    )
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
