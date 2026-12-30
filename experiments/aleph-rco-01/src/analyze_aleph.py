#!/usr/bin/env python3
"""Paired root-level bootstrap, McNemar legal-order-shuffle invariance, and MAM-02 analysis for ALEPH-RCO-01."""
from __future__ import annotations

import json
import math
from collections import defaultdict
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import numpy as np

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


def paired_root_bootstrap(
    scores_a: dict[str, float],
    scores_b: dict[str, float],
    *,
    n_boot: int = 5000,
    seed: int = 20261228,
) -> dict[str, Any]:
    roots = sorted(set(scores_a) & set(scores_b))
    if not roots:
        return {"n_roots": 0, "mean_a": None, "mean_b": None, "delta_b_minus_a": None, "ci95": None, "p_signflip": 1.0}
    va = np.asarray([scores_a[r] for r in roots], dtype=np.float64)
    vb = np.asarray([scores_b[r] for r in roots], dtype=np.float64)
    diffs = vb - va
    obs = float(np.mean(diffs))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(roots), size=(n_boot, len(roots)))
    lo, hi = np.percentile(np.mean(diffs[idx], axis=1), [2.5, 97.5])
    signs = rng.choice([-1.0, 1.0], size=(n_boot, len(roots)))
    perm = np.mean(signs * diffs[None, :], axis=1)
    p_val = float((np.sum(np.abs(perm) >= abs(obs) - 1e-12) + 1) / (n_boot + 1))
    return {
        "n_roots": len(roots),
        "mean_a": round(float(np.mean(va)), 5),
        "mean_b": round(float(np.mean(vb)), 5),
        "delta_b_minus_a": round(obs, 5),
        "ci95": [round(float(lo), 5), round(float(hi), 5)],
        "p_signflip": round(p_val, 6),
    }


def mcnemar_exact(pairs: list[tuple[int, int]]) -> dict[str, Any]:
    n01 = sum(1 for a, b in pairs if a == 0 and b == 1)
    n10 = sum(1 for a, b in pairs if a == 1 and b == 0)
    n11 = sum(1 for a, b in pairs if a == 1 and b == 1)
    n00 = sum(1 for a, b in pairs if a == 0 and b == 0)
    nd = n01 + n10
    if nd == 0:
        p = 1.0
    else:
        k = min(n01, n10)
        p = min(1.0, 2.0 * sum(math.comb(nd, i) * (0.5**nd) for i in range(k + 1)))
    return {
        "n_pairs": len(pairs),
        "both_correct": n11,
        "both_wrong": n00,
        "orig_only": n10,
        "rewrite_only": n01,
        "agreement_rate": round((n11 + n00) / max(1, len(pairs)), 5),
        "flip_rate": round(nd / max(1, len(pairs)), 5),
        "p_exact": round(p, 6),
    }


def _agg(rows: list[dict[str, Any]]) -> dict[str, Any]:
    if not rows:
        return {"n": 0}
    return {
        "n": len(rows),
        "strict_json": round(float(np.mean([1.0 if r["strict_json_ok"] else 0.0 for r in rows])), 4),
        "parsed_json": round(float(np.mean([1.0 if r["parsed_json_ok"] else 0.0 for r in rows])), 4),
        "schema_ok": round(float(np.mean([1.0 if r["schema_ok"] else 0.0 for r in rows])), 4),
        "exact_legal": round(float(np.mean([1.0 if r["exact_legal"] else 0.0 for r in rows])), 4),
        "legality_frac": round(float(np.mean([r["legality_frac"] for r in rows])), 4),
        "loc_cov_frac": round(float(np.mean([r["loc_coverage_frac"] for r in rows])), 4),
        "low_rep": round(float(np.mean([1.0 if r["low_rep_ok"] else 0.0 for r in rows])), 4),
        "mean_gen_tok": round(float(np.mean([r["gen_tokens"] for r in rows])), 2),
        "mean_wall_s": round(float(np.mean([r["wall_s"] for r in rows])), 3),
    }


def _root_map(rows: list[dict[str, Any]], key: str, split_filter: set[str] | None = None) -> dict[str, float]:
    buckets: dict[str, list[float]] = defaultdict(list)
    for r in rows:
        if split_filter is not None and r["split_file"] not in split_filter:
            continue
        v = r[key]
        buckets[r["root_id"]].append(float(v) if isinstance(v, (int, float, bool)) else 0.0)
    return {rid: sum(vs) / len(vs) for rid, vs in buckets.items()}


def main() -> int:
    root = Path(__file__).resolve().parents[1]
    art = root / "artifacts"
    ev_dir = art / "evals"
    ad_dir = art / "adapters"
    an_dir = art / "analysis"
    an_dir.mkdir(parents=True, exist_ok=True)

    preds: dict[str, list[dict[str, Any]]] = {}
    summaries: dict[str, Any] = {}
    eval_receipts: dict[str, Any] = {}
    train_receipts: dict[str, Any] = {}

    for p in sorted(ev_dir.glob("preds_*.jsonl")):
        lbl = p.stem[len("preds_") :]
        rows = [json.loads(ln) for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip()]
        if not rows:
            continue
        preds[lbl] = rows
        by_sp: dict[str, list[dict[str, Any]]] = defaultdict(list)
        by_g: dict[str, list[dict[str, Any]]] = defaultdict(list)
        by_st: dict[str, list[dict[str, Any]]] = defaultdict(list)
        rw_pairs: dict[str, dict[str, int]] = defaultdict(dict)
        order_match: dict[str, dict[str, list[str]]] = defaultdict(dict)
        for r in rows:
            by_sp[r["split_file"]].append(r)
            by_g[r["game"]].append(r)
            by_st[r["stratum"]].append(r)
            if r["game"] == "ai_diplomacy":
                slot = "rw" if r["is_rewrite"] else "orig"
                rw_pairs[r["root_id"]][slot] = int(bool(r["exact_legal"]))
                order_match[r["root_id"]][slot] = list(r.get("canonical_orders", []))
        pairs = [(v["orig"], v["rw"]) for v in rw_pairs.values() if "orig" in v and "rw" in v]
        exact_action_same = [
            1 if (v["orig"] == v["rw"] and len(v["orig"]) > 0) else 0
            for v in order_match.values() if "orig" in v and "rw" in v
        ]
        summaries[lbl] = {
            "overall": _agg(rows),
            "by_split": {k: _agg(v) for k, v in sorted(by_sp.items())},
            "by_game": {k: _agg(v) for k, v in sorted(by_g.items())},
            "by_stratum": {k: _agg(v) for k, v in sorted(by_st.items())},
            "rewrite_legal_invariance": mcnemar_exact(pairs) if pairs else {"n_pairs": 0},
            "rewrite_exact_orders_match": round(float(np.mean(exact_action_same)), 4) if exact_action_same else 0.0,
        }
        rp = ev_dir / f"receipt_{lbl}.json"
        if rp.is_file():
            eval_receipts[lbl] = json.loads(rp.read_text(encoding="utf-8"))
        tp = ad_dir / lbl / "train_receipt.json"
        if tp.is_file():
            train_receipts[lbl] = json.loads(tp.read_text(encoding="utf-8"))

    # Pairwise root-level contrasts across trained adapters
    order = [m for m in ("aleph_a1b__A_uniform", "aleph_a1b__B_greedy", "aleph_a1b__C_qubo_sa", "aleph_a1b__R_rco") if m in preds]
    contrasts: dict[str, Any] = {}
    p_ood_leg: dict[str, float] = {}
    p_id_leg: dict[str, float] = {}
    p_rep_leg: dict[str, float] = {}
    for i in range(len(order)):
        for j in range(i + 1, len(order)):
            a, b = order[i], order[j]
            sa, sb = a.split("__", 1)[1], b.split("__", 1)[1]
            for sp_name, sp_set in (
                ("test_id", {"test_id"}),
                ("test_ood_motif", {"test_ood_motif"}),
                ("eval_replay", {"eval_replay"}),
                ("all_eval", {"test_id", "test_ood_motif", "eval_replay"}),
            ):
                for metric in ("exact_legal", "strict_json_ok", "legality_frac"):
                    ma = _root_map(preds[a], metric, sp_set)
                    mb = _root_map(preds[b], metric, sp_set)
                    key = f"{sb}_minus_{sa}__{sp_name}__{metric}"
                    contrasts[key] = paired_root_bootstrap(ma, mb)
                    if metric == "exact_legal":
                        if sp_name == "test_ood_motif":
                            p_ood_leg[key] = contrasts[key]["p_signflip"]
                        elif sp_name == "test_id":
                            p_id_leg[key] = contrasts[key]["p_signflip"]
                        elif sp_name == "eval_replay":
                            p_rep_leg[key] = contrasts[key]["p_signflip"]

    # Also base vs each adapter
    base_deltas: dict[str, Any] = {}
    if "aleph_a1b__base" in preds:
        for m in order:
            for sp_name in ("test_id", "test_ood_motif", "eval_replay"):
                ma = _root_map(preds["aleph_a1b__base"], "exact_legal", {sp_name})
                mb = _root_map(preds[m], "exact_legal", {sp_name})
                base_deltas[f"{m}_minus_base__{sp_name}__exact_legal"] = paired_root_bootstrap(ma, mb)

    out = {
        "schema": "ALEPH-RCO-01/analysis_summary/v1",
        "generated_local": datetime.now(LOCAL_TZ).isoformat(),
        "models_evaluated": sorted(preds.keys()),
        "summaries": summaries,
        "base_deltas": base_deltas,
        "pairwise_contrasts": contrasts,
        "holm_adjusted_exact_legal": {
            "test_id": holm_bonferroni(p_id_leg) if p_id_leg else {},
            "test_ood_motif": holm_bonferroni(p_ood_leg) if p_ood_leg else {},
            "eval_replay": holm_bonferroni(p_rep_leg) if p_rep_leg else {},
        },
        "train_receipts_compact": {
            k: {
                kk: v[kk] for kk in (
                    "base_weights_unchanged", "n_selected_items", "n_opt_steps",
                    "initial_nll", "final_nll", "total_supervised_tokens",
                    "total_forward_tokens", "selector_runtime_s", "selector_repair_edits",
                    "train_wall_s", "total_charged_s_incl_selector",
                    "peak_reserved_mib", "max_temp_c", "adapter_sha256",
                )
            }
            for k, v in train_receipts.items()
        },
        "eval_receipts_compact": {
            k: {
                kk: v[kk] for kk in (
                    "base_weights_unchanged", "n_total_records", "wall_s_new",
                    "gen_tokens_new", "peak_reserved_mib", "max_temp_c",
                )
            }
            for k, v in eval_receipts.items()
        },
    }
    (an_dir / "analysis_summary.json").write_text(json.dumps(out, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps({"models": out["models_evaluated"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
