#!/usr/bin/env python3
"""Build episode-disjoint, zero-leak Aleph-A-1B SFT & evaluation splits from overnight-games-01.

Source corpus:
  AlephFunk/overnight-games-4way-01-curated (sft/train.jsonl, 9,011 rows scanned)
  + audit-only overlap check against annotation_bench/private_steward/review_map.jsonl
    (PROVISIONAL automated reviews — NEVER used for selection or VERIFIED_TRAIN gating!).

Hard gates:
  - Strict JSON object parse (markdown fences stripped only if well-formed).
  - Reject degenerate prompt-echo completions (filters out all 74/74 datagoblin_aleph rows).
  - Exact deterministic engine legality check on ai_diplomacy (every order legal AND every
    orderable location covered exactly once, verified directly against the prompt list!).
  - Strict schema checks on ai_court and they_sing.
  - Bigram repetition ratio < 0.55.
  - Exact SmolLM2 token lengths <= max_seq_len (default 1536, zero silent truncation!).

Splits (ZERO episode overlap, ZERO OOD motif leak into train_pool):
  - train_pool:     ID ai_diplomacy (year<=1905, M/A, n_locs<=4)
                    + they_sing (train episodes)
                    + replay = ai_court (train episodes, non-target retention slice!)
  - eval_replay:    held-out ai_court episodes (24 balanced items)
  - test_id:        held-out ai_diplomacy ID (with legal-order-shuffled rewrite pairs!)
                    + held-out they_sing episodes
  - test_ood_motif: held-out ai_diplomacy episodes ONLY, strictly unseen motifs/bands:
                    {R retreat phase, n_locs >= 5, year >= 1906}, each with rewrite pair!
  - dev:            disjoint ai_diplomacy ID dev episodes
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from transformers import AutoTokenizer

DEFAULT_SOURCE_SFT = Path(r"<LOCAL_OVERNIGHT_SFT_JSONL>")
DEFAULT_REVIEW_MAP = Path(r"<LOCAL_ANNOTATION_REVIEW_MAP>")
DEFAULT_TOK_DIR = Path(r"<LOCAL_SMOLLM2_TOK_DIR>")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def bigram_rep_ratio(text: str) -> float:
    toks = text.lower().split()
    if len(toks) < 6:
        return 0.0
    bgs = [(toks[i], toks[i + 1]) for i in range(len(toks) - 1)]
    return 1.0 - (len(set(bgs)) / len(bgs))


def parse_diplomacy_legal_orders(user_text: str) -> tuple[dict[str, list[str]], tuple[int, int] | None]:
    m = re.search(r"((?:Your e|E)xact legal orders by location[^\n]*:\n)(.*?)(\n\nReturn |\Z)", user_text, re.S)
    if not m:
        return {}, None
    locs: dict[str, list[str]] = {}
    for ln in m.group(2).splitlines():
        s = ln.strip()
        if not s or ":" not in s:
            continue
        loc, rhs = s.split(":", 1)
        opts = [o.strip() for o in rhs.split("|") if o.strip()]
        if opts:
            locs[loc.strip()] = opts
    return locs, (m.start(2), m.end(2))


def verify_diplomacy_exact(user_text: str, obj: dict[str, Any]) -> tuple[bool, float, int, int]:
    locs, _ = parse_diplomacy_legal_orders(user_text)
    orders = obj.get("orders")
    if not isinstance(orders, list) or not locs or len(orders) == 0:
        return False, 0.0, 0, 0
    all_opts = {o for lst in locs.values() for o in lst}
    n_legal = sum(1 for o in orders if isinstance(o, str) and o.strip() in all_opts)
    covered: set[str] = set()
    n_support_convoy = 0
    for o in orders:
        if not isinstance(o, str):
            continue
        os = o.strip()
        if " S " in os or " C " in os:
            n_support_convoy += 1
        for loc, opts in locs.items():
            if os in opts:
                covered.add(loc)
    exact = n_legal == len(orders) and len(covered) == len(locs) and len(orders) == len(locs)
    return exact, n_legal / len(orders), len(locs), n_support_convoy


def make_diplomacy_rewrite_prompt(user_text: str, seed: int) -> str | None:
    """Semantics-preserving rewrite: deterministically permute locations AND options within each location."""
    locs, span = parse_diplomacy_legal_orders(user_text)
    if not locs or span is None:
        return None
    rng = random.Random(seed)
    items = list(locs.items())
    if len(items) > 1:
        rng.shuffle(items)
    new_lines = []
    for loc, opts in items:
        opts2 = list(opts)
        if len(opts2) > 1:
            rng.shuffle(opts2)
        new_lines.append(f"  {loc}: " + " | ".join(opts2))
    rewritten = user_text[: span[0]] + "\n".join(new_lines) + user_text[span[1] :]
    return rewritten if rewritten != user_text else None


def dip_phase_type(phase: str) -> str:
    return phase[-1] if phase and phase[-1] in ("M", "R", "A") else "O"


def dip_year(phase: str) -> int:
    m = re.search(r"(\d{4})", phase or "")
    return int(m.group(1)) if m else 0


def format_aleph_prompt(messages: list[dict[str, str]], user_override: str | None = None) -> str:
    sys_t = "\n\n".join(m["content"] for m in messages if m["role"] == "system")
    usr_t = user_override if user_override is not None else "\n\n".join(m["content"] for m in messages if m["role"] == "user")
    raw = f"{sys_t}\n\n{usr_t}" if sys_t else usr_t
    return f"{raw}\n\nResponse:\n"


def compute_engine_value(item: dict[str, Any]) -> float:
    """Parent-agnostic, test-free, PROVISIONAL-label-free structural instructional value in [0.05, 1.0]."""
    g = item["game"]
    mm = item["meta"]
    q_eng = float(mm.get("engine_quality_score", 0.5))
    comms_b = 0.08 if mm.get("has_comms", False) else 0.0
    if g == "ai_diplomacy":
        loc_s = min(1.0, mm.get("n_locs", 1) / 5.0)
        sc_s = min(1.0, mm.get("n_support_convoy", 0) / 3.0)
        adj_b = 0.08 if mm.get("phase_type") == "A" else 0.0
        val = 0.35 * q_eng + 0.30 * loc_s + 0.20 * sc_s + comms_b + adj_b
    elif g == "they_sing":
        n_ord = int(mm.get("n_orders", 0))
        n_msg = int(mm.get("n_messages", 0))
        rich = min(1.0, (n_ord + n_msg) / 4.0)
        val = 0.40 * q_eng + 0.35 * rich + 0.15 + comms_b
    else:  # ai_court replay
        has_pub = 0.12 if mm.get("has_public_msg") else 0.0
        has_sec = 0.18 if mm.get("phase") == "whisper_and_secret_action" else 0.0
        val = 0.45 * q_eng + has_pub + has_sec + comms_b + 0.10
    return round(min(1.0, max(0.05, val)), 6)


def _balanced_take(items: list[dict[str, Any]], k: int, rng: random.Random) -> list[dict[str, Any]]:
    if len(items) <= k:
        return list(items)
    by_ep: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for it in items:
        by_ep[it["episode_id"]].append(it)
    for lst in by_ep.values():
        rng.shuffle(lst)
    eps = sorted(by_ep.keys())
    rng.shuffle(eps)
    out: list[dict[str, Any]] = []
    ptrs = {e: 0 for e in eps}
    while len(out) < k:
        progressed = False
        for e in eps:
            if ptrs[e] < len(by_ep[e]) and len(out) < k:
                out.append(by_ep[e][ptrs[e]])
                ptrs[e] += 1
                progressed = True
        if not progressed:
            break
    return out


def build_splits(
    source_sft: Path,
    review_map_path: Path,
    tok_dir: Path,
    out_dir: Path,
    *,
    max_seq_len: int = 1536,
    seed: int = 20261228,
) -> dict[str, Any]:
    rng = random.Random(seed)
    tok = AutoTokenizer.from_pretrained(str(tok_dir), local_files_only=True)
    tok_sha = sha256_file(tok_dir / "tokenizer.json")
    eos_id = int(tok.eos_token_id)

    review_ids: set[str] = set()
    if review_map_path.is_file():
        for ln in review_map_path.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                review_ids.add(json.loads(ln)["item_id"])

    rejects: Counter[str] = Counter()
    rejects_by_model: Counter[str] = Counter()
    clean_by_game: dict[str, list[dict[str, Any]]] = defaultdict(list)
    raw_count = 0

    for ln in source_sft.read_text(encoding="utf-8").splitlines():
        if not ln.strip():
            continue
        raw_count += 1
        r = json.loads(ln)
        src_m = r["source_model"]
        g = r["game"]
        s = r["messages"][-1]["content"].strip()
        if s.startswith("```"):
            try:
                s = s.split("\n", 1)[1].rsplit("```", 1)[0].strip()
            except Exception:
                rejects["bad_fence"] += 1
                rejects_by_model[f"{src_m}:bad_fence"] += 1
                continue
        try:
            obj = json.loads(s)
        except Exception:
            rejects["bad_json"] += 1
            rejects_by_model[f"{src_m}:bad_json"] += 1
            continue
        if not isinstance(obj, dict):
            rejects["not_dict"] += 1
            continue
        if "Your response should follow the supplied JSON format" in s:
            rejects["degenerate_echo"] += 1
            rejects_by_model[f"{src_m}:echo"] += 1
            continue
        if bigram_rep_ratio(s) >= 0.55:
            rejects["high_repetition"] += 1
            rejects_by_model[f"{src_m}:rep"] += 1
            continue

        user_t = r["messages"][1]["content"]
        phase = r.get("phase") or "unknown"
        meta: dict[str, Any] = {
            "source_model": src_m,
            "phase": phase,
            "engine_quality_score": float(r.get("quality_score", 0.5)),
            "engine_legality": float(r.get("legality", 0.0)),
            "has_comms": bool(r.get("has_comms", False)),
        }

        if g == "ai_diplomacy":
            exact, leg, n_locs, n_sc = verify_diplomacy_exact(user_t, obj)
            if not exact:
                rejects["dip_inexact_or_missing_loc"] += 1
                rejects_by_model[f"{src_m}:dip_inexact"] += 1
                continue
            pt = dip_phase_type(phase)
            yr = dip_year(phase)
            meta.update({"phase_type": pt, "year": yr, "n_locs": n_locs, "n_support_convoy": n_sc})
            if pt == "R":
                stratum = "dip:R_retreat"
                is_ood = True
            elif n_locs >= 5:
                stratum = "dip:high_loc5plus"
                is_ood = True
            elif yr >= 1906:
                stratum = "dip:late_1906plus"
                is_ood = True
            elif pt == "A":
                stratum = "dip:A_adjust"
                is_ood = False
            elif n_locs <= 2:
                stratum = "dip:M_loc12"
                is_ood = False
            elif n_locs == 3:
                stratum = "dip:M_loc3"
                is_ood = False
            else:
                stratum = "dip:M_loc4"
                is_ood = False
        elif g == "ai_court":
            if not any(k in obj for k in ("public_message", "action", "whispers", "secret_action")):
                rejects["court_schema_miss"] += 1
                continue
            meta["has_public_msg"] = isinstance(obj.get("public_message"), str) and bool(obj["public_message"].strip())
            stratum = f"replay:{phase}"
            is_ood = False
        elif g == "they_sing":
            if not any(k in obj for k in ("messages", "orders", "actions", "action")):
                rejects["ts_schema_miss"] += 1
                continue
            meta["n_orders"] = len(obj.get("orders", [])) if isinstance(obj.get("orders"), list) else 0
            meta["n_messages"] = len(obj.get("messages", [])) if isinstance(obj.get("messages"), list) else 0
            stratum = f"ts:{phase}"
            is_ood = False
        else:
            rejects["other_game"] += 1
            continue

        prompt_str = format_aleph_prompt(r["messages"])
        comp_str = json.dumps(obj, ensure_ascii=False, separators=(",", ":"))
        p_ids = tok.encode(prompt_str, add_special_tokens=False)
        c_ids = tok.encode(comp_str, add_special_tokens=False)
        tot_tok = len(p_ids) + len(c_ids) + 1
        if tot_tok > max_seq_len:
            rejects["over_max_seq_len"] += 1
            continue

        item = {
            "item_id": r["id"],
            "episode_id": r["episode_id"],
            "root_id": r["id"],
            "game": g,
            "is_replay": (g == "ai_court"),
            "stratum": stratum,
            "is_ood_motif": is_ood,
            "is_rewrite": False,
            "verified": True,
            "verification_basis": "strict_json_and_exact_prompt_legality" if g == "ai_diplomacy" else "strict_json_and_engine_sft_schema",
            "prompt": prompt_str,
            "user_text": user_t,
            "system_text": "\n\n".join(m["content"] for m in r["messages"] if m["role"] == "system"),
            "completion": comp_str,
            "prompt_tokens": len(p_ids),
            "completion_tokens": len(c_ids) + 1,
            "total_tokens": tot_tok,
            "prompt_sha256": hashlib.sha256(prompt_str.encode("utf-8")).hexdigest(),
            "provisional_review_overlap": (r["id"] in review_ids),
            "meta": meta,
        }
        item["value"] = compute_engine_value(item)
        clean_by_game[g].append(item)

    # ---- Strict episode-disjoint splits ----
    # 1. Replay game: ai_court (9 train eps, 4 eval_replay eps)
    court_eps = sorted({it["episode_id"] for it in clean_by_game["ai_court"]})
    rng.shuffle(court_eps)
    court_eval_eps = set(court_eps[:4])
    court_train_eps = set(court_eps[4:])
    court_tr_by_s: dict[str, list[dict[str, Any]]] = defaultdict(list)
    court_ev_by_s: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for it in clean_by_game["ai_court"]:
        if it["episode_id"] in court_eval_eps:
            court_ev_by_s[it["stratum"]].append(it)
        else:
            court_tr_by_s[it["stratum"]].append(it)
    train_replay = _balanced_take(court_tr_by_s["replay:court_session"], 55, rng) + _balanced_take(court_tr_by_s["replay:whisper_and_secret_action"], 55, rng)
    eval_replay = _balanced_take(court_ev_by_s["replay:court_session"], 12, rng) + _balanced_take(court_ev_by_s["replay:whisper_and_secret_action"], 12, rng)

    # 2. Secondary target game: they_sing (9 train eps, 4 test_id eps)
    ts_eps = sorted({it["episode_id"] for it in clean_by_game["they_sing"]})
    rng.shuffle(ts_eps)
    ts_test_eps = set(ts_eps[:4])
    ts_tr_by_s: dict[str, list[dict[str, Any]]] = defaultdict(list)
    ts_te_by_s: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for it in clean_by_game["they_sing"]:
        if it["episode_id"] in ts_test_eps:
            ts_te_by_s[it["stratum"]].append(it)
        else:
            ts_tr_by_s[it["stratum"]].append(it)
    train_ts = (
        _balanced_take(ts_tr_by_s["ts:NEGOTIATION"], 35, rng)
        + _balanced_take(ts_tr_by_s["ts:ALLOCATION"], 40, rng)
        + _balanced_take(ts_tr_by_s["ts:ACTION_DECLARATION"], 30, rng)
    )
    test_ts = (
        _balanced_take(ts_te_by_s["ts:NEGOTIATION"], 4, rng)
        + _balanced_take(ts_te_by_s["ts:ALLOCATION"], 4, rng)
        + _balanced_take(ts_te_by_s["ts:ACTION_DECLARATION"], 4, rng)
    )

    # 3. Primary target game: ai_diplomacy (ZERO episode overlap across train/dev/test_id/test_ood_motif!)
    dip_by_ep: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for it in clean_by_game["ai_diplomacy"]:
        dip_by_ep[it["episode_id"]].append(it)
    r_eps = sorted(ep for ep, lst in dip_by_ep.items() if any(it["stratum"] == "dip:R_retreat" for it in lst))
    ood_rich_eps = sorted(
        ep for ep, lst in dip_by_ep.items()
        if ep not in r_eps and any(it["is_ood_motif"] for it in lst)
    )
    rng.shuffle(ood_rich_eps)
    # Assign OOD eps: all R-eps + 36 rich OOD eps (guarantees ample OOD items with zero train overlap)
    dip_ood_eps = set(r_eps) | set(ood_rich_eps[:36])
    rem_eps = sorted(ep for ep in dip_by_ep if ep not in dip_ood_eps)
    rng.shuffle(rem_eps)
    dip_test_id_eps = set(rem_eps[:24])
    dip_dev_eps = set(rem_eps[24:34])
    dip_train_eps = set(rem_eps[34:])

    dip_tr_by_s: dict[str, list[dict[str, Any]]] = defaultdict(list)
    dip_dev_items: list[dict[str, Any]] = []
    dip_id_by_s: dict[str, list[dict[str, Any]]] = defaultdict(list)
    dip_ood_by_s: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for ep, lst in dip_by_ep.items():
        if ep in dip_train_eps:
            for it in lst:
                if not it["is_ood_motif"]:
                    dip_tr_by_s[it["stratum"]].append(it)
        elif ep in dip_dev_eps:
            for it in lst:
                if not it["is_ood_motif"]:
                    dip_dev_items.append(it)
        elif ep in dip_test_id_eps:
            for it in lst:
                if not it["is_ood_motif"]:
                    dip_id_by_s[it["stratum"]].append(it)
        elif ep in dip_ood_eps:
            for it in lst:
                if it["is_ood_motif"]:
                    dip_ood_by_s[it["stratum"]].append(it)

    train_dip = (
        _balanced_take(dip_tr_by_s["dip:M_loc12"], 65, rng)
        + _balanced_take(dip_tr_by_s["dip:M_loc3"], 70, rng)
        + _balanced_take(dip_tr_by_s["dip:M_loc4"], 65, rng)
        + _balanced_take(dip_tr_by_s["dip:A_adjust"], 60, rng)
    )
    dev_items = _balanced_take(dip_dev_items, 24, rng)
    test_id_dip_orig = (
        _balanced_take(dip_id_by_s["dip:M_loc12"], 4, rng)
        + _balanced_take(dip_id_by_s["dip:M_loc3"], 4, rng)
        + _balanced_take(dip_id_by_s["dip:M_loc4"], 4, rng)
        + _balanced_take(dip_id_by_s["dip:A_adjust"], 4, rng)
    )
    test_ood_orig = (
        _balanced_take(dip_ood_by_s["dip:R_retreat"], 8, rng)
        + _balanced_take(dip_ood_by_s["dip:high_loc5plus"], 8, rng)
        + _balanced_take(dip_ood_by_s["dip:late_1906plus"], 8, rng)
    )

    def _expand_with_rewrites(items: list[dict[str, Any]], tag: str) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for idx, it in enumerate(items):
            orig = {**it, "split": tag, "is_rewrite": False}
            out.append(orig)
            rw_user = make_diplomacy_rewrite_prompt(it["user_text"], seed + 10000 + idx)
            if rw_user is not None:
                rw_prompt = f"{it['system_text']}\n\n{rw_user}\n\nResponse:\n"
                rw_p_ids = tok.encode(rw_prompt, add_special_tokens=False)
                if len(rw_p_ids) + it["completion_tokens"] <= max_seq_len:
                    rw = {
                        **it,
                        "item_id": it["item_id"] + "__rw",
                        "split": tag,
                        "is_rewrite": True,
                        "prompt": rw_prompt,
                        "user_text": rw_user,
                        "prompt_tokens": len(rw_p_ids),
                        "total_tokens": len(rw_p_ids) + it["completion_tokens"],
                        "prompt_sha256": hashlib.sha256(rw_prompt.encode("utf-8")).hexdigest(),
                    }
                    out.append(rw)
        return out

    train_pool = [{**it, "split": "train"} for it in (train_dip + train_ts + train_replay)]
    dev_split = [{**it, "split": "dev"} for it in dev_items]
    test_id_split = _expand_with_rewrites(test_id_dip_orig, "test_id") + [{**it, "split": "test_id"} for it in test_ts]
    test_ood_split = _expand_with_rewrites(test_ood_orig, "test_ood_motif")
    eval_replay_split = [{**it, "split": "eval_replay"} for it in eval_replay]

    # ---- Hard zero-leak assertions ----
    splits = {
        "train_pool": train_pool,
        "dev": dev_split,
        "test_id": test_id_split,
        "test_ood_motif": test_ood_split,
        "eval_replay": eval_replay_split,
    }
    ep_sets = {k: {it["episode_id"] for it in v} for k, v in splits.items()}
    pr_sets = {k: {it["prompt_sha256"] for it in v} for k, v in splits.items()}
    names = list(splits.keys())
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            a, b = names[i], names[j]
            ep_ov = ep_sets[a] & ep_sets[b]
            pr_ov = pr_sets[a] & pr_sets[b]
            assert not ep_ov, f"EPISODE LEAK {a} vs {b}: {list(ep_ov)[:3]}"
            assert not pr_ov, f"PROMPT LEAK {a} vs {b}: {len(pr_ov)}"
    assert all(not it["is_ood_motif"] for it in train_pool), "OOD motif leaked into train_pool!"
    assert all(it["is_ood_motif"] for it in test_ood_split), "Non-OOD item in test_ood_motif!"
    assert all(it["is_replay"] for it in eval_replay_split), "Non-replay item in eval_replay!"

    out_dir.mkdir(parents=True, exist_ok=True)
    split_summary: dict[str, Any] = {}
    for k, v in splits.items():
        p = out_dir / f"{k}.jsonl"
        with p.open("w", encoding="utf-8", newline="\n") as f:
            for it in v:
                # Drop redundant large fields to keep files lean
                rec = {kk: vv for kk, vv in it.items() if kk not in ("user_text", "system_text")}
                f.write(json.dumps(rec, sort_keys=True, ensure_ascii=False) + "\n")
        comp_sum = sum(it["completion_tokens"] for it in v)
        rep_sum = sum(it["completion_tokens"] for it in v if it["is_replay"])
        split_summary[k] = {
            "n_items": len(v),
            "n_episodes": len(ep_sets[k]),
            "n_unique_roots": len({it["root_id"] for it in v}),
            "total_completion_tokens": comp_sum,
            "replay_completion_tokens": rep_sum,
            "max_total_tokens": max((it["total_tokens"] for it in v), default=0),
            "strata_counts": dict(sorted(Counter(it["stratum"] for it in v).items())),
            "game_counts": dict(sorted(Counter(it["game"] for it in v).items())),
            "source_model_counts": dict(sorted(Counter(it["meta"]["source_model"] for it in v).items())),
            "provisional_review_overlap": sum(1 for it in v if it["provisional_review_overlap"]),
            "file_sha256": sha256_file(p),
        }

    manifest = {
        "schema": "ALEPH-RCO-01/data_manifest/v1",
        "source_dataset": "AlephFunk/overnight-games-4way-01-curated",
        "source_sft_sha256": sha256_file(source_sft),
        "tokenizer_repo": "HuggingFaceTB/SmolLM2-135M@93efa2f097d58c2a74874c7e644dbc9b0cee75a2",
        "tokenizer_json_sha256": tok_sha,
        "eos_token_id": eos_id,
        "max_seq_len": max_seq_len,
        "seed": seed,
        "raw_rows_scanned": raw_count,
        "clean_rows_before_split": {g: len(v) for g, v in sorted(clean_by_game.items())},
        "rejection_counts": dict(sorted(rejects.items())),
        "rejection_counts_by_model": dict(sorted(rejects_by_model.items())),
        "cross_split_episode_overlap": 0,
        "cross_split_prompt_overlap": 0,
        "ood_motifs_in_train_pool": 0,
        "provisional_annotation_note": (
            "annotation_bench (game-agent-annotation.v1) labels are PROVISIONAL automated reviews "
            "(training_release_authorized=false); NOT used in filtering, value scoring, or selection."
        ),
        "splits": split_summary,
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    return manifest


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--source-sft", type=Path, default=DEFAULT_SOURCE_SFT)
    ap.add_argument("--review-map", type=Path, default=DEFAULT_REVIEW_MAP)
    ap.add_argument("--tok-dir", type=Path, default=DEFAULT_TOK_DIR)
    ap.add_argument("--out-dir", type=Path, default=Path(__file__).resolve().parents[1] / "data")
    ap.add_argument("--max-seq-len", type=int, default=1536)
    ap.add_argument("--seed", type=int, default=20261228)
    args = ap.parse_args()
    m = build_splits(args.source_sft, args.review_map, args.tok_dir, args.out_dir, max_seq_len=args.max_seq_len, seed=args.seed)
    print(json.dumps(m["splits"], indent=2))
    print("rejects:", m["rejection_counts_by_model"])
