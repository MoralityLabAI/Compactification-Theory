#!/usr/bin/env python3
"""Fresh, root-disjoint, band-and-motif-stratified dataset builder for FATE-ANNEAL-01.

Uses brand-new seed band [2_100_000 .. 2_999_999], strictly disjoint from ALL prior
BPD / Gimme / BLC / BAE-02..05 / BAE-CORPUS-01 seed bands and sealed reserves.

Holds out ENTIRE complexity bands AND ENTIRE graph motifs (not merely new wording!):
  1. Multiplication:
       - ID (train/dev/test_id): 1x1, 2x1, 2x2, 3x1 with motifs {no_carry, single_carry, zero_digit}
       - OOD motif:              2x2, 3x1 with motif {carry_chain} (never seen in train!)
       - OOD band:               3x2, 3x3, 4x2 (strictly deeper/wider computation DAGs!)
  2. Einstein logic-grid:
       - ID (train/dev/test_id): 2x2, 2x3, 3x2 with motifs {local_only, adjacent}
       - OOD motif:              3x2, 3x3 with motif {ordered_skip} (left_of/right_of/one_between/two_between!)
       - OOD band:               3x3, 3x4, 4x3 (strictly larger grids!)
  3. Dynamic programming (max non-adjacent subsequence sum):
       - ID (train/dev/test_id): n=3, n=4, n=5 with motifs {all_positive, mixed_standard}
       - OOD motif:              n=4, n=5 with motifs {tie_break, all_nonpos, alternating_sign}
       - OOD band:               n=6, n=7, n=8 (strictly deeper DP chains!)
  4. Stagecraft narrative CSP (STAGECRAFT-01 @a8a3d936):
       - ID (train/dev/test_id): {venetian_clockwork, jacobean_alchemist} at (G=3,W=1,K=3), (G=4,W=1,K=3)
       - OOD motif:              {red_proscenium, automaton_promptbook} at (G=4,W=1,K=3) (unseen topology families!)
       - OOD band:               G=4,W=2,K=3 and G=5,W=2,K=3 (higher Held-Karp primal treewidth W=2 & G=5!)
  5. Replay/retention slice:
       - Benign clearance / redacted / mod-arith items in train_replay & eval_replay.

Zero overlap enforced by:
  - disjoint seed bands (checked against ALL excluded prior bands!)
  - disjoint root_id across splits
  - disjoint canonical input signatures across splits (e.g., sorted (x, y) for mult so commutativity never leaks!)
  - disjoint normalized prompt text across splits
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.tasks import dynamic_programming as dp_mod
from src.tasks import einstein as ein_mod
from src.tasks import multiplication as mult_mod
from src.tasks import replay_retention as rep_mod
from src.tasks import stagecraft_task as sc_mod


EXCLUDED_PRIOR_BANDS: dict[str, tuple[int, int]] = {
    "gimme_train_sft": (50001, 54096),
    "gimme_dev_eval": (61001, 61096),
    "gimme_heldout_lineage": (62001, 62096),
    "gimme_confirm_sealed": (64001, 64128),
    "gimme_ebr01_shared": (81001, 81999),
    "blc23_anchor_band": (230001, 386207),
    "bae02_train": (910001, 910096),
    "bae02_dev": (920001, 920064),
    "bae02_holdout_sealed": (930001, 930064),
    "positron03_04": (940001, 950096),
    "bae03_fresh_confirm": (970001, 970060),
    "bae04_inky": (980001, 980102),
    "bae05_nanbeige": (990001, 990160),
    "bae_corpus_01_all": (1100001, 1189999),
}

SEED_BANDS: dict[str, tuple[int, int]] = {
    "train_mult": (2100001, 2109999),
    "train_dp": (2110001, 2119999),
    "train_einstein": (2120001, 2129999),
    "train_stagecraft": (2130001, 2139999),
    "dev_mult": (2200001, 2209999),
    "dev_dp": (2210001, 2219999),
    "dev_einstein": (2220001, 2229999),
    "dev_stagecraft": (2230001, 2239999),
    "test_id_mult": (2300001, 2309999),
    "test_id_dp": (2310001, 2319999),
    "test_id_einstein": (2320001, 2329999),
    "test_id_stagecraft": (2330001, 2339999),
    "test_ood_motif_mult": (2400001, 2409999),
    "test_ood_motif_dp": (2410001, 2419999),
    "test_ood_motif_einstein": (2420001, 2429999),
    "test_ood_motif_stagecraft": (2430001, 2439999),
    "test_ood_band_mult": (2500001, 2509999),
    "test_ood_band_dp": (2510001, 2519999),
    "test_ood_band_einstein": (2520001, 2529999),
    "test_ood_band_stagecraft": (2530001, 2539999),
    "replay_train": (2900001, 2904999),
    "replay_eval": (2905001, 2909999),
}


def check_seed_bands_disjoint() -> None:
    all_bands = [(f"prior:{k}", v) for k, v in EXCLUDED_PRIOR_BANDS.items()] + [
        (f"new:{k}", v) for k, v in SEED_BANDS.items()
    ]
    for i in range(len(all_bands)):
        n1, (a1, b1) = all_bands[i]
        for j in range(i + 1, len(all_bands)):
            n2, (a2, b2) = all_bands[j]
            if max(a1, a2) <= min(b1, b2):
                raise RuntimeError(f"Seed band overlap detected: {n1}=({a1},{b1}) vs {n2}=({a2},{b2})")


def _norm_text(s: str) -> str:
    return re.sub(r"\s+", " ", s.strip().lower())


def _canonical_input_sig(item: dict[str, Any]) -> str:
    t = item["task"]
    inp = item["inputs"]
    if t == "multiplication":
        x, y = int(inp["x"]), int(inp["y"])
        return f"mult:{min(x, y)}x{max(x, y)}"
    if t == "dynamic_programming":
        return f"dp:{inp['arr']}"
    if t == "einstein":
        # Canonical unordered clue text set
        return f"ein:{inp['n_houses']}x{inp['n_attrs']}:{sorted(str(c) for c in inp['clues'])}"
    if t == "stagecraft":
        return f"sc:{inp['structure_id']}:{inp['G']}:{inp['W']}:{inp['K']}:{inp['target_ambiguity']}:{[(c['scope'], c['allowed_tuples']) for c in inp['constraints']]}"
    return f"rep:{item['root_id']}:{_norm_text(item['prompt'])}"


def _sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def _sha256_file(p: Path) -> str:
    return _sha256_bytes(p.read_bytes())


def evaluate_item(item: dict[str, Any], pred_text: str) -> dict[str, Any]:
    t = item["task"]
    if t == "multiplication":
        return mult_mod.evaluate_prediction(item, pred_text)
    if t == "dynamic_programming":
        return dp_mod.evaluate_prediction(item, pred_text)
    if t == "einstein":
        return ein_mod.evaluate_prediction(item, pred_text)
    if t == "stagecraft":
        return sc_mod.evaluate_prediction(item, pred_text)
    if t == "replay":
        return rep_mod.evaluate_prediction(item, pred_text)
    raise ValueError(f"Unknown task: {t}")


def _attach_token_counts(items: list[dict[str, Any]], tok: Any) -> None:
    if tok is None:
        # Fallback whitespace-subword estimator (only when tokenizer unavailable)
        for it in items:
            it["prompt_tokens"] = max(1, int(len(it["prompt"]) / 3.2))
            it["completion_tokens"] = max(1, int(len(it["completion"]) / 3.2))
            it["total_tokens"] = it["prompt_tokens"] + it["completion_tokens"]
            it["tokenizer_exact"] = False
        return
    for it in items:
        pt = len(tok.encode(it["prompt"], add_special_tokens=True))
        ct = len(tok.encode(it["completion"], add_special_tokens=False)) + 1  # +EOS
        it["prompt_tokens"] = int(pt)
        it["completion_tokens"] = int(ct)
        it["total_tokens"] = int(pt + ct)
        it["tokenizer_exact"] = True


def _sample_unique_mult_roots(
    split: str,
    start_seed: int,
    band_specs: list[tuple[int, int, set[str], int]],
    used_sigs: set[str],
    *,
    pairs: bool,
) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    seed_cur = start_seed
    for dx, dy, motifs, count in band_specs:
        got = 0
        tries = 0
        while got < count:
            tries += 1
            if tries > count * 80:
                raise RuntimeError(f"Mult exhaust: split={split} ({dx},{dy}) motifs={motifs} got={got}/{count}")
            seed_cur += 1
            rng = random.Random(seed_cur)
            try:
                x, y = mult_mod.sample_pair_for_band(rng, dx, dy, allowed_motifs=motifs)
            except RuntimeError:
                continue
            sig = f"mult:{min(x, y)}x{max(x, y)}"
            if sig in used_sigs:
                continue
            used_sigs.add(sig)
            rid = f"mult_{split}_{seed_cur}"
            if pairs:
                pair = mult_mod.make_pair(rid, seed_cur, split, x, y)
                assert all(it["verified"] for it in pair)
                items.extend(pair)
            else:
                it = mult_mod.build_example(rid, seed_cur, split, x, y)
                assert it["verified"]
                items.append(it)
            got += 1
    return items


def _sample_unique_dp_roots(
    split: str,
    start_seed: int,
    band_specs: list[tuple[int, set[str], int]],
    used_sigs: set[str],
    *,
    pairs: bool,
) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    seed_cur = start_seed
    for n, motifs, count in band_specs:
        got = 0
        tries = 0
        while got < count:
            tries += 1
            if tries > count * 120:
                raise RuntimeError(f"DP exhaust: split={split} n={n} motifs={motifs} got={got}/{count}")
            seed_cur += 1
            rng = random.Random(seed_cur)
            try:
                arr = dp_mod.sample_arr_for_band(rng, n, allowed_motifs=motifs)
            except RuntimeError:
                continue
            sig = f"dp:{arr}"
            if sig in used_sigs:
                continue
            used_sigs.add(sig)
            rid = f"dp_{split}_{seed_cur}"
            if pairs:
                pair = dp_mod.make_pair(rid, seed_cur, split, arr)
                assert all(it["verified"] for it in pair)
                items.extend(pair)
            else:
                it = dp_mod.build_example(rid, seed_cur, split, arr)
                assert it["verified"]
                items.append(it)
            got += 1
    return items


def _sample_unique_einstein_roots(
    split: str,
    start_seed: int,
    band_specs: list[tuple[int, int, str, int]],
    used_sigs: set[str],
    *,
    pairs: bool,
) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    seed_cur = start_seed
    for nh, na, motif_mode, count in band_specs:
        got = 0
        tries = 0
        while got < count:
            tries += 1
            if tries > count * 20:
                raise RuntimeError(f"Einstein exhaust: split={split} {nh}x{na} {motif_mode} got={got}/{count}")
            seed_cur += 1
            rng = random.Random(seed_cur)
            try:
                puz = ein_mod.sample_puzzle(rng, nh, na, motif_mode=motif_mode)
            except RuntimeError:
                continue
            sig = f"ein:{nh}x{na}:{sorted(str(c) for c in puz['clues'])}"
            if sig in used_sigs:
                continue
            used_sigs.add(sig)
            rid = f"ein_{split}_{seed_cur}"
            if pairs:
                pair = ein_mod.make_pair(rid, seed_cur, split, puz, rng)
                assert all(it["verified"] for it in pair)
                items.extend(pair)
            else:
                it = ein_mod.build_example(rid, seed_cur, split, puz)
                assert it["verified"]
                items.append(it)
            got += 1
    return items


def _sample_unique_stagecraft_roots(
    keyring: Any,
    split: str,
    start_seed: int,
    band_specs: list[tuple[str, int, int, int, int, str, int]],
    used_sigs: set[str],
    *,
    pairs: bool,
    max_trace_steps: int = 14,
) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    seed_cur = start_seed
    for struct_id, G, T, K, W, amb, count in band_specs:
        got = 0
        tries = 0
        while got < count:
            tries += 1
            if tries > count * 20:
                raise RuntimeError(f"Stagecraft exhaust: {split} {struct_id} G{G}W{W}K{K} {amb} got={got}/{count}")
            seed_cur += 1
            rid = f"sc_{split}_{seed_cur}"
            try:
                pair = sc_mod.sample_stagecraft_item_pair(
                    keyring, rid, seed_cur, split, structure_id=struct_id, G=G, T=T, K=K, W=W,
                    target_ambiguity=amb, max_trace_steps=max_trace_steps,
                )
            except RuntimeError:
                continue
            sig = _canonical_input_sig(pair[0])
            if sig in used_sigs:
                continue
            used_sigs.add(sig)
            if pairs:
                items.extend(pair)
            else:
                items.append(pair[0])
            got += 1
    return items


def _summarize_split(items: list[dict[str, Any]]) -> dict[str, Any]:
    by_task = Counter(it["task"] for it in items)
    by_band = Counter(f"{it['task']}:{it['band']}" for it in items)
    by_motif = Counter(f"{it['task']}:{it['motif']}" for it in items)
    roots = {it["root_id"] for it in items}
    depths = [it["graph_metrics"]["depth"] for it in items]
    widths = [it["graph_metrics"]["topo_width"] for it in items]
    toks = [it["total_tokens"] for it in items]
    comp_toks = [it["completion_tokens"] for it in items]
    return {
        "n_items": len(items),
        "n_roots": len(roots),
        "all_verified": all(bool(it["verified"]) for it in items),
        "by_task": dict(sorted(by_task.items())),
        "by_band": dict(sorted(by_band.items())),
        "by_motif": dict(sorted(by_motif.items())),
        "depth_min_max": [min(depths), max(depths)] if depths else None,
        "width_min_max": [min(widths), max(widths)] if widths else None,
        "total_tokens_min_med_max": (
            [min(toks), sorted(toks)[len(toks) // 2], max(toks)] if toks else None
        ),
        "total_completion_tokens": int(sum(comp_toks)),
        "total_tokens": int(sum(toks)),
    }


def _write_jsonl(path: Path, items: list[dict[str, Any]]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [json.dumps(it, sort_keys=True, ensure_ascii=False) for it in items]
    data = ("\n".join(lines) + "\n").encode("utf-8")
    path.write_bytes(data)
    return _sha256_bytes(data)


def build_all_splits(out_dir: Path, tokenizer_dir: Path | None = None, *, compact_scale: bool = False) -> dict[str, Any]:
    t0 = time.perf_counter()
    check_seed_bands_disjoint()

    tok = None
    tok_info = "heuristic_fallback"
    if tokenizer_dir is not None and tokenizer_dir.is_dir():
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(str(tokenizer_dir), local_files_only=True)
        tok_info = f"local:{tokenizer_dir.name}:vocab={tok.vocab_size}"

    keyring = sc_mod.make_keyring()
    used_sigs: set[str] = set()

    # Scale multiplier: compact_scale=False builds full RTX-3050-tractable research suite
    # Train candidate pool: ~300 verified task roots + 60 replay roots (360 total candidates!)
    # Eval splits: root-disjoint, stratified with rewrite pairs so every eval root yields McNemar/paired CIs!
    splits: dict[str, list[dict[str, Any]]] = {}

    m = 0.5 if compact_scale else 1.0
    def _c(x: int) -> int:
        return max(2, int(round(x * m)))

    # --- TRAIN CANDIDATE POOL (single canonical example per root; NO test leakage!) ---
    train_items: list[dict[str, Any]] = []
    train_items += _sample_unique_mult_roots(
        "train", SEED_BANDS["train_mult"][0],
        [
            (1, 1, {"no_carry", "single_carry"}, _c(12)),
            (2, 1, {"no_carry"}, _c(14)),
            (2, 1, {"single_carry"}, _c(14)),
            (2, 1, {"zero_digit"}, _c(8)),
            (2, 2, {"no_carry"}, _c(12)),
            (2, 2, {"single_carry"}, _c(20)),
            (2, 2, {"zero_digit"}, _c(8)),
            (3, 1, {"no_carry"}, _c(12)),
            (3, 1, {"single_carry"}, _c(12)),
        ],
        used_sigs, pairs=False,
    )
    train_items += _sample_unique_dp_roots(
        "train", SEED_BANDS["train_dp"][0],
        [
            (3, {"all_positive"}, _c(14)),
            (3, {"mixed_standard"}, _c(14)),
            (4, {"all_positive"}, _c(18)),
            (4, {"mixed_standard"}, _c(18)),
            (5, {"all_positive"}, _c(18)),
            (5, {"mixed_standard"}, _c(18)),
        ],
        used_sigs, pairs=False,
    )
    train_items += _sample_unique_einstein_roots(
        "train", SEED_BANDS["train_einstein"][0],
        [
            (2, 2, "local_only", _c(14)),
            (2, 2, "adjacent", _c(14)),
            (2, 3, "local_only", _c(14)),
            (2, 3, "adjacent", _c(14)),
            (3, 2, "local_only", _c(16)),
            (3, 2, "adjacent", _c(16)),
        ],
        used_sigs, pairs=False,
    )
    train_items += _sample_unique_stagecraft_roots(
        keyring, "train", SEED_BANDS["train_stagecraft"][0],
        [
            ("venetian_clockwork", 3, 1, 3, 1, "unique", _c(16)),
            ("venetian_clockwork", 3, 1, 3, 1, "unsat", _c(8)),
            ("venetian_clockwork", 4, 1, 3, 1, "unique", _c(16)),
            ("venetian_clockwork", 4, 1, 3, 1, "unsat", _c(8)),
            ("jacobean_alchemist", 3, 1, 3, 1, "unique", _c(16)),
            ("jacobean_alchemist", 3, 1, 3, 1, "unsat", _c(8)),
            ("jacobean_alchemist", 4, 1, 3, 1, "unique", _c(16)),
            ("jacobean_alchemist", 4, 1, 3, 1, "unsat", _c(8)),
        ],
        used_sigs, pairs=False, max_trace_steps=14,
    )
    train_replay = rep_mod.sample_replay_items("train", SEED_BANDS["replay_train"][0], _c(60))
    train_items += train_replay
    splits["train_pool"] = train_items

    # --- DEV SPLIT (selection validation / sanity only; zero test touch) ---
    dev_items: list[dict[str, Any]] = []
    dev_items += _sample_unique_mult_roots(
        "dev", SEED_BANDS["dev_mult"][0],
        [(2, 2, {"no_carry", "single_carry"}, _c(6)), (3, 1, {"no_carry", "single_carry"}, _c(4))],
        used_sigs, pairs=True,
    )
    dev_items += _sample_unique_dp_roots(
        "dev", SEED_BANDS["dev_dp"][0],
        [(4, {"all_positive", "mixed_standard"}, _c(5)), (5, {"all_positive", "mixed_standard"}, _c(5))],
        used_sigs, pairs=True,
    )
    dev_items += _sample_unique_einstein_roots(
        "dev", SEED_BANDS["dev_einstein"][0],
        [(2, 3, "adjacent", _c(5)), (3, 2, "adjacent", _c(5))],
        used_sigs, pairs=True,
    )
    dev_items += _sample_unique_stagecraft_roots(
        keyring, "dev", SEED_BANDS["dev_stagecraft"][0],
        [("venetian_clockwork", 4, 1, 3, 1, "unique", _c(4)), ("jacobean_alchemist", 4, 1, 3, 1, "unsat", _c(4))],
        used_sigs, pairs=True,
    )
    splits["dev"] = dev_items

    # --- TEST_ID (fresh root-disjoint IN-BAND, IN-MOTIF, WITH REWRITE PAIRS) ---
    test_id: list[dict[str, Any]] = []
    test_id += _sample_unique_mult_roots(
        "test_id", SEED_BANDS["test_id_mult"][0],
        [
            (2, 1, {"single_carry"}, _c(4)),
            (2, 2, {"no_carry"}, _c(4)),
            (2, 2, {"single_carry"}, _c(4)),
            (3, 1, {"single_carry"}, _c(4)),
        ],
        used_sigs, pairs=True,
    )
    test_id += _sample_unique_dp_roots(
        "test_id", SEED_BANDS["test_id_dp"][0],
        [
            (3, {"mixed_standard"}, _c(4)),
            (4, {"all_positive", "mixed_standard"}, _c(6)),
            (5, {"all_positive", "mixed_standard"}, _c(6)),
        ],
        used_sigs, pairs=True,
    )
    test_id += _sample_unique_einstein_roots(
        "test_id", SEED_BANDS["test_id_einstein"][0],
        [
            (2, 2, "adjacent", _c(4)),
            (2, 3, "adjacent", _c(6)),
            (3, 2, "adjacent", _c(6)),
        ],
        used_sigs, pairs=True,
    )
    test_id += _sample_unique_stagecraft_roots(
        keyring, "test_id", SEED_BANDS["test_id_stagecraft"][0],
        [
            ("venetian_clockwork", 3, 1, 3, 1, "unique", _c(4)),
            ("venetian_clockwork", 4, 1, 3, 1, "unique", _c(4)),
            ("jacobean_alchemist", 4, 1, 3, 1, "unique", _c(4)),
            ("jacobean_alchemist", 4, 1, 3, 1, "unsat", _c(4)),
        ],
        used_sigs, pairs=True,
    )
    splits["test_id"] = test_id

    # --- TEST_OOD_MOTIF (HELD-OUT GRAPH/REASONING MOTIFS, never seen in train!) ---
    test_ood_motif: list[dict[str, Any]] = []
    test_ood_motif += _sample_unique_mult_roots(
        "test_ood_motif", SEED_BANDS["test_ood_motif_mult"][0],
        [
            (3, 1, {"carry_chain"}, _c(16)),
        ],
        used_sigs, pairs=True,
    )
    test_ood_motif += _sample_unique_dp_roots(
        "test_ood_motif", SEED_BANDS["test_ood_motif_dp"][0],
        [
            (4, {"tie_break"}, _c(6)),
            (5, {"tie_break"}, _c(6)),
            (4, {"all_nonpos"}, _c(4)),
            (5, {"alternating_sign"}, _c(4)),
        ],
        used_sigs, pairs=True,
    )
    test_ood_motif += _sample_unique_einstein_roots(
        "test_ood_motif", SEED_BANDS["test_ood_motif_einstein"][0],
        [
            (3, 2, "ordered_skip", _c(10)),
            (3, 3, "ordered_skip", _c(6)),
        ],
        used_sigs, pairs=True,
    )
    test_ood_motif += _sample_unique_stagecraft_roots(
        keyring, "test_ood_motif", SEED_BANDS["test_ood_motif_stagecraft"][0],
        [
            ("red_proscenium", 4, 1, 3, 1, "unique", _c(6)),
            ("red_proscenium", 4, 1, 3, 1, "unsat", _c(2)),
            ("automaton_promptbook", 4, 1, 3, 1, "unique", _c(6)),
            ("automaton_promptbook", 4, 1, 3, 1, "unsat", _c(2)),
        ],
        used_sigs, pairs=True,
    )
    splits["test_ood_motif"] = test_ood_motif

    # --- TEST_OOD_BAND (ENTIRE HELD-OUT COMPLEXITY BANDS: deeper/wider/higher treewidth!) ---
    test_ood_band: list[dict[str, Any]] = []
    test_ood_band += _sample_unique_mult_roots(
        "test_ood_band", SEED_BANDS["test_ood_band_mult"][0],
        [
            (3, 2, None, _c(8)),
            (3, 3, None, _c(4)),
            (4, 2, None, _c(4)),
        ],
        used_sigs, pairs=True,
    )
    test_ood_band += _sample_unique_dp_roots(
        "test_ood_band", SEED_BANDS["test_ood_band_dp"][0],
        [
            (6, None, _c(6)),
            (7, None, _c(6)),
            (8, None, _c(4)),
        ],
        used_sigs, pairs=True,
    )
    test_ood_band += _sample_unique_einstein_roots(
        "test_ood_band", SEED_BANDS["test_ood_band_einstein"][0],
        [
            (3, 3, "adjacent", _c(6)),
            (3, 3, "ordered_skip", _c(4)),
            (4, 2, "adjacent", _c(4)),
        ],
        used_sigs, pairs=True,
    )
    test_ood_band += _sample_unique_stagecraft_roots(
        keyring, "test_ood_band", SEED_BANDS["test_ood_band_stagecraft"][0],
        [
            ("venetian_clockwork", 4, 1, 3, 2, "unique", _c(4)),
            ("jacobean_alchemist", 4, 1, 3, 2, "unsat", _c(4)),
            ("red_proscenium", 4, 1, 3, 2, "unique", _c(4)),
            ("automaton_promptbook", 5, 1, 3, 2, "unique", _c(4)),
        ],
        used_sigs, pairs=True, max_trace_steps=20,
    )
    splits["test_ood_band"] = test_ood_band

    # --- REPLAY EVAL (retention measurement) ---
    splits["eval_replay"] = rep_mod.sample_replay_items("eval", SEED_BANDS["replay_eval"][0], _c(24))

    # --- Token counting & strict zero-leak verification ---
    seen_roots_by_split: dict[str, set[str]] = {}
    seen_prompts_by_split: dict[str, set[str]] = {}
    seen_sigs_by_split: dict[str, set[str]] = {}
    for sname, items in splits.items():
        _attach_token_counts(items, tok)
        seen_roots_by_split[sname] = {it["root_id"] for it in items}
        seen_prompts_by_split[sname] = {_norm_text(it["prompt"]) for it in items}
        seen_sigs_by_split[sname] = {_canonical_input_sig(it) for it in items}

    split_names = list(splits.keys())
    for i in range(len(split_names)):
        for j in range(i + 1, len(split_names)):
            a, b = split_names[i], split_names[j]
            ro = seen_roots_by_split[a] & seen_roots_by_split[b]
            po = seen_prompts_by_split[a] & seen_prompts_by_split[b]
            so = seen_sigs_by_split[a] & seen_sigs_by_split[b]
            if ro or po or so:
                raise RuntimeError(f"Leak between {a} and {b}: roots={len(ro)} prompts={len(po)} sigs={len(so)}")

    # Double-check motif holdout invariants!
    train_mult_motifs = {it["motif"] for it in splits["train_pool"] if it["task"] == "multiplication"}
    assert "carry_chain" not in train_mult_motifs, f"Leaked carry_chain into train: {train_mult_motifs}"
    train_dp_motifs = {it["motif"] for it in splits["train_pool"] if it["task"] == "dynamic_programming"}
    assert not ({"tie_break", "all_nonpos", "alternating_sign"} & train_dp_motifs), f"Leaked DP motif: {train_dp_motifs}"
    train_ein_motifs = {it["motif"] for it in splits["train_pool"] if it["task"] == "einstein"}
    assert "ordered_skip" not in train_ein_motifs, f"Leaked ordered_skip into train: {train_ein_motifs}"
    train_sc_motifs = {it["motif"] for it in splits["train_pool"] if it["task"] == "stagecraft"}
    assert not ({"pivot_star_alibi_web", "bipartite_cuesync_hypergraph"} & train_sc_motifs), f"Leaked SC motif: {train_sc_motifs}"

    # Verify 100% oracle/self-parse pass rate on gold scratchpads
    for sname, items in splits.items():
        for it in items:
            if not it["verified"]:
                raise RuntimeError(f"Unverified gold item {it['item_id']} in {sname}")

    # Persist JSONL + SHA-256 manifest
    out_dir.mkdir(parents=True, exist_ok=True)
    file_hashes: dict[str, str] = {}
    summaries: dict[str, Any] = {}
    for sname, items in splits.items():
        p = out_dir / f"{sname}.jsonl"
        file_hashes[p.name] = _write_jsonl(p, items)
        summaries[sname] = _summarize_split(items)

    # Also compute dataset-level SHA-256 for train_pool vs all test splits (selection-isolation witness!)
    manifest = {
        "schema": "FATE-ANNEAL-01/data_manifest/v1",
        "tokenizer_info": tok_info,
        "compact_scale": compact_scale,
        "generation_seconds": round(time.perf_counter() - t0, 3),
        "excluded_prior_bands": EXCLUDED_PRIOR_BANDS,
        "seed_bands": SEED_BANDS,
        "pins": {
            "faith_and_fate_commit": "1e90edb54b4ed0fa150259a72c994b0fee90d388",
            "stagecraft_commit": sc_mod.STAGE_PIN_COMMIT,
            "stagecraft_repo": "MoralityLabAI/GPTStoryworld",
        },
        "holdout_invariants_verified": {
            "zero_seed_band_overlap_with_prior": True,
            "zero_cross_split_root_overlap": True,
            "zero_cross_split_prompt_overlap": True,
            "zero_cross_split_canonical_input_overlap": True,
            "mult_heldout_motif": ["carry_chain"],
            "mult_heldout_bands": ["3x2", "3x3", "4x2"],
            "dp_heldout_motifs": ["tie_break", "all_nonpos", "alternating_sign"],
            "dp_heldout_bands": ["n=6", "n=7", "n=8"],
            "einstein_heldout_motif": ["ordered_skip"],
            "einstein_heldout_bands": ["3x3", "4x2"],
            "stagecraft_heldout_motifs": ["pivot_star_alibi_web", "bipartite_cuesync_hypergraph"],
            "stagecraft_heldout_bands": ["G4_W2_K3", "G5_W2_K3"],
        },
        "upstream_bugs_fixed": [
            "faith-and-fate@1e90edb5 multiplication/graph_error_analysis.py:91 exp_add summed node value instead of parent values",
            "faith-and-fate@1e90edb5 dynamic_programming/graph_error_analysis.py:157 compute_depth_graph used len(str(x)) instead of len(x)",
            "faith-and-fate@1e90edb5 compute_width computed max BFS distance instead of antichain topological width (we report both)",
        ],
        "split_files_sha256": file_hashes,
        "splits": summaries,
    }
    man_path = out_dir / "manifest.json"
    man_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    return manifest


def load_split(data_dir: Path, split_name: str) -> list[dict[str, Any]]:
    p = data_dir / f"{split_name}.jsonl"
    return [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, default=ROOT / "data")
    ap.add_argument("--tokenizer-dir", type=Path, default=None)
    ap.add_argument("--compact-scale", action="store_true")
    args = ap.parse_args()
    tok_dir = args.tokenizer_dir if args.tokenizer_dir.is_dir() else None
    man = build_all_splits(args.out_dir, tok_dir, compact_scale=args.compact_scale)
    print(json.dumps({k: v["n_items"] for k, v in man["splits"].items()}, indent=2))
    print(f"Total gen time: {man['generation_seconds']}s, manifest -> {args.out_dir / 'manifest.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
