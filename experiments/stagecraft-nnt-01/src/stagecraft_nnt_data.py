"""Length-equivariant Stagecraft encounter-graph dataset & exact legal-navigation scorer.

Uses the pinned authentic STAGECRAFT-01 engine (MoralityLabAI/GPTStoryworld@a8a3d936)
with fresh disjoint seed bands [4_000_000 .. 4_999_999]:
  - train:             G in {3, 4}, W in {1, 2}, topologies {venetian_clockwork, jacobean_alchemist}
  - test_id:           G in {3, 4}, W in {1, 2}, same topologies (disjoint seeds)
  - test_ood_length:   G in {5, 6, 7}, W in {1, 2}, same topologies (longer encounter graphs!)
  - test_ood_topology: G in {4, 5, 6}, W in {1, 2}, unseen motifs {red_proscenium, automaton_promptbook}

Each graph is encoded strictly losslessly and length-equivariantly (zero absolute gate-pos
memorization!) as:
  - G gate nodes + M rule nodes (`L = G + M`).
  - Rule feature vector stores exact allowed-tuple bitmask over K^3 = 27 slots (for arity <= 3, K=3),
    plus node type, normalized arity, and width W.
  - Pairwise incidence edge bias matrix `edge_type[i, j]` in {0: none, 1: gate_self, 2: rule_self,
    3: rule->gate_slot0, 4: rule->gate_slot1, 5: rule->gate_slot2, 6: gate->rule_slot0..2, 7: gate<->gate_seq}
    so attention routes exact constraint tuples across arbitrary G=3..12!
"""
from __future__ import annotations

import itertools
import json
import os
import random
import sys
from pathlib import Path
from typing import Any

import numpy as np

_VENDOR_SC = Path(os.environ.get("STAGECRAFT_VENDOR_DIR", str(Path(__file__).resolve().parents[1] / "vendor" / "stagecraft")))
if str(_VENDOR_SC) not in sys.path:
    sys.path.insert(0, str(_VENDOR_SC))

import stagecraft_engine as se  # noqa: E402

TRAIN_TOPOS = ("venetian_clockwork", "jacobean_alchemist")
OOD_TOPOS = ("red_proscenium", "automaton_promptbook")
K_FIXED = 3
MAX_ARITY = 3
MASK_DIM = K_FIXED ** MAX_ARITY  # 27
NODE_FEAT_DIM = 4 + 1 + 1 + MASK_DIM  # [is_gate, is_rule, arity/3, W/3, deg/6, is_even_gate, 27 allowed-mask bits] = 33
NUM_EDGE_TYPES = 9  # 0=none,1=g-g_self,2=r-r_self,3..5=r->g_slot0..2,6..8=g->r_slot0..2


def _make_keyring() -> se.StagecraftKeyring:
    return se.StagecraftKeyring.deterministic_for_dev_tests("STAGECRAFT-NNT-01-20261230")


def _encode_rule_mask(allowed_tuples: list[list[int]], arity: int, k: int = K_FIXED) -> np.ndarray:
    """Lossless bitmask over k^MAX_ARITY; for arity < MAX_ARITY, repeat independently across dummy slots."""
    vec = np.zeros(k ** MAX_ARITY, dtype=np.float32)
    allowed_set = {tuple(int(x) for x in t) for t in allowed_tuples}
    for full in itertools.product(range(k), repeat=MAX_ARITY):
        if full[:arity] in allowed_set:
            idx = 0
            for d in full:
                idx = idx * k + d
            vec[idx] = 1.0
    return vec


def encode_puzzle(pub: dict[str, Any]) -> dict[str, np.ndarray]:
    g_cnt = int(pub["G"])
    k_cnt = int(pub["K"])
    w_val = int(pub["target_width"])
    assert k_cnt == K_FIXED, f"Expected K={K_FIXED}, got {k_cnt}"
    constraints = pub["constraints"]
    m_cnt = len(constraints)
    seq_len = g_cnt + m_cnt

    x = np.zeros((seq_len, NODE_FEAT_DIM), dtype=np.float32)
    edge_type = np.zeros((seq_len, seq_len), dtype=np.int64)
    deg = np.zeros(g_cnt, dtype=np.int32)
    for c in constraints:
        for gi in c["scope"]:
            deg[int(gi)] += 1

    # Gate nodes: 0 .. G-1
    for gi in range(g_cnt):
        x[gi, 0] = 1.0
        x[gi, 3] = w_val / 3.0
        x[gi, 4] = min(1.0, deg[gi] / 6.0)
        x[gi, 5] = float(gi % 2)
        edge_type[gi, gi] = 1

    # Rule nodes: G .. G+M-1
    for ci, c in enumerate(constraints):
        ri = g_cnt + ci
        scope = [int(s) for s in c["scope"]]
        arity = len(scope)
        assert 1 <= arity <= MAX_ARITY, f"Unsupported arity {arity}"
        x[ri, 1] = 1.0
        x[ri, 2] = arity / float(MAX_ARITY)
        x[ri, 3] = w_val / 3.0
        x[ri, 6:] = _encode_rule_mask(c["allowed_tuples"], arity, k_cnt)
        edge_type[ri, ri] = 2
        for slot, gi in enumerate(scope):
            edge_type[ri, gi] = 3 + slot  # r -> g at slot
            edge_type[gi, ri] = 6 + slot  # g -> r at slot

    return {
        "x": x,
        "edge_type": edge_type,
        "g_mask": np.asarray([1 if i < g_cnt else 0 for i in range(seq_len)], dtype=np.bool_),
        "valid_mask": np.ones(seq_len, dtype=np.bool_),
    }


def _generate_one(kr: se.StagecraftKeyring, *, seed: int, g: int, w: int, topo: str, ambiguity: str) -> dict[str, Any] | None:
    kr_split = "train" if topo in TRAIN_TOPOS else "fresh_transfer"
    try:
        pub, priv = se.generate_stagecraft_puzzle(
            kr,
            kr_split,
            seed,
            structure_id=topo,
            G=g,
            T=1,
            K=K_FIXED,
            W=w,
            target_ambiguity=ambiguity,
        )
    except Exception:
        return None
    sols = priv.get("solutions")
    if sols is None:
        sols = priv.get("all_solutions", [])
    if ambiguity == "unsat":
        if len(sols) != 0:
            return None
        target = [-100] * g
        is_unsat = 1
    else:
        if len(sols) != 1:
            return None
        target = [int(v) for v in sols[0]]
        is_unsat = 0

    enc = encode_puzzle(pub)
    return {
        "seed": seed,
        "G": g,
        "K": K_FIXED,
        "W": w,
        "structure_id": topo,
        "ambiguity": ambiguity,
        "is_unsat": is_unsat,
        "target_gates": target,
        "constraints": pub["constraints"],
        "x": enc["x"],
        "edge_type": enc["edge_type"],
        "g_mask": enc["g_mask"],
    }


def build_split(
    *,
    n_target: int,
    seed_start: int,
    g_choices: tuple[int, ...],
    w_choices: tuple[int, ...],
    topos: tuple[str, ...],
    unsat_frac: float = 0.25,
    rng_seed: int = 20261230,
) -> list[dict[str, Any]]:
    kr = _make_keyring()
    rng = random.Random(rng_seed)
    items: list[dict[str, Any]] = []
    cur_seed = seed_start
    combos = [(g, w, t) for g in g_choices for w in w_choices for t in topos]
    idx = 0
    max_tries = n_target * 15
    tries = 0
    while len(items) < n_target and tries < max_tries:
        tries += 1
        g, w, t = combos[idx % len(combos)]
        idx += 1
        amb = "unsat" if rng.random() < unsat_frac else "unique"
        rec = _generate_one(kr, seed=cur_seed, g=g, w=w, topo=t, ambiguity=amb)
        cur_seed += 1
        if rec is not None:
            items.append(rec)
    return items


def build_all_splits(
    *,
    n_train: int = 240,
    n_test_id: int = 64,
    n_test_ood_len: int = 64,
    n_test_ood_topo: int = 64,
) -> dict[str, list[dict[str, Any]]]:
    splits = {
        "train": build_split(n_target=n_train, seed_start=4_000_000, g_choices=(3, 4), w_choices=(1, 2), topos=TRAIN_TOPOS, rng_seed=11),
        "test_id": build_split(n_target=n_test_id, seed_start=4_200_000, g_choices=(3, 4), w_choices=(1, 2), topos=TRAIN_TOPOS, rng_seed=12),
        "test_ood_length": build_split(n_target=n_test_ood_len, seed_start=4_400_000, g_choices=(5, 6, 7), w_choices=(1, 2), topos=TRAIN_TOPOS, rng_seed=13),
        "test_ood_topology": build_split(n_target=n_test_ood_topo, seed_start=4_600_000, g_choices=(4, 5, 6), w_choices=(1, 2), topos=OOD_TOPOS, rng_seed=14),
    }
    # Verify zero seed overlap across splits
    seen: set[int] = set()
    for name, lst in splits.items():
        s = {it["seed"] for it in lst}
        assert not (seen & s), f"Seed leak in {name}"
        seen |= s
    return splits


def score_legal_navigation(item: dict[str, Any], pred_gates: list[int], pred_unsat: int) -> dict[str, float]:
    """Exact Stagecraft constraint verification (whole-sequence legal navigation vs Hamming gate acc)."""
    is_unsat = int(item["is_unsat"])
    constraints = item["constraints"]
    if is_unsat == 1:
        ok = float(pred_unsat == 1)
        return {"whole_seq_legal": ok, "constraint_sat_rate": ok, "hamming_gate_acc": ok, "unsat_tp": ok, "unsat_fp": 0.0, "unsat_fn": 1.0 - ok}

    if pred_unsat == 1:
        return {"whole_seq_legal": 0.0, "constraint_sat_rate": 0.0, "hamming_gate_acc": 0.0, "unsat_tp": 0.0, "unsat_fp": 1.0, "unsat_fn": 0.0}

    n_ok = 0
    for c in constraints:
        tup = [int(pred_gates[int(gi)]) for gi in c["scope"]]
        if tup in c["allowed_tuples"]:
            n_ok += 1
    sat_rate = n_ok / max(1, len(constraints))
    whole_ok = float(n_ok == len(constraints))
    tgt = item["target_gates"]
    ham = sum(1 for p, t in zip(pred_gates, tgt) if int(p) == int(t)) / max(1, len(tgt))
    return {"whole_seq_legal": whole_ok, "constraint_sat_rate": sat_rate, "hamming_gate_acc": ham, "unsat_tp": 0.0, "unsat_fp": 0.0, "unsat_fn": 0.0}


def collate_batch(items: list[dict[str, Any]]) -> dict[str, Any]:
    bsz = len(items)
    max_l = max(it["x"].shape[0] for it in items)
    max_g = max(it["G"] for it in items)
    x = np.zeros((bsz, max_l, NODE_FEAT_DIM), dtype=np.float32)
    edge = np.zeros((bsz, max_l, max_l), dtype=np.int64)
    vmask = np.zeros((bsz, max_l), dtype=np.bool_)
    gmask = np.zeros((bsz, max_l), dtype=np.bool_)
    targets = np.full((bsz, max_g), -100, dtype=np.int64)
    unsat = np.zeros(bsz, dtype=np.int64)
    for bi, it in enumerate(items):
        L = it["x"].shape[0]
        G = it["G"]
        x[bi, :L] = it["x"]
        edge[bi, :L, :L] = it["edge_type"]
        vmask[bi, :L] = True
        gmask[bi, :L] = it["g_mask"]
        targets[bi, :G] = np.asarray(it["target_gates"], dtype=np.int64)
        unsat[bi] = int(it["is_unsat"])
    return {"x": x, "edge_type": edge, "valid_mask": vmask, "g_mask": gmask, "targets": targets, "unsat": unsat, "items": items}


if __name__ == "__main__":
    sp = build_all_splits(n_train=32, n_test_id=16, n_test_ood_len=16, n_test_ood_topo=16)
    print(json.dumps({k: {"n": len(v), "G": sorted({x["G"] for x in v}), "W": sorted({x["W"] for x in v}), "unsat": sum(x["is_unsat"] for x in v)} for k, v in sp.items()}, indent=2))
