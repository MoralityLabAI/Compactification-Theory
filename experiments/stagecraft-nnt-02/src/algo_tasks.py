"""Length-generalization algorithmic benchmarks matching Hamdi & Sasano (2612.nnt):
  1. Binary addition (LSB-first A + B = S, exact whole-sequence match):
       - Input at position i: [a_i, b_i, is_msb_pad, is_lsb] (4 dims, no absolute pos!)
       - Relative-offset attention bias clamped to [-MAX_REL, +MAX_REL] (pure translation equivariance).
       - Train L in {4..8}, test_id L in {4..8}, test_ood_length L in {12, 16, 20} (output has L+1 bits).
  2. Base-4 stable/value sorting (length-equivariant fixed-alphabet sort, exact whole-sequence match):
       - Input at position i: one-hot of x_i in {0,1,2,3} + [is_first, is_last] (6 dims, no absolute pos!).
       - Target at position i: sorted[i] in {0,1,2,3} — requires global counting + exact index comparison!
       - Train L in {6..12}, test_id L in {6..12}, test_ood_length L in {16, 24, 32, 48}.
"""
from __future__ import annotations

import random
from typing import Any

import numpy as np

MAX_REL = 16
NUM_REL_BIAS = 2 * MAX_REL + 2  # 0..32 mapped from clip(j-i, -16, 16) + 16, plus 33=pad


def build_rel_bias_matrix(seq_len: int) -> np.ndarray:
    idx = np.arange(seq_len, dtype=np.int64)
    diff = np.clip(idx[None, :] - idx[:, None], -MAX_REL, MAX_REL) + MAX_REL
    return diff


def make_addition_split(
    *,
    n: int,
    lengths: tuple[int, ...],
    seed: int,
) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    items: list[dict[str, Any]] = []
    for idx in range(n):
        nbits = lengths[idx % len(lengths)]
        a = rng.getrandbits(nbits)
        b = rng.getrandbits(nbits)
        s = a + b
        seq_len = nbits + 1  # extra MSB slot for final carry
        x = np.zeros((seq_len, 4), dtype=np.float32)
        tgt = np.zeros(seq_len, dtype=np.int64)
        for i in range(seq_len):
            ai = (a >> i) & 1
            bi = (b >> i) & 1
            si = (s >> i) & 1
            x[i, 0] = float(ai)
            x[i, 1] = float(bi)
            x[i, 2] = 1.0 if i == nbits else 0.0
            x[i, 3] = 1.0 if i == 0 else 0.0
            tgt[i] = si
        items.append({
            "id": f"add_{seed}_{idx}",
            "length": seq_len,
            "nbits": nbits,
            "x": x,
            "target": tgt,
        })
    return items


def make_sorting_split(
    *,
    n: int,
    lengths: tuple[int, ...],
    seed: int,
    alphabet: int = 4,
) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    items: list[dict[str, Any]] = []
    for idx in range(n):
        seq_len = lengths[idx % len(lengths)]
        vals = [rng.randrange(alphabet) for _ in range(seq_len)]
        svals = sorted(vals)
        x = np.zeros((seq_len, alphabet + 2), dtype=np.float32)
        for i, v in enumerate(vals):
            x[i, v] = 1.0
            if i == 0:
                x[i, alphabet] = 1.0
            if i == seq_len - 1:
                x[i, alphabet + 1] = 1.0
        items.append({
            "id": f"sort_{seed}_{idx}",
            "length": seq_len,
            "x": x,
            "target": np.asarray(svals, dtype=np.int64),
        })
    return items


def build_algo_splits(task: str, *, n_train: int = 2048, n_id: int = 256, n_ood: int = 256) -> dict[str, Any]:
    if task == "addition":
        return {
            "in_dim": 4,
            "out_classes": 2,
            "num_bias_types": NUM_REL_BIAS,
            "train": make_addition_split(n=n_train, lengths=(4, 5, 6, 7, 8), seed=6_000_000),
            "test_id": make_addition_split(n=n_id, lengths=(4, 5, 6, 7, 8), seed=6_100_000),
            "test_ood_length": make_addition_split(n=n_ood, lengths=(12, 16, 20), seed=6_200_000),
        }
    if task == "sorting":
        return {
            "in_dim": 6,
            "out_classes": 4,
            "num_bias_types": NUM_REL_BIAS,
            "train": make_sorting_split(n=n_train, lengths=(6, 8, 10, 12), seed=6_300_000),
            "test_id": make_sorting_split(n=n_id, lengths=(6, 8, 10, 12), seed=6_400_000),
            "test_ood_length": make_sorting_split(n=n_ood, lengths=(16, 24, 32, 48), seed=6_500_000),
        }
    raise ValueError(f"Unknown task: {task!r}")


def collate_algo(items: list[dict[str, Any]], in_dim: int) -> dict[str, Any]:
    bsz = len(items)
    max_l = max(it["length"] for it in items)
    x = np.zeros((bsz, max_l, in_dim), dtype=np.float32)
    bias = np.full((bsz, max_l, max_l), NUM_REL_BIAS - 1, dtype=np.int64)
    vmask = np.zeros((bsz, max_l), dtype=np.bool_)
    tgt = np.full((bsz, max_l), -100, dtype=np.int64)
    rel = build_rel_bias_matrix(max_l)
    for bi, it in enumerate(items):
        L = it["length"]
        x[bi, :L] = it["x"]
        bias[bi, :L, :L] = rel[:L, :L]
        vmask[bi, :L] = True
        tgt[bi, :L] = it["target"]
    return {"x": x, "bias_type": bias, "valid_mask": vmask, "targets": tgt, "items": items}
