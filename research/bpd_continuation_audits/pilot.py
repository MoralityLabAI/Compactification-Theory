"""Exhaustive CPU pilot on the BPD five-state task after merging p and r.

No input reread, visit clock or skip inputs. The only state passed between
visits is a packed integer. All four labeled contexts share frozen weights.
"""

import hashlib
import json
import struct
from collections import Counter
from itertools import product
from random import Random

SEEDS = tuple(range(8))
WIDTHS = (1, 2, 3, 4)
HIDDEN = 24
MAX_EPOCHS = 256
STEP = (0, 2, 3, 3)  # pr, q, s, t
FULL = tuple(product(range(3), repeat=4))
SAME = tuple((i,) * 4 for i in range(3))


def teacher(state, visits=3):
    trace = []
    for _ in range(visits):
        trace.append(int(state == 3))
        state = STEP[state]
    return tuple(trace)


def reachable(roster):
    frontier = set(roster)
    seen = set()
    while frontier:
        seen.update(frontier)
        frontier = {tuple(STEP[i] for i in row) for row in frontier} - seen
    return seen


def bits(x):
    return tuple((x >> j) & 1 for j in range(4))


def features(w, x):
    a, b, c, d = (2 * bit - 1 for bit in bits(x))
    return (1,) + tuple(max(0, e + p*a + q*b + r*c + s*d) for e,p,q,r,s in w)


def score(w, h):
    return sum(x * y for x, y in zip(w, h, strict=True))


def fit(seed):
    """Frozen dense input, learned threshold heads. All 16 states are training data."""
    rng = Random(seed)
    weights = tuple(tuple(rng.choice((-3, -2, -1, 1, 2, 3)) for _ in range(5))
                    for _ in range(HIDDEN))
    heads = [[0] * (HIDDEN + 1) for _ in range(5)]
    rows = [(features(weights, x), bits(STEP[x % 4]) + (int(x % 4 == 3),))
            for x in range(16)]
    for epoch in range(1, MAX_EPOCHS + 1):
        mistakes = 0
        for h, labels in rows:
            for head, bit in zip(heads, labels, strict=True):
                signed = 2 * bit - 1
                if signed * score(head, h) <= 0:
                    mistakes += 1
                    for j, value in enumerate(h):
                        head[j] += signed * value
        if mistakes == 0:
            break
    return (weights, tuple(map(tuple, heads))), epoch, mistakes


def cell(model, x):
    w, heads = model
    h = features(w, x)
    scores = [score(head, h) for head in heads]
    return sum((s > 0) << j for j, s in enumerate(scores[:4])), int(scores[4] > 0)


def encode(row, width, shared=False):
    if shared and len(set(row)) != 1:
        raise ValueError("shared evaluation requires identical tasks")
    mask = (1 << width) - 1
    return sum((s & mask) << (width * i) for i, s in enumerate(row[:1] if shared else row))


def visit(model, packed, width, shared=False):
    mask = (1 << width) - 1
    new, observed = 0, []
    for i in range(1 if shared else 4):
        state = (packed >> (i * width)) & mask
        nxt, out = cell(model, state)
        new |= (nxt & mask) << (i * width)
        observed.append(out)
    return new, tuple(observed) * (4 if shared else 1)


def rollout(model, packed, width, shared=False, visits=3):
    trace = []
    for _ in range(visits):
        packed, row = visit(model, packed, width, shared)
        trace.append(row)
    return tuple(trace)


def target(row, visits=3):
    return tuple(zip(*(teacher(x, visits) for x in row), strict=True))


def model_bytes(model):
    flat = [value for matrix in model for row in matrix for value in row]
    return struct.pack(f"<{len(flat)}i", *flat)


def evaluate(seed):
    model, epochs, mistakes = fit(seed)
    table = [cell(model, x) for x in range(16)]
    data = model_bytes(model)
    correct = sum(pair == (STEP[x % 4], int(x % 4 == 3)) for x, pair in enumerate(table))
    by_width = {}
    for width in WIDTHS:
        row = {}
        for name, roster, shared in (("full", FULL, False), ("same", SAME, True)):
            hits = sum(rollout(model, encode(xs, width, shared), width, shared) == target(xs)
                       for xs in roster)
            row[name] = {"joint_hits": hits, "trials": len(roster),
                         "live_bits": width * (1 if shared else 4)}
        by_width[str(width)] = row
    return {
        "seed": seed, "epochs": epochs, "last_epoch_updates": mistakes,
        "table_rows_correct": correct, "weights_sha256": hashlib.sha256(data).hexdigest(),
        "int32_bytes": len(data), "nonzero_input_entries": sum(bool(w) for row in model[0] for w in row[1:]),
        "transitions_and_readout": table, "by_width": by_width,
    }


def result():
    return {
        "scope": "fully supervised finite task, logical state bits, synthetic CPU",
        "start_and_closure": {name: [len(roster), len(reachable(roster))]
                              for name, roster in (("full", FULL), ("same", SAME))},
        "histogram_of_required_traces": dict(Counter("".join(map(str, teacher(x % 4)))
                                                     for x in range(16))),
        "seeds": [evaluate(seed) for seed in SEEDS],
    }


if __name__ == "__main__":
    print(json.dumps(result(), sort_keys=True, indent=2))
