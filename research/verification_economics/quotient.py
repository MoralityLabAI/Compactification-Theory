"""Exact continuation and forgotten-routing witness, no third-party dependencies."""
from collections import Counter
from fractions import Fraction as F
from itertools import product
from pathlib import Path
import hashlib
import json


ROWS = tuple((f, z, x, z if f == 0 else x, z if f == 1 else x)
             for f, z, x in product(range(2), repeat=3))


def law(rows, columns):
    counts = Counter(tuple(row[j] for j in columns) for row in rows)
    return tuple(sorted((outcome, F(n, len(rows))) for outcome, n in counts.items()))


def signature(rows, budget):
    # After a flag has been acquired, only A and B remain; each costs 2.
    # For budgets <= 3, at most one of these probes is feasible.
    return (law(rows, (1,)),) + (tuple(law(rows, (j, 1)) for j in (3, 4)) if budget >= 2 else ())


def accuracy(rows, probe):
    if probe is None:
        return F(max(Counter(row[1] for row in rows).values()), len(rows))
    cells = {}
    for row in rows:
        cells.setdefault(row[probe], []).append(row[1])
    return F(sum(max(Counter(ys).values()) for ys in cells.values()), len(rows))


def receipt():
    fibers = [tuple(row for row in ROWS if row[0] == f) for f in range(2)]
    assert law(fibers[0], (1,)) == law(fibers[1], (1,))
    counts = [len({signature(rows, b) for rows in fibers}) for b in range(4)]
    assert counts == [1, 1, 2, 2]
    menus = (None, 3, 4)
    retained = sum(max(accuracy(rows, p) for p in menus) for rows in fibers) / 2
    # A posterior-only policy cannot use f to choose a probe, or to decode its output.
    erased = max(accuracy(ROWS, p) for p in menus)
    # Stronger control: even if the terminal decoder receives f for free, the same
    # acquisition choice independent of f has accuracy at most 3/4.
    erased_choice_only = max(sum(accuracy(rows, p) for rows in fibers)/2 for p in menus)
    assert retained == 1 and erased == erased_choice_only == F(3,4)
    assert retained - erased == F(1,4)
    return dict(evidence='finite static routing witness; logical costs only',
                source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                continuation_classes=counts, budgets=list(range(4)),
                retained=str(retained), erased=str(erased),
                erased_choice_only=str(erased_choice_only), regret=str(retained-erased))


if __name__ == '__main__':
    print(json.dumps(receipt(), indent=2, sort_keys=True))
