"""Exact checks for two finite exercises. No live system or model is involved."""

import json
from collections import Counter, defaultdict
from fractions import Fraction
from itertools import combinations, product
from typing import NamedTuple

# MoralityLabAI/BPD v2/tests/test_finite.py, delayed_system().
NEXT = dict(zip("pqrst", "rsrtt", strict=True))
READ = {s: int(s == "t") for s in NEXT}


def bits(count):
    if count < 1:
        raise ValueError("expected a positive number of cases")
    return (count - 1).bit_length()


def trace(state, horizon):
    if horizon < 0:
        raise ValueError("negative horizon")
    result = [READ[state]]
    for _ in range(horizon):
        state = NEXT[state]
        result.append(READ[state])
    return tuple(result)


def blocks(horizon):
    classes = defaultdict(list)
    for state in NEXT:
        classes[trace(state, horizon)].append(state)
    return tuple(tuple(group) for group in classes.values())


def counts(horizon, observed=0):
    """Joint counts of visible trace and target trace for one copy of each state."""
    if not 0 <= observed <= horizon:
        raise ValueError("expected 0 <= observed <= horizon")
    rows = defaultdict(Counter)
    for state in NEXT:
        rows[trace(state, observed)][trace(state, horizon)] += 1
    return rows


def success(rows, width):
    if width < 0:
        raise ValueError("negative width")
    hits = sum(
        sum(sorted(row.values(), reverse=True)[: 2**width]) for row in rows.values()
    )
    return Fraction(hits, sum(row.total() for row in rows.values()))


def one_worker(horizon, observed):
    rows = counts(horizon, observed)
    worst = max(map(len, rows.values()))
    return {
        "target": horizon,
        "observed_through": observed,
        "groups": ["".join(group) for group in blocks(horizon)],
        "largest_conditional_count": worst,
        "extra_bits": bits(worst),
        "success_at_0_1_2_bits": [str(success(rows, b)) for b in range(3)],
    }


def panels():
    # The three labels stand for the three distinct futures at current zero.
    labels = range(len(counts(2)[(0,)]))
    return {
        "identical": [(x,) * 4 for x in labels],
        "pairwise": [
            (x, y, (x + y) % 3, (x + 2 * y) % 3) for x, y in product(labels, repeat=2)
        ],
        "full": list(product(labels, repeat=4)),
    }


def pair_laws(rows):
    def law(i, j):
        table = Counter((row[i], row[j]) for row in rows)
        return {k: Fraction(n, len(rows)) for k, n in table.items()}

    return [law(i, j) for i, j in combinations(range(4), 2)]


def classify(left, right, columns):
    """Optimal chance of naming the panel from a single row, equal priors."""

    def law(rows):
        seen = Counter(tuple(row[i] for i in columns) for row in rows)
        return {key: Fraction(n, len(rows)) for key, n in seen.items()}

    p, q = law(left), law(right)
    return sum(max(p.get(key, 0), q.get(key, 0)) for key in p.keys() | q.keys()) / 2


def joint_summary():
    rosters = panels()
    reference = pair_laws(rosters["full"])
    result = {}
    for name, rows in rosters.items():
        joint = Counter(rows)
        result[name] = {
            "support": len(joint),
            "bits": bits(len(joint)),
            "pair_tables_equal_to_full": sum(
                a == b for a, b in zip(pair_laws(rows), reference, strict=True)
            ),
            "all_four_success_at_6_bits": str(success({(): joint}, 6)),
        }
    return result


class Slot(NamedTuple):
    earliest: int
    latest: int
    retire: int
    private_units: int


# Fictional logs in integer ticks and arbitrary units. Retirement is exclusive.
SLOTS = (
    Slot(1, 2, 9, 2),
    Slot(2, 4, 12, 3),
    Slot(4, 5, 12, 2),
    Slot(6, 8, 13, 4),
    Slot(8, 10, 12, 1),
)
TICKS = range(1 + max(slot.retire for slot in SLOTS))


def count_live(starts, tick, cap):
    return sum(
        start <= tick < slot.retire and slot.private_units <= cap
        for start, slot in zip(starts, SLOTS, strict=True)
    )


def first_four(starts, cap):
    return next((t for t in TICKS if count_live(starts, t, cap) >= 4), None)


def schedules():
    return product(*(range(s.earliest, s.latest + 1) for s in SLOTS))


def timeline():
    early = [slot.earliest for slot in SLOTS]
    late = [slot.latest for slot in SLOTS]
    result = {}
    for cap in (2, 3, 4):
        distribution = Counter(first_four(starts, cap) for starts in schedules())
        result[str(cap)] = {
            "first_possible": first_four(early, cap),
            "first_guaranteed": first_four(late, cap),
            "histogram": {
                str(t) if t is not None else "never": n for t, n in distribution.items()
            },
        }
    return result


def receipt():
    tables = panels()
    left, right = tables["pairwise"], tables["full"]
    return {
        "evidence": "exact finite exercise and fictional clock records",
        "traces": {s: "".join(map(str, trace(s, 2))) for s in NEXT},
        "single": [
            one_worker(h, j)
            for h, j in ((0, 0), (1, 0), (2, 0), (3, 0), (2, 1), (2, 2))
        ],
        "four_workers": joint_summary(),
        "panel_identification": {
            "fixed_pair": str(classify(left, right, (0, 1))),
            "whole_row": str(classify(left, right, (0, 1, 2, 3))),
        },
        "schedules_enumerated": sum(1 for _ in schedules()),
        "first_four_by_private_cap": timeline(),
    }


if __name__ == "__main__":
    print(json.dumps(receipt(), indent=2, sort_keys=True))
