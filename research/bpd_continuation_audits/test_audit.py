"""Run with python3 -B -S -m unittest -v from this directory."""

import json
import unittest
from collections import Counter, defaultdict
from fractions import Fraction
from itertools import combinations, product
from pathlib import Path

import audit as a


def exhaustive_predictions(observed, width):
    """Enumerate all fixed-width reports on five states. Score the best decoder."""
    best = 0
    for messages in product(range(2**width), repeat=5):
        hist = defaultdict(Counter)
        for state, message in zip("pqrst", messages, strict=True):
            target = a.trace(state, 2)
            hist[target[: observed + 1], message][target] += 1
        best = max(best, sum(max(v.values()) for v in hist.values()))
    return Fraction(best, 5)


def clock_oracle(starts, cap):
    """Intersect every four-slot selection instead of counting over ticks."""
    feasible = []
    for subset in combinations(range(5), 4):
        if max(a.SLOTS[i].private_units for i in subset) > cap:
            continue
        tick = max(starts[i] for i in subset)
        if tick < min(a.SLOTS[i].retire for i in subset):
            feasible.append(tick)
    return min(feasible, default=None)


class Exercises(unittest.TestCase):
    def test_delayed_split_and_closure(self):
        self.assertEqual(a.trace("p", 1), a.trace("q", 1))
        self.assertEqual(
            [a.trace(s, 2) for s in "pqrst"],
            [(0, 0, 0), (0, 0, 1), (0, 0, 0), (0, 1, 1), (1, 1, 1)],
        )
        self.assertEqual([len(a.blocks(h)) for h in range(4)], [2, 3, 4, 4])
        self.assertEqual(a.blocks(2), a.blocks(3))
        for horizon in range(4):
            stationary = all(
                len({a.trace(a.NEXT[s], horizon) for s in block}) == 1
                for block in a.blocks(horizon)
            )
            self.assertEqual(stationary, horizon >= 2)

    def test_conditional_width(self):
        self.assertEqual(
            [a.one_worker(2, j)["extra_bits"] for j in range(3)], [2, 1, 0]
        )
        self.assertEqual(
            [a.bits(k) for k in (1, 2, 3, 4, 5, 8, 9, 64, 81)],
            [0, 1, 2, 2, 3, 3, 4, 6, 7],
        )

    def test_best_scores_by_exhaustive_enumeration(self):
        for j, width in product(range(3), repeat=2):
            self.assertEqual(
                a.success(a.counts(2, j), width), exhaustive_predictions(j, width)
            )

    def test_reject_bad_inputs(self):
        for f, args in [
            (a.bits, (0,)),
            (a.trace, ("q", -1)),
            (a.counts, (1, 2)),
            (a.success, (a.counts(2), -1)),
            (a.count_live, ([1], 2, 2)),
        ]:
            with self.assertRaises(ValueError):
                f(*args)

    def test_readable_label_does_not_identify_causal_use(self):
        # Public task X, copy Z, later output. Both rules agree on natural samples.
        natural = [(x, x) for x in (0, 1)]
        crossed = [(x, 1 - x) for x in (0, 1)]

        def carried(x, z):
            return z

        def reread(x, z):
            return x

        for x, z in natural:
            self.assertEqual(carried(x, z), reread(x, z))
        for x, z in crossed:
            self.assertNotEqual(carried(x, z), reread(x, z))

    def test_pairwise_independence_counterexample(self):
        rosters = a.panels()
        for name in ("pairwise", "full"):
            rows = rosters[name]
            for i, j in combinations(range(4), 2):
                self.assertEqual(
                    Counter((row[i], row[j]) for row in rows),
                    {pair: len(rows) // 9 for pair in product(range(3), repeat=2)},
                )
        self.assertNotEqual(
            a.pair_laws(rosters["identical"]), a.pair_laws(rosters["full"])
        )
        self.assertEqual(
            [len(set(rosters[n])) for n in ("identical", "pairwise", "full")],
            [3, 9, 81],
        )

    def test_panel_identification(self):
        rows = a.panels()
        left, right = rows["pairwise"], rows["full"]
        for columns in combinations(range(4), 2):
            self.assertEqual(a.classify(left, right, columns), Fraction(1, 2))
        self.assertEqual(a.classify(left, right, range(4)), Fraction(17, 18))
        self.assertEqual(len(set(right) - set(left)), 72)

    def test_exact_joint_accuracy(self):
        full = {(): Counter(a.panels()["full"])}
        self.assertEqual(a.success(full, 6), Fraction(64, 81))
        self.assertEqual(a.success(full, 7), 1)
        self.assertEqual(
            [a.joint_summary()[n]["bits"] for n in ("identical", "pairwise", "full")],
            [2, 4, 7],
        )

    def test_all_clock_records(self):
        schedules = list(a.schedules())
        self.assertEqual(len(schedules), 108)
        for cap in range(1, 5):
            for starts in schedules:
                self.assertEqual(a.first_four(starts, cap), clock_oracle(starts, cap))
        expected = {
            "2": {"never": 108},
            "3": {"8": 36, "never": 72},
            "4": {"6": 36, "7": 36, "8": 36},
        }
        for cap, row in a.timeline().items():
            self.assertEqual(row["histogram"], expected[cap])
            self.assertEqual(row["first_possible"], {"2": None, "3": 8, "4": 6}[cap])
            self.assertEqual(
                row["first_guaranteed"], {"2": None, "3": None, "4": 8}[cap]
            )

    def test_deadlines_and_exclusive_end(self):
        for t in a.TICKS:
            for cap in range(1, 5):
                live = [a.count_live(starts, t, cap) for starts in a.schedules()]
                self.assertEqual(
                    min(live), a.count_live([s.latest for s in a.SLOTS], t, cap)
                )
                self.assertEqual(
                    max(live), a.count_live([s.earliest for s in a.SLOTS], t, cap)
                )
        self.assertIsNone(a.first_four((1, 2, 4, 6, 9), 3))

    def test_receipt_exact_bytes(self):
        expected = (json.dumps(a.receipt(), indent=2, sort_keys=True) + "\n").encode()
        self.assertEqual(
            Path(__file__).with_name("receipt.json").read_bytes(), expected
        )


if __name__ == "__main__":
    unittest.main()
