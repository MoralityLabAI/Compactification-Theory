"""Independent checks for the finite BPD recurrence and recorded timings."""

import json
import statistics
import unittest
from itertools import product
from pathlib import Path

import audit
import pilot as p


class PilotTests(unittest.TestCase):
    def test_fixture_and_clock_free_lower_bound(self):
        states = "pqst"
        for x, label in enumerate(states):
            self.assertEqual(p.teacher(x, 13), audit.trace(label, 12))
        for n in range(1, 6):
            start = tuple(product(range(3), repeat=n))
            full = p.reachable(start)
            self.assertEqual(len(full), 2 * 3**n - 2**n)
            self.assertEqual(len({p.target(row) for row in full}), len(full))
        self.assertEqual(len(p.reachable(p.SAME)), 4)
        self.assertEqual(audit.bits(len(p.reachable(p.FULL))), 8)
        self.assertEqual(audit.bits(len(p.FULL)), 7)

    def test_every_cut_and_every_recurrent_update(self):
        for seed in p.SEEDS:
            model, epochs, updates = p.fit(seed)
            self.assertEqual(updates, 0)
            self.assertEqual(len(p.model_bytes(model)), 980)
            self.assertTrue(all(val != 0 for row in model[0] for val in row))
            for x in range(16):
                self.assertEqual(p.cell(model, x),
                                 ((0, 2, 3, 3)[x % 4], int(x % 4 == 3)))
            for row in p.reachable(p.FULL):
                packed = p.encode(row, 2)
                nxt, seen = p.visit(model, packed, 2)
                self.assertEqual(seen, tuple(int(x == 3) for x in row))
                self.assertEqual(nxt, p.encode(tuple(p.STEP[x] for x in row), 2))
                self.assertLess(nxt, 256)

    def test_qualified_and_collapsed_assignments(self):
        with self.assertRaises(ValueError):
            p.encode((0, 0, 0, 1), 2, shared=True)
        for seed in p.SEEDS:
            model = p.fit(seed)[0]
            for width in p.WIDTHS:
                for roster, shared in [(p.SAME, True), (p.FULL, False)]:
                    correct = 0
                    for row in roster:
                        expected = tuple(zip(*(audit.trace("pqs"[x], 2) for x in row)))
                        got = p.rollout(model, p.encode(row, width, shared), width, shared)
                        correct += got == expected
                    self.assertEqual(correct, len(roster) if width >= 2 else 1)

    def test_exact_replay(self):
        expected = (json.dumps(p.result(), sort_keys=True, indent=2) + "\n").encode()
        self.assertEqual(Path(__file__).with_name("pilot.json").read_bytes(), expected)

    def test_timing_ledger(self):
        report = json.loads(Path(__file__).with_name("timing.json").read_text())
        rows = report["raw"]
        expected = set(product(p.SEEDS, range(16), ("full", "same"), p.WIDTHS))
        self.assertEqual({tuple(row[:4]) for row in rows}, expected)
        self.assertEqual(len(rows), len(expected))
        self.assertEqual(len(report["summary"]), 8)
        for _, _, name, width, ns, hits in rows:
            self.assertGreater(ns, 0)
            self.assertEqual(hits, 81 if width > 1 else (1 if name == "full" else 27))
        for summary in report["summary"]:
            times = [ns / 81 / 1000 for _, _, name, w, ns, _ in rows
                     if (name, w) == (summary["panel"], summary["width"])]
            q = statistics.quantiles(times, n=4, method="inclusive")
            self.assertEqual(summary["q1_median_q3_us_per_trial"], [round(t, 3) for t in q])
            self.assertEqual(summary["perfect_blocks"], 128 if summary["width"] >= 2 else 0)


if __name__ == "__main__":
    unittest.main()
