"""Independent small-universe checks. No network or third-party packages."""

import unittest
from fractions import Fraction as Q
from itertools import combinations, product
from pathlib import Path

from geometry import bounds, families, loop_witnesses, words
from interfaces import graph_results
from precision import GAIN, REGIMES, TESTS, feature, quantize, sweep
from stagecraft import ORDERS, PROGRAMS, Budget, Machine, compare, frontier, workload


class Geometry(unittest.TestCase):
    def test_exhaustive_optima(self):
        # Independently exclude a larger packing and a smaller cover using
        # combinations or the volume bound. No solver recursion is reused.
        expected = [(2, 2), (16, 16), (2, 4), (2, 2), (2, 2), (4, 8), (8, 8), (4, 4)]
        for case, row, optimum in zip(families(), bounds(), expected, strict=True):
            _, targets, weights, e, a = case
            pack, cover = row["packing"], row["cover"]
            self.assertEqual((len(pack), len(cover)), optimum)

            def fits(x, h, weights=weights, e=e, a=a):
                wrong = sum(w for w, y, z in zip(weights, x, h) if y != z and z != -1)
                skip = sum(w for w, z in zip(weights, h) if z == -1)
                return wrong <= e and skip <= a

            def valid(group, weights=weights, e=e, a=a):
                return all(
                    sum(w for w, s, t in zip(weights, x, y) if s != t) > 2 * e + a
                    for x, y in combinations(group, 2)
                )

            self.assertTrue(set(pack) <= set(targets) and valid(pack))
            self.assertFalse(
                any(valid(g) for g in combinations(targets, len(pack) + 1))
            )
            self.assertTrue(all(any(fits(x, h) for h in cover) for x in targets))
            alphabet = (-1, 0, 1) if a else (0, 1)
            balls = {
                frozenset(x for x in targets if fits(x, h))
                for h in product(alphabet, repeat=len(weights))
            }
            if max(map(len, balls)) * (len(cover) - 1) >= len(targets):
                self.assertFalse(
                    any(
                        len(set().union(*group)) == len(targets)
                        for group in combinations(balls, len(cover) - 1)
                    )
                )

    def test_loops(self):
        for row in loop_witnesses():
            k = row["visits"]
            expected = 0 if row["refresh"] else (1 - Q(1, 2**k)) / 2
            self.assertEqual(Q(row["max_error"]), expected)
            self.assertEqual(row["zero_error_cap_per_fixed_transcript"], 1 + (k == 0))
            self.assertEqual(row["refresh_payload_bits"], k * row["refresh"])

    def test_graph(self):
        graph = graph_results()
        self.assertEqual([r["total"] for r in graph["relays"]], [7, 7, 5, 3])
        for row in graph["relays"]:
            # No additional information about the world may reach either decoder.
            desk, cast = {}, {}
            for t in row["trace"]:
                view = (t["desk"], t["second"])
                self.assertEqual(desk.setdefault(t["first"], view), view)
                self.assertEqual(cast.setdefault(t["second"], t["cast"]), t["cast"])
            self.assertEqual(len(row["trace"]), 16)
        self.assertTrue(all(c["matching_projections"] for c in graph["cycles"]))
        self.assertEqual([len(c["sections"]) for c in graph["cycles"]], [2, 0])


class Stagecraft(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.runs = [compare(order) for order in ORDERS]

    def test_reference_semantics(self):
        # Construct the expected answer by variant, without the rule interpreter.
        for world in words(8):
            machine = Machine("resident", world)
            for i, q in workload("grouped"):
                expect = {
                    "base": world[i],
                    "reverse": world[i],
                    "flip": 1 - world[i],
                    "both": 1 - world[i],
                    "unsigned": None,
                    "deadlock": None,
                    "invalid_repeal": world[i],
                    "repeal": 0,
                    "duplicate": 0,
                }
                self.assertEqual(machine.run(q), expect[q.name])

    def test_published_frontier(self):
        report = Path(__file__).with_name("README.md").read_text(encoding="utf-8")
        for grouped, mixed in zip(
            self.runs[0]["rows"], self.runs[1]["rows"], strict=True
        ):
            name = grouped["name"]
            label = name if grouped["feasible"] else name + " (excluded)"
            fields = [label, grouped["U"], grouped["A"]]
            for run, row in zip(self.runs, (grouped, mixed), strict=True):
                for k in ("name", "U", "A", "exact_worlds", "feasible"):
                    self.assertEqual(row[k], grouped[k])
                mark = " ★" if name in run["frontier"] else ""
                fields.append(f"{row['C']:,}{mark}")
            fields.append(str(grouped["exact_worlds"]))
            self.assertIn("| " + " | ".join(fields) + " |", report)

    def test_nonidentifiability(self):
        for result in self.runs:
            rows = {r["name"]: r for r in result["rows"]}
            for key in ("U", "C", "budget"):
                self.assertEqual(rows["resident"][key], rows["shortcut"][key])
            self.assertEqual(rows["shortcut"]["A"], "0")
            self.assertEqual(rows["unsafe"]["false_answers"], 4096)
            self.assertFalse(rows["unsafe"]["feasible"])
            self.assertEqual(rows["refuse_tail"]["false_refusals"], 7168)
            self.assertEqual(rows["majority"]["U"], "163/256")
            self.assertEqual(rows["prefix"]["joint_by_ward"], [256] * 4 + [128] * 4)
            self.assertEqual(rows["padded"]["exact_worlds"], 256)
            self.assertEqual(rows["padded"]["budget"]["model_bits"], 76)

    def test_ledger(self):
        for result, loads in zip(self.runs, (8, 72), strict=True):
            self.assertEqual(len(result["rows"]), len(PROGRAMS))
            for r in result["rows"]:
                b = Budget(**r["budget"])
                self.assertEqual(
                    b.resident_bits,
                    b.model_bits + b.code_bits + b.external_bits + b.buffer_bits,
                )
                self.assertEqual(b.inference_steps, 288)
                self.assertEqual(b.verify_steps, 72)
                self.assertEqual(r["C"] - r["C_equal_rent"], 15 * b.active_bits)
                if r["name"] == "carousel":
                    self.assertEqual((b.resident_bits, b.active_bits), (21, 13))
                    self.assertEqual(
                        (b.cold_loads, b.switches, b.adapter_bits),
                        (1, loads - 1, 4 * loads),
                    )
                    self.assertEqual(r["C"], 605 + 5 * loads)
                elif r["name"] in ("teacher", "retrieval"):
                    self.assertEqual((b.external_bits, b.external_io_bits), (8, 288))
                    self.assertEqual(
                        (b.teacher_calls, b.tool_calls),
                        (72, 0) if r["name"] == "teacher" else (0, 72),
                    )

    def test_frontiers(self):
        common = ["default", "majority", "prefix"]
        for run, final in zip(
            self.runs, (["carousel"], ["resident", "literals"]), strict=True
        ):
            self.assertEqual(run["frontier"], common + final)
            self.assertEqual(run["qualified"], final)
            self.assertEqual(run["equal_rent"], common + ["resident", "literals"])
            self.assertEqual(frontier([]), [])
            self.assertEqual(
                frontier([r for r in run["rows"] if not r["feasible"]]), []
            )
            for r in run["rows"]:
                if r["feasible"]:
                    self.assertEqual(
                        bool(run["dominated_by"][r["name"]]),
                        r["name"] not in run["frontier"],
                    )


class Precision(unittest.TestCase):
    def test_exact_eigenspace(self):
        for sigma in REGIMES.values():
            for k, (c, s) in product((1, 3), TESTS):
                self.assertEqual(feature(sigma, k, None, c, s), Q(s, 16) * sigma**k)
                self.assertLessEqual(abs(sigma), GAIN)
        self.assertEqual(quantize(Q(1, 128), 6), 0)
        self.assertEqual(quantize(Q(-3, 128), 6), Q(-2, 64))

    def test_qualification(self):
        rows = sweep()
        self.assertEqual(len(rows), 24)
        for r in rows:
            gain = r["post"]["exact_correct"] - r["pre"]["exact_correct"]
            lo, hi = r["certified_gain_counts"]
            self.assertLessEqual(lo, gain)
            self.assertLessEqual(gain, hi)
            if r["regime"] == "rank_one":
                self.assertEqual((gain, r["post"]["certified"]), (0, 0))
        near = [r for r in rows if r["regime"] == "near_singular" and r["visits"] == 3]
        self.assertEqual([r["post"]["stable_but_flipped"] for r in near], [9, 9, 0, 0])
        self.assertEqual([r["post"]["certified"] for r in near], [0, 0, 3, 18])
        self.assertEqual(near[-1]["certified_gain_counts"], [9, 9])


if __name__ == "__main__":
    unittest.main()
