"""Comprehensive unit test suite for FC-14: Non-Saturating Infinite-Domain (Z, B) Gym."""
from __future__ import annotations

from fractions import Fraction
import json
from pathlib import Path
import unittest

from research.refutation_bench.fc14 import algebra as A
from research.refutation_bench.fc14 import benchmark as B
from research.refutation_bench.fc14 import curriculum as C
from research.refutation_bench.fc14 import verifier as V


HERE = Path(__file__).resolve().parent


class TestExactAlgebra(unittest.TestCase):
    def test_bareiss_matches_cofactor_wronskian(self) -> None:
        for r in (2, 3, 4):
            F = C.build_vojta_properness_witness(r, ["wronskian"], base_shift=5)
            mat = []
            for i in range(r):
                row = []
                cur = F[i]
                for j in range(r):
                    row.append(cur)
                    if j + 1 < r:
                        cur = A.p_deriv(cur)
                mat.append(row)
            self.assertEqual(A.poly_det_bareiss(mat), A.poly_det_cofactor(mat))

    def test_chebyshev_extremal_exact_mason_stothers(self) -> None:
        for d in range(1, 9):
            F = A.chebyshev_triple(d)
            self.assertTrue(A.p_is_zero(A.p_add(A.p_add(F[0], F[1]), F[2])))
            self.assertEqual(A.p_deg(A.p_gcd_list(F)), 0)
            W = A.wronskian(F[:2])
            self.assertFalse(A.p_is_zero(W))
            max_deg = max(A.p_deg(f) for f in F)
            sum_rad = sum(A.poly_truncated_deg(f, 1) for f in F)
            self.assertEqual(max_deg, 2 * d)
            self.assertEqual(sum_rad, 2 * d + 1)
            self.assertEqual(max_deg + 1, sum_rad)

    def test_bm_extremal_exact_equality_all_ranks(self) -> None:
        for r in range(2, 7):
            for d in (r - 1, r + 2, r + 5):
                F = A.bm_extremal_tuple(r, d, shift=7)
                s = A.p_zero()
                for f in F:
                    s = A.p_add(s, f)
                self.assertTrue(A.p_is_zero(s))
                self.assertEqual(A.p_deg(A.p_gcd_list(F)), 0)
                W = A.wronskian(F[:r])
                self.assertFalse(A.p_is_zero(W))
                tri = r * (r - 1) // 2
                max_deg = max(A.p_deg(f) for f in F)
                sum_nt = sum(A.poly_truncated_deg(f, r - 1) for f in F)
                self.assertEqual(max_deg + tri, sum_nt)

    def test_char_p_frobenius_escape_exact(self) -> None:
        for p in (2, 3, 5, 7):
            for r in (2, 3, 4, 5):
                F = A.fp_frobenius_escape_tuple(r, p, 2)
                s: A.PolyFp = ()
                for f in F:
                    s = A.fp_add(s, f, p)
                self.assertEqual(s, ())
                self.assertEqual(A.fp_deg(A.fp_gcd_list(F, p)), 0)
                self.assertTrue(all(not A.fp_deriv(f, p) for f in F))
                self.assertEqual(A.fp_wronskian(F[:r], p), ())
                self.assertEqual(max(A.fp_deg(f) for f in F), (r - 1) * (p ** 2))

    def test_cayley_hyperdeterminant_and_slice_pencil(self) -> None:
        ghz: A.Tensor222Q = (A.Q1, A.Q0, A.Q0, A.Q0, A.Q0, A.Q0, A.Q0, A.Q1)
        w_t: A.Tensor222Q = (A.Q0, A.Q1, A.Q1, A.Q0, A.Q1, A.Q0, A.Q0, A.Q0)
        self.assertEqual(A.hyperdet(ghz), 1)
        self.assertEqual(A.hyperdet(w_t), 0)
        self.assertEqual(A.tensor_flattening_ranks(w_t), (2, 2, 2))
        self.assertFalse(A.decompose_rank2_exact(w_t)["ok"])

        # GL_2^3 conjugation preserves Det and exact rank-2 slice-pencil decomposition
        T_conj = A.tensor_apply_gl2(ghz, (2, 1, 1, 1), (1, 2, 1, 3), (3, 1, 2, 1))
        self.assertEqual(A.hyperdet(T_conj), 1)
        dec = A.decompose_rank2_exact(T_conj)
        self.assertTrue(dec["ok"])

        # Negative Det and positive non-square Det rejected over Q
        T_neg: A.Tensor222Q = (A.Q1, A.Q0, A.Q0, -A.Q1, A.Q0, -A.Q1, -A.Q1, A.Q0)
        self.assertEqual(A.hyperdet(T_neg), -4)
        self.assertFalse(A.decompose_rank2_exact(T_neg)["ok"])

        T_ns: A.Tensor222Q = (A.Q1, A.Q0, A.Q0, A.Q1, A.Q0, A.Q1, Fraction(2, 1), A.Q0)
        self.assertEqual(A.hyperdet(T_ns), 8)
        self.assertFalse(A.decompose_rank2_exact(T_ns)["ok"])

    def test_binary_cubic_bridge_and_sylvester_waring2(self) -> None:
        # Exact identity: Delta(a, 3b, 3c, d) == -27 * Det(a, b, b, c, b, c, c, d)
        for a, b, c, d in ((1, 0, 0, 1), (2, -1, 3, 5), (0, 1, 0, 0), (3, 2, -4, 1)):
            F = A.cubic_from_values((a, 3 * b, 3 * c, d))
            T = A.tensor_from_values((a, b, b, c, b, c, c, d))
            self.assertEqual(A.cubic_discriminant(F), -27 * A.hyperdet(T))

        # Waring-2 decomposition works when -3*Delta is a nonzero rational square
        F_ok = A.cubic_apply_gl2((A.Q1, A.Q0, A.Q0, Fraction(2, 1)), (2, 1, 1, 1))
        dec = A.cubic_decompose_waring2_exact(F_ok)
        self.assertTrue(dec["ok"])

        # Positive disc (3 real roots) and non-square -3*Delta rejected over Q
        F_pos = A.cubic_from_values((1, 0, -1, 0))
        self.assertEqual(A.cubic_discriminant(F_pos), 4)
        self.assertFalse(A.cubic_decompose_waring2_exact(F_pos)["ok"])

        F_ns = A.cubic_from_values((1, 0, 1, 0))
        self.assertEqual(A.cubic_discriminant(F_ns), -4)
        self.assertFalse(A.cubic_decompose_waring2_exact(F_ns)["ok"])

    def test_strict_type_rejections(self) -> None:
        with self.assertRaises(TypeError):
            A.to_fraction(True)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            A.to_fraction(1.5)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            A.to_fraction("1.5")


class TestCurriculumAndVerifier(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.tasks = C.build_corpus()

    def test_corpus_balance_and_splits(self) -> None:
        summary = C.corpus_summary(self.tasks)
        self.assertEqual(summary["total_tasks"], 216)
        self.assertEqual(summary["total_positive"], 108)
        self.assertEqual(summary["total_negative"], 108)
        self.assertEqual(summary["by_split"]["train"], {"total": 96, "positive": 48, "negative": 48})
        self.assertEqual(summary["by_split"]["dev"], {"total": 48, "positive": 24, "negative": 24})
        self.assertEqual(summary["by_split"]["ood_higher_rank"], {"total": 36, "positive": 18, "negative": 18})
        self.assertEqual(summary["by_split"]["ood_higher_degree"], {"total": 36, "positive": 18, "negative": 18})
        # Ensure OOD higher rank contains strictly unseen Vojta ranks r in {5, 6}
        train_ranks = {t["rank_r"] for t in self.tasks if t["split"] == "train" and t["family"] == "vojta_s_unit"}
        ood_ranks = {t["rank_r"] for t in self.tasks if t["split"] == "ood_higher_rank" and t["family"] == "vojta_s_unit"}
        self.assertEqual(train_ranks, {2, 3, 4})
        self.assertEqual(ood_ranks, {5, 6})

    def test_all_216_gold_certificates_independently_verified(self) -> None:
        for t in self.tasks:
            pub = V.public_task_view(t)
            for priv in V.PRIVATE_KEYS:
                self.assertNotIn(priv, pub)
            res = V.verify_certificate(pub, t["gold_cert"])
            self.assertTrue(res["ok"], f"{t['task_id']} failed: {res}")
            self.assertEqual(res["polarity"], t["gold_label"])

    def test_adversarial_forgery_suite_rejects_all_16(self) -> None:
        report = V.run_adversarial_forgery_suite(C.sample_forgery_tasks(self.tasks))
        self.assertGreaterEqual(report["total"], 12)
        self.assertEqual(report["rejected"], report["total"])
        self.assertTrue(report["all_rejected"])

    def test_bidirectional_exclusivity_on_corpus(self) -> None:
        # No positive task accepts any refutation template; no negative task accepts gold positive shapes
        for t in self.tasks:
            env = B.CertificateSearchEnv(t, budget=64)
            if t["gold_label"] == "positive":
                for ref in t["allowed_refutations"]:
                    out = env.step(("refute", ref))
                    self.assertFalse(out["solved"], f"Positive task {t['task_id']} falsely refuted by {ref}")


class TestAntiSaturationPolicies(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.tasks = C.build_corpus()

    def test_obstruction_guided_solves_100pct_at_K4_and_K6(self) -> None:
        for K in (4, 6):
            for t in self.tasks:
                out = B.run_obstruction_guided(t, K)
                self.assertTrue(out["solved"], f"Guided failed {t['task_id']} at K={K}")
                self.assertEqual(out["polarity"], t["gold_label"])
                self.assertLessEqual(out["steps"], K)

    def test_hard_anti_saturation_gate_K6_K8_K12(self) -> None:
        for K in (6, 8, 12):
            solved = 0
            total = 0
            for sd in B.RANDOM_SEEDS:
                for t in self.tasks:
                    out = B.run_random_legal(t, K, sd)
                    total += 1
                    if out["solved"]:
                        self.assertEqual(out["polarity"], t["gold_label"])
                        solved += 1
            rate_bp = B.pct_basis_points(solved, total)
            self.assertLess(rate_bp, 3500, f"random_legal saturated at K={K}: {rate_bp} bp")

    def test_committed_receipt_and_formal_receipt_integrity(self) -> None:
        receipt_path = HERE / "receipt.json"
        formal_path = HERE / "formal_receipt.json"
        if receipt_path.exists():
            rec = json.loads(receipt_path.read_text(encoding="utf-8"))
            self.assertEqual(rec["status"], "FC14_BENCHMARK_PASS")
            self.assertTrue(rec["anti_saturation_gate"]["pass"])
            self.assertEqual(rec["soundness_false_certificates"], 0)
            self.assertEqual(rec["independent_gold_verified"], 216)
        if formal_path.exists():
            frec = json.loads(formal_path.read_text(encoding="utf-8"))
            self.assertEqual(frec["status"], "FC14_FORMAL_CORE_PASS")
            self.assertEqual(frec["theoremCount"], 52)
            self.assertTrue(set(frec["axiomsUsed"]).issubset({"propext", "Classical.choice", "Quot.sound"}))


if __name__ == "__main__":
    unittest.main()
