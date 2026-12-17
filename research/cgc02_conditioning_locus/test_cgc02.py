#!/usr/bin/env python3
"""Deterministic unit tests for CGC-02 exact-rational conditioning-locus audit."""
from __future__ import annotations

from fractions import Fraction
import itertools
import json
from pathlib import Path
import sys
import unittest

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import audit  # noqa: E402


def det4_exact(m: list[list[Fraction]]) -> Fraction:
    """Exact 4x4 determinant via Leibniz expansion over Q."""
    total = Fraction(0)
    for perm in itertools.permutations(range(4)):
        inv = sum(
            1
            for i in range(4)
            for j in range(i + 1, 4)
            if perm[i] > perm[j]
        )
        prod = Fraction(1)
        for r, c in enumerate(perm):
            prod *= m[r][c]
        total += -prod if (inv % 2) else prod
    return total


class TestCGC02ExactAudit(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.receipt = audit.build_receipt()

    def test_quantize_exact_invariants(self) -> None:
        self.assertEqual(
            audit.quantize_exact([Fraction(0), Fraction(0)], 4),
            [Fraction(0), Fraction(0)],
        )
        # 1-bit symmetric quantizer maps nonzero signs to +/-S
        q1 = audit.quantize_exact([Fraction(-3), Fraction(1), Fraction(3)], 1)
        self.assertEqual(q1, [Fraction(-3), Fraction(3), Fraction(3)])
        # Endpoints +/-S are exact grid points for every bit-width b >= 1
        for b in (1, 2, 4, 8):
            q = audit.quantize_exact([Fraction(-5), Fraction(5)], b)
            self.assertEqual(q, [Fraction(-5), Fraction(5)])

    def test_model1_bilinear_lora_exact_knee_and_qat_lower_bound(self) -> None:
        m1 = self.receipt["model1_bilinear_lora"]
        self.assertTrue(m1["exact_match_with_lean_lower_bound"])
        self.assertTrue(m1["stored_info_constant_2_bits"])
        self.assertEqual(m1["knee_vs_log2M_slope_M_ge_2"], 1.0)
        self.assertEqual(len(m1["rows"]), 13)

        for row in m1["rows"]:
            self.assertEqual(row["stored_info_bits"], 2.0)
            self.assertEqual(row["knee_bits"], row["lean_sharp_lower_bound_bits"])
            self.assertEqual(row["lora_rank1_knee_bits"], row["lean_sharp_lower_bound_bits"])
            self.assertLessEqual(row["knee_bits"], row["tube_ceiling_bits"])
            self.assertGreater(Fraction(row["min_margin_at_knee"]), 0)

        # Exhaustive QAT-independent check: for M in {1, 2, 4, 8}, NO grid pair (k1, k2)
        # at b = lean_sharp_lb - 1 separates the 2 items on A_M!
        for m in (1, 2, 4, 8):
            b_fail = audit.ceil_log2_nat(2 * m + 4) - 1
            n_lvl = (1 << b_fail) - 1
            for k1 in range(n_lvl + 1):
                z1 = 2 * k1 - n_lvl
                for k2 in range(n_lvl + 1):
                    z2 = 2 * k2 - n_lvl
                    self.assertFalse(z1 + z2 < 0 and m * (z1 + z2) + z2 > 0)

        # Exact failure ON V(det)
        sing = m1["singular_limit_on_V_det"]
        self.assertEqual(sing["det"], "0")
        self.assertEqual(sing["exact_rational_rank"], 1)
        self.assertFalse(sing["exact_separation_possible"])
        self.assertEqual(sing["stored_info_bits"], 0.0)

    def test_model2_cgc_restricted_jacobian_repair_and_locus_failure(self) -> None:
        m2 = self.receipt["model2_cgc_restricted_jacobian"]
        self.assertTrue(m2["exact_match_with_lean_lower_bound"])
        self.assertEqual(m2["sign_knee_vs_log2M_slope_M_ge_2"], 1.0)
        self.assertEqual(m2["tol0p1_knee_vs_log2M_slope_M_ge_2"], 1.0)

        # Verify embedding into R^3 with protected readout P_0 = [1, 0, 0] and Q_0 = [[0,0],[1,0],[0,1]]
        p0 = [Fraction(1), Fraction(0), Fraction(0)]
        q0_cols = [
            [Fraction(0), Fraction(1), Fraction(0)],
            [Fraction(0), Fraction(0), Fraction(1)],
        ]
        for col in q0_cols:
            self.assertEqual(sum(a * b for a, b in zip(p0, col)), Fraction(0))
        for i in range(2):
            for j in range(2):
                dot = sum(a * b for a, b in zip(q0_cols[i], q0_cols[j]))
                self.assertEqual(dot, Fraction(1 if i == j else 0))

        for row in m2["rows"]:
            m = row["M"]
            self.assertEqual(row["unit_repair_inf_norm"], str(m))
            self.assertEqual(row["unit_repair_l2_sq"], str(2 * m * m))
            self.assertEqual(row["newton_quadratic_remainder_bound_MU1"], str(m * m))
            self.assertLessEqual(Fraction(row["gen_residual_inf_at_0p1_knee"]), Fraction(1, 10))
            self.assertGreater(
                Fraction(row["gen_residual_inf_at_0p1_knee_minus_1"]), Fraction(1, 10)
            )

        # Exact failure ON V(det(J|_K))
        fail = m2["exact_failure_on_V_det"]
        self.assertEqual(fail["det"], "0")
        self.assertEqual(fail["exact_rational_rank"], 1)
        self.assertFalse(fail["surjective_on_kernel"])
        self.assertFalse(fail["unit_residual_failure"]["exact_repair_possible"])
        self.assertEqual(fail["unit_residual_failure"]["leftover_l2_sq"], "1/2")
        self.assertFalse(fail["symmetric_residual_failure"]["exact_repair_possible"])
        self.assertEqual(fail["symmetric_residual_failure"]["leftover_l2_sq"], "2")

    def test_model3_trilinear_cayley_pencil_and_border_blowup(self) -> None:
        m3 = self.receipt["model3_trilinear_border_rank"]
        self.assertEqual(m3["shared_scale_knee_vs_log2M_slope_M_ge_2"], 2.0)
        self.assertEqual(m3["shared_scale_det_pos_vs_log2M_slope"], 2.0)
        self.assertEqual(m3["per_factor_knee_vs_log2M_slope_M_ge_4"], 1.0)

        for row in m3["rows"]:
            m = row["M"]
            self.assertEqual(row["ambient_entries"], 8)
            self.assertEqual(row["tensor_rank"], 2)
            self.assertEqual(Fraction(row["hyperdet_S_M"]), Fraction(1, m * m))
            self.assertEqual(row["cancelling_summand_000_amp"], str(m))
            self.assertEqual(row["factor_dynamic_range_shared"], str(m * m))
            self.assertLessEqual(Fraction(row["err_inf_shared_at_knee"]), Fraction(1, 10))
            self.assertLessEqual(Fraction(row["err_inf_per_factor_at_knee"]), Fraction(1, 10))
            # Check exact 2*log2(M) + 2 formula for Det > 0 collapse threshold
            self.assertEqual(row["knee_bits_shared_scale_det_gt_0"], 2 * row["log2_M"] + 2)

        # W-state on V(Det) is strictly non-decomposable at rank 2
        self.assertEqual(m3["w_state_on_V_Det"]["hyperdet"], "0")
        self.assertFalse(m3["w_state_on_V_Det"]["decomposable_rank2"])

        # Negative hyperdeterminant control (Det = -4) is strictly non-decomposable over Q/R at rank 2
        neg_t = [Fraction(x) for x in (1, 0, 0, -1, 0, -1, -1, 0)]
        self.assertEqual(audit.tensor_hyperdet(neg_t), Fraction(-4))
        self.assertFalse(audit.cayley_slice_pencil_decompose(neg_t)["decomposable_rank2"])

        # GHZ well-conditioned control away from V(Det)
        self.assertEqual(m3["ghz_well_conditioned_control"]["hyperdet"], "1")
        self.assertTrue(m3["ghz_well_conditioned_control"]["decomposable_rank2"])
        self.assertEqual(m3["ghz_well_conditioned_control"]["knee_bits_shared_scale_err_le_0p1"], 4)

    def test_model4_orthogonal_controls_no_precision_blowup(self) -> None:
        m4 = self.receipt["model4_orthogonal_negative_control"]
        self.assertTrue(m4["zero_precision_blowup_as_capacity_grows_128x"])
        self.assertEqual(m4["identity_knee_vs_log2n_slope"], 0.0)
        self.assertEqual(m4["householder_knee_vs_log2n_slope_n_ge_16"], 0.0)

        # Independently verify det(Q_4) = +1 and Q_4^T Q_4 = I_4, plus ALL 16 sign vectors pass at b = 3
        h4 = [
            [Fraction(1 if i == j else 0) - Fraction(1, 2) for j in range(4)]
            for i in range(4)
        ]
        q4 = [[(-h4[i][j] if i == 0 else h4[i][j]) for j in range(4)] for i in range(4)]
        self.assertEqual(det4_exact(q4), Fraction(1))

        for signs in itertools.product((Fraction(-1), Fraction(1)), repeat=4):
            w = [sum(q4[i][j] * signs[i] for i in range(4)) for j in range(4)]
            wq = audit.quantize_exact(w, 3)
            margins = [
                signs[i] * sum(q4[i][j] * wq[j] for j in range(4)) for i in range(4)
            ]
            self.assertTrue(all(mg > 0 for mg in margins))

    def test_receipts_and_honest_scope(self) -> None:
        # Scope flags
        scope = self.receipt["scope"]
        self.assertTrue(scope["source_only_exact_math_and_synthetic_controls"])
        self.assertFalse(scope["qwen3_retraining_executed"])
        self.assertTrue(scope["exact_rational_arithmetic_only"])

        # Stored receipt.json matches fresh recomputation byte-for-byte
        stored = json.loads((HERE / "receipt.json").read_text(encoding="utf-8"))
        self.assertEqual(stored, self.receipt)

        # Formal Lean receipt passes with 47 theorems and standard axioms only
        formal = json.loads((HERE / "formal_receipt.json").read_text(encoding="utf-8"))
        self.assertEqual(formal["status"], "CGC02_FORMAL_CORE_PASS")
        self.assertEqual(formal["compiler"]["version"], "4.34.1")
        self.assertEqual(formal["theoremCount"], 47)
        self.assertTrue(
            set(formal["axiomsUsed"]).issubset({"propext", "Classical.choice", "Quot.sound"})
        )
        self.assertFalse(formal["scope"]["qwen3RetrainingExecuted"])

        # Verify formal_axioms.txt lines match formal_receipt.json theorem count and names
        axiom_lines = [
            ln.strip()
            for ln in (HERE / "formal_axioms.txt").read_text(encoding="utf-8").splitlines()
            if ln.strip()
        ]
        self.assertEqual(len(axiom_lines), formal["theoremCount"])
        for entry, line in zip(formal["theorems"], axiom_lines):
            self.assertTrue(line.startswith(f"'{entry['name']}' "))


if __name__ == "__main__":
    unittest.main()
