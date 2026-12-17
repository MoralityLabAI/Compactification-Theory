"""NOR-10B: unittest suite for Multi-Basin Separatrix Exceptional-Locus (Z, B)
Stitching on the frozen RRC-25 GRU and its Lean 4.34.1 formal core."""
from __future__ import annotations

from fractions import Fraction as Q
import hashlib
import json
from pathlib import Path
import sys
import unittest

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
NOR01 = ROOT / "research" / "nor01_numerical_orbit_sketch"
for _d in (ROOT, NOR01, HERE):
    if str(_d) not in sys.path:
        sys.path.insert(0, str(_d))

from research.nor01_numerical_orbit_sketch import trained_gru_cert as cert
from research.nor10b_separatrix_locus import formal_audit
from research.nor10b_separatrix_locus import separatrix_audit as audit


class TestNOR10BSeparatrixLocus(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.sys_data = audit.load_locked_system()
        cls.receipt = json.loads((HERE / "receipt.json").read_text(encoding="utf-8"))
        cls.formal_receipt = json.loads(
            (HERE / "formal_receipt.json").read_text(encoding="utf-8")
        )

    def test_01_frozen_checkpoint_and_fp64_step_parity(self) -> None:
        self.assertEqual(self.sys_data["checkpoint_sha256"], audit.EXPECTED_CK_SHA)
        self.assertEqual(
            self.receipt["frozen_model"]["checkpoint_sha256"], audit.EXPECTED_CK_SHA
        )
        self.assertGreater(
            Q(self.receipt["frozen_model"]["certified_ball_separation_lower_fraction"]),
            Q(5),
        )
        probe = [0.1 * i - 0.55 for i in range(audit.N)]
        fast_out = audit.fp64_zero_step(probe, self.sys_data)
        ref_out = cert.native_zero_step(probe, self.sys_data["checkpoint"])
        max_diff = max(abs(a - b) for a, b in zip(fast_out, ref_out, strict=True))
        self.assertLess(max_diff, 1e-15)

    def test_02_live_exact_rational_outer_ball_captures_both_sides(self) -> None:
        l1 = audit.certify_exact_outer_ball(
            "L1_live", 1, Q(5, 10**12), Q(1, 10**12), 2, self.sys_data
        )
        r1 = audit.certify_exact_outer_ball(
            "R1_live", 2, Q(1) - Q(3, 10**7), Q(2, 10**8), 2, self.sys_data
        )
        self.assertTrue(l1["starts_strictly_outside_target_ball"])
        self.assertTrue(r1["starts_strictly_outside_target_ball"])
        self.assertTrue(l1["certified_capture"])
        self.assertTrue(r1["certified_capture"])
        self.assertGreater(Q(l1["exact_clearance_fraction"]), 0)
        self.assertGreater(Q(r1["exact_clearance_fraction"]), 0)

    def test_03_exact_rational_join_certificates_and_patch_arithmetic(self) -> None:
        ec = self.receipt["exact_rational_certification"]
        for key in ("chord_only_join", "full_exact_join"):
            ok, errs = audit.verify_join_certificate(ec[key])
            self.assertTrue(ok, f"{key} failed verification: {errs}")
        chord_join = ec["chord_only_join"]
        full_join = ec["full_exact_join"]
        self.assertEqual(chord_join["basin_1_bound"], 3)
        self.assertEqual(chord_join["basin_2_bound"], 7)
        self.assertEqual(chord_join["uniform_join_bound"], 7)
        self.assertEqual(full_join["basin_1_bound"], 1308)
        self.assertEqual(full_join["basin_2_bound"], 660)
        self.assertEqual(full_join["uniform_join_bound"], 1308)

        outer_b1 = [
            p
            for p in chord_join["patches"]
            if p["basin"] == 1 and p["starts_strictly_outside_target_ball"]
        ]
        outer_b2 = [
            p
            for p in chord_join["patches"]
            if p["basin"] == 2 and p["starts_strictly_outside_target_ball"]
        ]
        self.assertGreaterEqual(len(outer_b1), 2)
        self.assertGreaterEqual(len(outer_b2), 2)

    def test_04_saddle_characterization_and_exact_residual(self) -> None:
        sad = self.receipt["separatrix_saddle"]
        self.assertEqual(sad["exact_rational_residual_tier"], "exact_rational_interval")
        self.assertEqual(sad["spectral_tier"], "fp64_diagnostic")
        self.assertLess(
            Q(sad["exact_rational_one_step_residual_upper_fraction"]), Q(1, 10**29)
        )
        self.assertGreater(sad["fp64_unstable_eigenvalue_mu_u"], 1.6)
        self.assertLess(sad["fp64_deflated_stable_spectral_radius"], 1.0)
        self.assertTrue(sad["fp64_codimension_one_hyperbolic_saddle"])

    def test_05_live_bisection_matches_committed_and_blowup_diverges(self) -> None:
        lo_live, hi_live, bits_live = audit.dyadic_bisect_chord(
            self.sys_data["c1_f"], self.sys_data["c2_f"], self.sys_data, bits=24
        )
        c12 = self.receipt["fp64_chord_bisection_and_blowup"]["chords"]["c1_to_c2"]
        lam_lo = Q(c12["bracket_lo_fraction"])
        lam_hi = Q(c12["bracket_hi_fraction"])
        self.assertGreaterEqual(lam_lo, Q(lo_live, 1 << bits_live))
        self.assertLessEqual(lam_hi, Q(hi_live, 1 << bits_live))

        theo_slope = self.receipt["separatrix_saddle"]["fp64_theoretical_steps_per_bit"]
        chords = self.receipt["fp64_chord_bisection_and_blowup"]["chords"]
        self.assertEqual(
            set(chords.keys()),
            {"c1_to_c2", "signed_to_squared", "c1_to_squared", "signed_to_c2"},
        )
        for name, rep in chords.items():
            self.assertEqual(rep["bisection_bits"], 40)
            self.assertTrue(rep["bracket_width_le_2_neg20"], name)
            self.assertEqual(Q(rep["bracket_width_fraction"]), Q(1, 1 << 40))
            self.assertEqual(Q(rep["excluded_tube_width_fraction"]), Q(1, 1 << 20))
            self.assertEqual(rep["straddle_left_trace"]["basin"], 1)
            self.assertEqual(rep["straddle_right_trace"]["basin"], 2)
            # Every chord's separatrix crossing passes near the same saddle s*
            self.assertLess(rep["straddle_left_trace"]["min_saddle_dist"], 0.10, name)
            self.assertLess(rep["straddle_right_trace"]["min_saddle_dist"], 0.10, name)
            # Positive logarithmic entry-time blowup toward the separatrix
            slopes = rep["empirical_steps_per_bit_16_to_36"]
            self.assertGreater(slopes["right_macro"], 0.8 * theo_slope, name)
            self.assertLess(slopes["right_macro"], 1.2 * theo_slope, name)
            self.assertGreater(slopes["left_ball"], 0.0, name)

        diag_stitch = self.receipt["fp64_chord_bisection_and_blowup"][
            "diagnostic_outer_stitch"
        ]
        ok_d, errs_d = audit.verify_join_certificate(diag_stitch)
        self.assertTrue(ok_d, f"Diagnostic stitch failed: {errs_d}")

    def test_06_adversarial_forgeries_strictly_rejected(self) -> None:
        exact_join = self.receipt["exact_rational_certification"]["full_exact_join"]
        diag_join = self.receipt["fp64_chord_bisection_and_blowup"][
            "diagnostic_outer_stitch"
        ]
        adv = audit.run_adversarial_controls(exact_join, diag_join)
        self.assertTrue(adv["all_forgeries_rejected"])
        self.assertIn(
            "forged_uniform_join_bound",
            adv["controls"]["forged_understated_max_bound"]["errors"],
        )
        self.assertTrue(
            any(
                e.startswith("overlapping_opposite_basins:")
                for e in adv["controls"]["forged_overlapping_basin_labels"]["errors"]
            )
        )
        self.assertTrue(
            any(
                e.startswith("patch_intersects_separatrix_tube:")
                for e in adv["controls"]["forged_separatrix_interior_claim"]["errors"]
            )
        )
        self.assertTrue(
            any(
                e.startswith("invalid_exact_clearance:")
                for e in adv["controls"]["forged_negative_clearance"]["errors"]
            )
        )
        self.assertIn(
            "checkpoint_sha256_mismatch",
            adv["controls"]["forged_checkpoint_hash"]["errors"],
        )

    def test_07_all_depth_one_bit_compactification_table(self) -> None:
        tbl = self.receipt["all_depth_one_bit_compactification"]
        self.assertEqual(tbl["basin_label_bits"], 1)
        self.assertEqual(tbl["block_stride"], 24)
        self.assertEqual(tbl["uniform_entry_bound_T_max"], 1308)
        prev = None
        for row in tbl["rows"]:
            err = Q(row["one_bit_attractor_error_upper_fraction"])
            self.assertGreater(err, 0)
            if prev is not None:
                self.assertLess(err, prev)
            prev = err
        by_d = {r["extra_24_step_blocks_d"]: r for r in tbl["rows"]}
        self.assertGreater(by_d[64]["separation_to_error_ratio_lower_float"], 1e10)
        self.assertGreater(by_d[128]["separation_to_error_ratio_lower_float"], 1e14)

    def test_08_formal_receipt_axioms_and_hygiene(self) -> None:
        fr = self.formal_receipt
        self.assertTrue(fr["passed"])
        self.assertEqual(fr["lean_version"], "4.34.1")
        self.assertTrue(fr["zero_mathlib"])
        self.assertTrue(fr["zero_sorry_or_admit"])
        self.assertEqual(fr["audited_theorem_count"], len(formal_audit.AUDITED_THEOREMS))
        self.assertLessEqual(set(fr["distinct_axioms_used"]), formal_audit.ALLOWED_AXIOMS)

        src_info = formal_audit.scan_source(HERE / "SeparatrixLocus.lean")
        self.assertEqual(src_info["source_sha256"], fr["source_sha256"])
        self.assertFalse(any(src_info["forbidden_tokens"].values()))

        axioms_raw = (HERE / "formal_axioms.txt").read_bytes()
        self.assertEqual(
            hashlib.sha256(axioms_raw).hexdigest(), fr["formal_axioms_sha256"]
        )
        self.assertNotIn(b"sorryAx", axioms_raw)

        # Hygiene across all files in target directory: LF-only and zero local paths
        forbidden = (
            "C:" + chr(92) + "Users",
            "C:" + "/Users",
            "D:" + chr(92) + "chs-worktrees",
            "pat" + "ri",
        )
        for p in sorted(HERE.iterdir()):
            if p.is_file() and p.suffix in {".py", ".lean", ".json", ".txt", ".md"}:
                raw = p.read_bytes()
                self.assertNotIn(b"\r\n", raw, f"CRLF found in {p.name}")
                text = raw.decode("utf-8")
                for needle in forbidden:
                    self.assertNotIn(needle, text, f"Local path/user token in {p.name}")


if __name__ == "__main__":
    unittest.main()
