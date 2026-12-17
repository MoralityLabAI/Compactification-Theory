"""NOR-10C: unittest suite for Unseen-Input Basin Classification & 12D Separatrix
Curvature Audit on the frozen RRC-25 GRU and its Lean 4.34.1 formal core."""
from __future__ import annotations

from decimal import Decimal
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

from research.nor01_numerical_orbit_sketch import nor06_basin_survey as survey
from research.nor01_numerical_orbit_sketch import nor08_basin_partition as nor08
from research.nor10b_separatrix_locus import separatrix_audit as nor10b
from research.nor10c_heldout_separatrix import formal_audit
from research.nor10c_heldout_separatrix import heldout_audit as audit
from research.nor10c_heldout_separatrix import saddle_geometry as sg


class TestNOR10CHeldoutSeparatrix(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.sys_data = nor10b.load_locked_system()
        cls.geom = sg.compute_saddle_geometry(cls.sys_data, verify_fd_hessian=True)
        cls.receipt = json.loads((HERE / "receipt.json").read_text(encoding="utf-8"))
        cls.formal_receipt = json.loads(
            (HERE / "formal_receipt.json").read_text(encoding="utf-8")
        )

    def test_01_live_saddle_geometry_hessian_sylvester_and_invariance(self) -> None:
        s = self.geom["summary"]
        self.assertEqual(s, self.receipt["saddle_geometry"])
        self.assertLess(Q(s["exact_rational_one_step_residual_upper_fraction"]), Q(1, 10**29))
        self.assertLess(Decimal(s["hessian_80digit_fd_max_error"]), Decimal("1e-48"))
        self.assertLess(Decimal(s["right_eigenvector_residual"]), Decimal("1e-75"))
        self.assertLess(Decimal(s["left_eigenvector_residual"]), Decimal("1e-75"))
        self.assertLess(Decimal(s["sylvester_residual"]), Decimal("1e-75"))
        self.assertLess(Decimal(s["sylvester_symmetry_error"]), Decimal("1e-75"))
        self.assertLess(Decimal(s["jacobi_eigh_residual"]), Decimal("1e-42"))
        self.assertGreater(s["mu_u"], 1.61)
        self.assertLess(s["sylvester_contraction_ratio_rho2_over_mu"], 0.60)
        self.assertLess(s["phi1_at_c1"], -1.0)
        self.assertGreater(s["phi1_at_c2"], 1.0)
        self.assertEqual(len(s["principal_curvatures_sorted"]), 11)
        self.assertLess(s["max_curvature_signed"], -0.3)

        # Direct nonlinear 1-step invariance check: phi_2 drift is O(||y||^3) vs O(||y||^2)
        checks = {c["tangent_radius_exp"]: c for c in s["nonlinear_invariance_checks"]}
        self.assertGreater(checks[-3]["drift_reduction_factor"], 20000.0)
        self.assertGreater(checks[-4]["drift_reduction_factor"], 200000.0)
        self.assertGreater(checks[-5]["drift_reduction_factor"], 2000000.0)

    def test_02_live_nor08c_spot_check_matches_committed_receipt(self) -> None:
        ck = self.sys_data["checkpoint"]
        runtime = self.geom["runtime"]
        c1, c2 = self.sys_data["c1_f"], self.sys_data["c2_f"]

        cases = nor08.cohort(nor08.SAMPLES_PER_FAMILY)
        self.assertEqual(len(cases), 72)

        t0_near = t0_phi1 = t0_phi2 = t24_phi1 = 0
        for case in cases:
            h0, parity, _ = survey.prefix_hidden(case, ck)
            self.assertLess(parity, 1e-11)
            # Ground-truth basin via macro rollout (matches certified ball on all NOR-08C cases)
            b_true, _ = nor10b.classify_macro_fp64(h0, self.sys_data, max_steps=600)
            self.assertIn(b_true, (1, 2))
            if (1 if nor10b.dist_f(h0, c1) < nor10b.dist_f(h0, c2) else 2) == b_true:
                t0_near += 1
            p1, p2, _, _ = sg.eval_geometric_classifiers(h0, runtime)
            if (2 if p1 > 0.0 else 1) == b_true:
                t0_phi1 += 1
            if (2 if p2 > 0.0 else 1) == b_true:
                t0_phi2 += 1
            cur = list(h0)
            for _ in range(24):
                cur = nor10b.fp64_zero_step(cur, self.sys_data)
            p1_24, _, _, _ = sg.eval_geometric_classifiers(cur, runtime)
            if (2 if p1_24 > 0.0 else 1) == b_true:
                t24_phi1 += 1

        c08 = self.receipt["heldout_cohorts"]["nor08c_heldout_72"]
        d0 = c08["depth_sweep_all_cases"][0]
        d24 = next(r for r in c08["depth_sweep_all_cases"] if r["depth_t"] == 24)
        self.assertEqual(t0_near, d0["nearest_attractor_correct"])
        self.assertEqual(t0_phi1, d0["phi1_correct"])
        self.assertEqual(t0_phi2, d0["phi2_correct"])
        self.assertEqual(t24_phi1, 72)
        self.assertEqual(d24["phi1_correct"], 72)

    def test_03_all_three_heldout_cohorts_and_100pct_phi1_at_t24(self) -> None:
        ok, errs = audit.verify_heldout_receipt(self.receipt)
        self.assertTrue(ok, f"Committed receipt failed verification: {errs}")

        pooled = self.receipt["pooled_heldout_summary"]
        self.assertEqual(pooled["total_heldout_trajectories"], 432)
        self.assertTrue(pooled["all_cohorts_phi1_100pct_at_t24"])
        self.assertGreater(
            pooled["t0_phi1_accuracy"], pooled["t0_nearest_attractor_accuracy"] + 0.12
        )
        self.assertEqual(pooled["t24_phi1_accuracy"], 1.0)

        for cname, expected_n in (
            ("nor08c_heldout_72", 72),
            ("nor12b_fresh_288", 288),
            ("nor11_12_test_72", 72),
        ):
            crec = self.receipt["heldout_cohorts"][cname]
            self.assertEqual(crec["total_cases"], expected_n)
            self.assertEqual(crec["unresolved_count"], 0)
            self.assertLessEqual(crec["first_depth_phi1_reaches_100pct"], 24)
            by_t = {r["depth_t"]: r for r in crec["depth_sweep_all_cases"]}
            # phi_1 reaches 100% with tau*=0 and 100% coverage for all t >= 24
            for t in (24, 48, 96, 192):
                self.assertEqual(by_t[t]["phi1_accuracy"], 1.0, (cname, t))
                self.assertEqual(by_t[t]["phi1_tube_tau_star_zero_error"], 0.0, (cname, t))
                self.assertEqual(by_t[t]["phi1_tube_coverage"], 1.0, (cname, t))
                self.assertEqual(by_t[t]["phi1_tube_false_basin_outside"], 0, (cname, t))
            # Honest far-field negative finding: nearest_attractor & phi_2 still < 100% at t=192
            self.assertLess(by_t[192]["nearest_attractor_accuracy"], 1.0, cname)
            self.assertLess(by_t[192]["phi2_accuracy"], 1.0, cname)

    def test_04_local_vs_far_field_curvature_and_ghost_bottleneck(self) -> None:
        curv = self.receipt["local_vs_far_field_curvature"]
        # Canonical h_squared: phi_1 fails at t=0, phi_2 succeeds!
        hq = curv["canonical_points"]["h_squared"]
        self.assertEqual(hq["true_basin"], 2)
        self.assertFalse(hq["phi1_correct"])
        self.assertTrue(hq["phi2_correct"])

        # All 4 NOR-10B chord crossings: phi_2 improves accuracy by >= 2.9x
        for cname, rec in curv["nor10b_chord_crossings"].items():
            self.assertGreater(rec["phi2_error_reduction_factor"], 2.9, cname)
        self.assertGreater(
            curv["nor10b_chord_crossings"]["c1_to_c2"]["phi2_error_reduction_factor"], 10.0
        )

        # Local curved normal slices along v_curv: phi_2 wins strongly (270x -> 6x)
        slices = {row["tangent_radius_r"]: row for row in curv["local_curved_normal_slices"]}
        self.assertGreater(slices[0.05]["phi2_error_reduction_factor"], 250.0)
        self.assertGreater(slices[0.10]["phi2_error_reduction_factor"], 100.0)
        self.assertGreater(slices[0.20]["phi2_error_reduction_factor"], 50.0)
        self.assertGreater(slices[1.20]["phi2_error_reduction_factor"], 5.0)

        # Near-saddle entry-time scaling recovers ln(2)/ln(mu_u) = 1.4493 steps/bit
        ns = curv["near_saddle_entry_scaling"]
        theo = ns["theoretical_steps_per_bit"]
        self.assertAlmostEqual(ns["r_0_00_axis"]["phi1_slope_steps_per_bit"], theo, delta=0.15)
        self.assertAlmostEqual(ns["r_0_00_axis"]["phi2_slope_steps_per_bit"], theo, delta=0.15)
        # On curved slice r=0.20, phi_2 stays aligned deeper than phi_1
        self.assertGreater(
            ns["r_0_20_curved"]["phi2_correct_sign_count"],
            ns["r_0_20_curved"]["phi1_correct_sign_count"],
        )

        # Far-field saddle-node ghost bottleneck explains persistent t=192 NearC/phi_2 errors
        ghost = curv["far_field_ghost_bottleneck"]
        self.assertLess(ghost["min_one_step_velocity_norm"], 1e-3)
        self.assertGreater(ghost["dominant_jacobian_eigenvalue_at_bottleneck"], 0.99)
        self.assertTrue(ghost["exceeds_local_curvature_radius"])
        self.assertTrue(ghost["phi1_classifies_basin_1_correctly"])
        self.assertTrue(ghost["phi2_folds_back_to_wrong_sign"])
        self.assertTrue(ghost["nearest_attractor_fooled_by_c2_proximity"])

    def test_05_entry_time_scaling_honest_slope_comparison(self) -> None:
        # On unperturbed NOR-08C held-out orbits, -log2|phi_1| correlates strongly with T_macro
        # yet has empirical slope >> theoretical 1.4493 due to the far-field ghost channel.
        c08 = self.receipt["heldout_cohorts"]["nor08c_heldout_72"]
        by_t = {r["depth_t"]: r for r in c08["depth_sweep_all_cases"]}
        theo = self.receipt["saddle_geometry"]["theoretical_steps_per_bit"]
        s0 = by_t[0]["entry_time_scaling_macro"]["phi1_all_active"]
        s24 = by_t[24]["entry_time_scaling_macro"]["phi1_all_active"]
        s96 = by_t[96]["entry_time_scaling_macro"]["phi1_all_active"]
        self.assertGreater(s0["pearson_r"], 0.65)
        self.assertGreater(s24["pearson_r"], 0.85)
        self.assertGreater(s96["pearson_r"], 0.98)
        self.assertGreater(s0["slope_steps_per_bit"], 10.0 * theo)

    def test_06_adversarial_forgeries_strictly_rejected(self) -> None:
        adv = audit.run_adversarial_controls(self.receipt)
        self.assertTrue(adv["all_forgeries_rejected"])
        self.assertIn(
            "checkpoint_sha256_mismatch",
            adv["controls"]["forged_checkpoint_hash"]["errors"],
        )
        self.assertTrue(
            any(
                e.startswith("zero_tube_threshold_despite_phi1_errors:")
                for e in adv["controls"]["forged_zero_tube_threshold_with_errors"]["errors"]
            )
        )
        self.assertTrue(
            any(
                e.startswith("inflated_tube_coverage_with_errors:")
                for e in adv["controls"]["forged_inflated_coverage"]["errors"]
            )
        )
        self.assertIn(
            "invalid_phi1_attractor_signs",
            adv["controls"]["forged_phi1_sign_flip"]["errors"],
        )
        self.assertIn(
            "sylvester_residual_too_large",
            adv["controls"]["forged_sylvester_residual"]["errors"],
        )

    def test_07_formal_receipt_axioms_and_hygiene(self) -> None:
        fr = self.formal_receipt
        self.assertTrue(fr["passed"])
        self.assertEqual(fr["lean_version"], "4.34.1")
        self.assertTrue(fr["zero_mathlib"])
        self.assertTrue(fr["zero_sorry_or_admit"])
        self.assertEqual(fr["audited_theorem_count"], len(formal_audit.AUDITED_THEOREMS))
        self.assertLessEqual(set(fr["distinct_axioms_used"]), formal_audit.ALLOWED_AXIOMS)

        src_info = formal_audit.scan_source(HERE / "SaddleManifold.lean")
        self.assertEqual(src_info["source_sha256"], fr["source_sha256"])
        self.assertFalse(any(src_info["forbidden_tokens"].values()))

        axioms_raw = (HERE / "formal_axioms.txt").read_bytes()
        self.assertEqual(
            hashlib.sha256(axioms_raw).hexdigest(), fr["formal_axioms_sha256"]
        )
        self.assertNotIn(b"sorryAx", axioms_raw)

        # Hygiene across all files in target directory: LF-only and zero local paths/tokens
        forbidden = (
            "C:" + chr(92) + "Users",
            "C:" + "/Users",
            "D:" + chr(92) + "chs-worktrees",
            "D:" + "/chs-worktrees",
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
