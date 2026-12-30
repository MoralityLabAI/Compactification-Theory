"""Deterministic CPU test suite for COMPACT-PFAFFIAN-TIGHT-02.

Verifies:
  1. Lean 4.35.0 source hygiene (`set_option autoImplicit false`, zero sorry/admit/axiom,
     all key theorems present, zero local absolute paths).
  2. Active-subspace Pfaffian bit-budget calculus matching `TightPfaffianCapacity.lean`.
  3. Real frozen RRC-25 GRU (`d=12`, SHA-256 `54f225f2...`) 2,000-start attractor census,
     Newton equilibrium census, global dark-fiber contraction splitting (`K_perp < 1`),
     direct dark-fiber Banach reconstruction `w*(u)`, and strictly monotone tightening ladder.
  4. Exact finite-precision quantization freezing audit (`0` violations across 36,000 state
     checks on RRC-25 + exact `#345` `sigmoid(6x-3)` INT4 100% freezing cliff).
  5. Real frozen LLM `dev`-split effective-rank & transition contraction reduction
     (`Nanbeige4.3-3B` `d=3072`, `Basil-1B` `d=2048`) and strict path-scrub hygiene.
"""
from __future__ import annotations

import json
import math
import os
from pathlib import Path
import re
import sys
import unittest

PKG_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = PKG_DIR.parents[1]
SRC_DIR = PKG_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import tight_pfaffian_census as tpc  # noqa: E402


class TestLeanFormalizationGuards(unittest.TestCase):
    def test_lean_source_hygiene_and_theorem_anchors(self) -> None:
        lean_path = PKG_DIR / "formal" / "TightPfaffianCapacity.lean"
        self.assertTrue(lean_path.exists())
        text = lean_path.read_text(encoding="utf-8")
        self.assertIn("set_option autoImplicit false", text)

        # Strip block and line comments before lexical audit
        no_block = re.sub(r"/-.*?-/", "", text, flags=re.S)
        no_comments = re.sub(r"--.*", "", no_block)
        self.assertIsNone(re.search(r"\bsorry\b", no_comments))
        self.assertIsNone(re.search(r"\badmit\b", no_comments))
        self.assertIsNone(re.search(r"^\s*axiom\b", no_comments, flags=re.M))
        self.assertIsNone(re.search(r"[A-Za-z]:[/\\](Users|nietzsche)", text))

        required_symbols = (
            "dark_fiber_fixed_point_injection",
            "dark_fiber_fixed_point_bijection",
            "split_pfaffian_capacity_collapse",
            "banach_discrete_fixed_point_exists_unique",
            "active_subspace_multiplicative_compression",
            "active_subspace_bit_savings",
            "active_subspace_rnn_bit_savings",
            "active_subspace_small_dim_exact_bits",
            "active_subspace_ladder_benchmarks",
            "convex_contraction_at_most_one_fixed_point",
            "contractive_cover_capacity_bound",
            "BallPackingCap",
            "ball_packing_capacity_bound",
            "euclidean_ball_packing_bound",
            "active_ball_packing_capacity_bound",
            "dark_fiber_plus_contractive_cover_bound",
            "contractive_cover_rrc25_practical_bits",
            "roundHalfUp_satisfies_half_ulp",
            "quantized_grid_freezing_threshold",
            "quantized_grid_escape_criterion",
            "global_grid_freezing_threshold",
            "lipschitz_drift_freezing_band",
            "nd_quantized_grid_freezing_threshold",
            "int4_vs_int8_sigmoid_freezing_cliff",
        )
        for sym in required_symbols:
            self.assertIn(sym, no_comments, f"Missing Lean symbol: {sym}")


class TestActiveSubspaceBitCalculus(unittest.TestCase):
    def test_exact_small_dims_and_lean_lower_bounds(self) -> None:
        self.assertEqual(tpc.khovanskii_gru_reduced_exact(1), 72)
        self.assertEqual(tpc.ceil_log2_int(72), 7)
        self.assertEqual(tpc.khovanskii_gru_reduced_exact(2), 937024)
        self.assertEqual(tpc.ceil_log2_int(937024), 20)
        self.assertEqual(tpc.khovanskii_gru_reduced_exact(3), 1 << 39)
        self.assertEqual(tpc.ceil_log2_int(1 << 39), 39)
        self.assertEqual(tpc.ceil_log2_int(tpc.khovanskii_gru_reduced_exact(4)), 64)
        self.assertEqual(tpc.ceil_log2_int(tpc.khovanskii_gru_reduced_exact(12)), 419)

        # Match exact Lean `active_subspace_ladder_benchmarks` constants
        self.assertEqual(tpc.gru_bit_savings_lower(1, 12), 319)
        self.assertEqual(tpc.gru_bit_savings_lower(2, 12), 310)
        self.assertEqual(tpc.gru_bit_savings_lower(3, 12), 297)
        self.assertEqual(tpc.gru_bit_savings_lower(4, 12), 280)
        self.assertEqual(tpc.gru_bit_savings_lower(4, 16), 516)
        self.assertEqual(tpc.gru_bit_savings_lower(4, 2048), 8394708)
        self.assertEqual(tpc.gru_bit_savings_lower(4, 3072), 18883540)

        tab = tpc.active_subspace_bit_table()
        for row in tab["ladder"]:
            self.assertGreaterEqual(row["exact_bits_saved"], row["lean_certified_min_bits_saved"])
            self.assertLess(row["active_gru_reduced_bits"], row["ambient_gru_reduced_bits"])


class TestRrc25TighteningAndQuantization(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.receipt_path = PKG_DIR / "receipts" / "gln_pfaffian_tight_02_receipt.json"
        cls.saved_raw = cls.receipt_path.read_text(encoding="utf-8")
        cls.saved = json.loads(cls.saved_raw)
        cls.gru = tpc.Rrc25Gru.load(REPO_ROOT)
        cls.fresh_rrc = tpc.run_rrc25_tightening_and_census(
            cls.gru, seed=cls.saved["seed"], n_starts=2000
        )

    def test_rrc25_receipt_deterministic_reproduction(self) -> None:
        self.assertEqual(self.gru.sha256, tpc.EXPECTED_RRC25_SHA256)
        self.assertEqual(self.saved["rrc25_gru_tightening_and_census"], self.fresh_rrc)

    def test_rrc25_2000_start_attractor_and_newton_census(self) -> None:
        fc = self.fresh_rrc["forward_orbit_attractor_census"]
        self.assertEqual(fc["n_attractors_found"], 2)
        self.assertEqual(sum(a["basin_count_of_2000"] for a in fc["attractors"]), 2000)
        p1, p2 = fc["attractors"]
        self.assertEqual(p1["label"], "p1_NOR04")
        self.assertEqual(p2["label"], "p2_NOR07")
        self.assertLess(p1["dist_to_nor04_center"], 1e-12)
        self.assertLess(p2["dist_to_nor07_center"], 1e-12)
        self.assertLess(p1["spectral_radius_DF"], 1.0)
        self.assertLess(p2["spectral_radius_DF"], 1.0)
        self.assertLess(p1["norm_DF_12step"], 0.93)
        self.assertLess(p2["norm_DF_24step"], 0.81)
        self.assertGreater(fc["inter_attractor_l2_distance_12d"], 5.02)

        nc = self.fresh_rrc["newton_full_equilibrium_census"]
        self.assertEqual(nc["n_attractors"], 2)
        self.assertGreaterEqual(nc["n_unstable_saddles"], 2)
        self.assertEqual(nc["n_total_equilibria_found"], nc["n_attractors"] + nc["n_unstable_saddles"])

    def test_rrc25_dark_fiber_contraction_and_banach_reconstruction(self) -> None:
        gdf = self.fresh_rrc["global_dark_fiber_splitting"]
        self.assertEqual(gdf["min_d_eff_uniform_cube2000_Dh_tilde"], 3)
        self.assertLessEqual(gdf["min_d_eff_uniform_orb50_Dh_tilde"], 2)
        sweep_d3 = [r for r in gdf["sweep"] if r["d_eff"] == 3][0]
        self.assertTrue(sweep_d3["uniform_dark_contraction_Dh_tilde_cube"])
        self.assertLess(sweep_d3["Dh_tilde_cube2000_max_K_perp"], 1.0)

        rec = self.fresh_rrc["dark_fiber_banach_reconstruction_d3"]
        self.assertLess(rec["p1_dark_fiber_error_l2"], 1e-12)
        self.assertLess(rec["p1_reduced_fixed_point_residual_l2"], 1e-12)
        self.assertLess(rec["p2_dark_fiber_error_l2"], 1e-12)
        self.assertLess(rec["p2_reduced_fixed_point_residual_l2"], 1e-12)
        self.assertLess(rec["random_200_active_coords_max_dark_residual"], 1e-12)
        self.assertGreater(rec["active_3d_separation_fraction_of_12d"], 0.95)

    def test_rrc25_strictly_monotone_tightening_ladder_and_local_cover(self) -> None:
        ladder = {r["tier"]: r for r in self.fresh_rrc["tightening_ladder"]}
        b_full = ladder["2a_pr345_ambient_full_gru"]["bit_budget_ceil_log2"]
        b_zred = ladder["2b_pr345_ambient_z_reduced"]["bit_budget_ceil_log2"]
        b_act3 = ladder["3a_active_subspace_pfaffian_global_d3"]["bit_budget_ceil_log2"]
        b_act2 = ladder["3b_active_subspace_pfaffian_orbit_d2"]["bit_budget_ceil_log2"]
        b_p12 = ladder["4a_local_ball_packing_ambient_12d_minkowski"]["bit_budget_ceil_log2"]
        b_p3 = ladder["4b_local_ball_packing_active_3d_minkowski"]["bit_budget_ceil_log2"]
        b_cov = ladder["4c_orbit_hull_contractive_cell_cover"]["bit_budget_ceil_log2"]
        b_emp = ladder["5_empirical_census_and_nor0708"]["bit_budget_ceil_log2"]

        self.assertEqual(b_zred, 419)
        self.assertEqual(b_act3, 39)
        self.assertEqual(b_act2, 20)
        self.assertEqual(b_cov, 1)
        self.assertEqual(b_emp, 1)
        self.assertGreater(b_full, b_zred)
        self.assertGreater(b_zred, b_act3)
        self.assertGreater(b_act3, b_act2)
        self.assertGreater(b_act2, b_p12)
        self.assertGreater(b_p12, b_p3)
        self.assertGreater(b_p3, b_cov)

        lcc = self.fresh_rrc["local_contraction_covering_and_packing"]
        self.assertEqual(lcc["block_contraction_coverage"]["F^48"]["orbit50_200_contractive_frac"], 1.0)
        self.assertGreater(lcc["step50_orbit_hull_within_r2_of_p1_p2_frac"], 0.99)

    def test_quantization_freezing_zero_lean_violations_and_sigmoid_cliff(self) -> None:
        qa = self.fresh_rrc["quantization_freezing_audit"]
        self.assertEqual(qa["total_lean_threshold_state_checks"], 36000)
        self.assertEqual(qa["total_lean_threshold_violations"], 0)

        # `#345` sigmoid(6x-3) INT4 100% freezing cliff vs INT8 escape
        cliff = qa["pr345_sigmoid_6x_minus_3_cliff"]
        self.assertLess(cliff["max_continuous_drift_on_0_1"], 0.07)
        self.assertGreater(cliff["lean_critical_T_for_100pct_freeze"], 7.0)
        self.assertLess(cliff["lean_critical_T_for_100pct_freeze"], 8.0)
        self.assertEqual(cliff["grids"]["T=7"]["frozen_points"], 64)
        self.assertEqual(cliff["grids"]["T=7"]["frozen_pct"], 100.0)
        self.assertTrue(cliff["grids"]["T=7"]["below_lean_100pct_freeze_threshold"])
        self.assertFalse(cliff["grids"]["T=127"]["below_lean_100pct_freeze_threshold"])
        self.assertEqual(cliff["grids"]["T=127"]["frozen_points"], 16)

        # RRC-25 step-200 orbits freeze 100% at INT4 (T=7, 8) and drop at higher precision
        orb200 = {r["quantizer"]: r for r in qa["rrc25_curves"]["orbit_step200_2000"]}
        self.assertEqual(orb200["INT4_T7"]["one_step_state_freeze_pct"], 100.0)
        self.assertEqual(orb200["INT4_T8"]["one_step_state_freeze_pct"], 100.0)
        self.assertLess(orb200["INT8_T127"]["one_step_state_freeze_pct"], 100.0)

        # Uniform cube quantized iteration traps hundreds of spurious fixed points even at BF16
        cube = {r["quantizer"]: r for r in qa["rrc25_curves"]["uniform_cube_2000"]}
        self.assertGreater(cube["INT4_T7"]["iter300_unique_spurious_quantized_fps"], 500)
        self.assertGreater(cube["INT8_T127"]["iter300_unique_spurious_quantized_fps"], 500)
        self.assertGreater(cube["BF16"]["iter500_unique_spurious_quantized_fps"], 200)


class TestLlmEffectiveRankAndHygiene(unittest.TestCase):
    def test_llm_dev_effective_rank_compression_and_optional_fresh_recheck(self) -> None:
        receipt_path = PKG_DIR / "receipts" / "gln_pfaffian_tight_02_receipt.json"
        saved = json.loads(receipt_path.read_text(encoding="utf-8"))
        llm = saved["llm_dev_effective_rank_reduction"]
        self.assertIn("nanbeige4.3_3b_H6", llm)
        self.assertIn("basil_1b_prefill_last", llm)

        nb = llm["nanbeige4.3_3b_H6"]
        self.assertEqual(nb["shape"], [400, 6, 3072])
        self.assertEqual(nb["split_tag"], "dev_split_only")
        self.assertLess(nb["raw_subspace"]["r_eff_roy_vetterli_entropy"], 5.0)
        self.assertLessEqual(nb["raw_subspace"]["svd_dim_95pct"], 8)

        ba = llm["basil_1b_prefill_last"]
        self.assertEqual(ba["shape"], [72, 6, 2048])
        self.assertEqual(ba["split_tag"], "dev_split_only")
        self.assertLess(ba["raw_subspace"]["r_eff_roy_vetterli_entropy"], 4.0)
        self.assertLessEqual(ba["raw_subspace"]["svd_dim_95pct"], 5)

        for entry in (nb, ba):
            D = entry["ambient_dim"]
            for row in entry["pfaffian_bit_compression"]:
                self.assertGreater(row["gru_bit_compression_pct"], 99.99)
                self.assertGreaterEqual(row["gru_bits_saved"], row["lean_certified_min_gru_bits_saved"])
                self.assertEqual(row["active_d_eff"] + row["dark_d_perp"], D)

        # If local external dev .npz paths are supplied via env vars, verify exact fresh equality!
        nb_env = os.environ.get("NB43_DEV_NPZ", "")
        ba_env = os.environ.get("BASIL_DEV_NPZ", "")
        if nb_env and Path(nb_env).exists() and ba_env and Path(ba_env).exists():
            fresh_all = tpc.run_full_census(
                REPO_ROOT,
                seed=saved["seed"],
                nb43_npz=Path(nb_env),
                basil_npz=Path(ba_env),
            )
            self.assertEqual(saved, fresh_all)

    def test_no_local_windows_paths_anywhere_in_package(self) -> None:
        pat = re.compile(r"[A-Za-z]:[/\\](Users|nietzsche|bonsai)", re.IGNORECASE)
        for p in PKG_DIR.rglob("*"):
            if p.is_file() and p.suffix in {".lean", ".py", ".json", ".md"}:
                txt = p.read_text(encoding="utf-8")
                self.assertIsNone(pat.search(txt), f"Local absolute path leaked in {p.name}")


if __name__ == "__main__":
    unittest.main()
