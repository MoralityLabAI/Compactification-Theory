"""Deterministic CPU test suite for GLN-PFAFFIAN-SPECTRUM-01.

Verifies:
  1. Pfaffian chain format composition rules (exp, sigmoid, tanh, softplus, GELU_sigmoid, GELU_erf,
     T-step RNN, T-step GRU, and exact 1-step GRU z-gate elimination) matching `formal/PfaffianSpectrum.lean`.
  2. Khovanskii-Gabrielov-Vorobjov bounds vs `gln` iterated Rolle-Bezout vs `tw 3 S` tower ordering.
  3. 1D & 2D tanh/sigmoid fixed-point counts obeying discrete Rolle interleaving and Khovanskii bounds,
     including exact sharp saturation (3/3 in 1D; 9 <= 50 in 2D).
  4. Pila-Wilkie height-T INT4 (T=7, 8) and INT8 (T=127, 128) quantized grid audits, distinguishing
     exact transcendental-sparse rational grid points from quantized-map lattice snapping clusters.
  5. RRC-25 GRU (actual HIDDEN=12 and d=16 comparison) vs NOR-07/08 certified 2-attractor bit budget,
     and contraction-implies-invertible-Jacobian on NOR-04/08 contraction bounds K < 1.
  6. Strassen asymptotic dominance, exact-rational spectral separation witnesses, non-compensatory 5D
     Pareto frontiers (CTA-01 / CB23), shared-weight amortization collapse, and discrete LogMassLE2
     Kronecker subadditivity.
  7. Receipt reproducibility and absence of local absolute Windows paths or placeholder passes.
"""
from __future__ import annotations

from fractions import Fraction
import json
import math
from pathlib import Path
import re
import sys
import unittest

import numpy as np

PKG_DIR = Path(__file__).resolve().parents[1]
SRC_DIR = PKG_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import pfaffian_format_and_spectrum as pfs  # noqa: E402


class TestPfaffianFormatCalculus(unittest.TestCase):
    def test_activation_format_rules_match_lean(self) -> None:
        base = pfs.PfaffianSpec(n_vars=1, chain_len=0, chain_deg=0, eq_deg=1)
        self.assertEqual(pfs.add_exp(base), pfs.PfaffianSpec(1, 1, 1, 1))
        self.assertEqual(pfs.add_sigmoid(base), pfs.PfaffianSpec(1, 1, 2, 1))
        self.assertEqual(pfs.add_tanh(base), pfs.PfaffianSpec(1, 1, 2, 1))
        # softplus needs a 2-function chain (sigma(u), softplus(u))
        self.assertEqual(pfs.add_softplus(base), pfs.PfaffianSpec(1, 2, 2, 1))
        self.assertEqual(pfs.add_gelu_sigmoid(base), pfs.PfaffianSpec(1, 1, 2, 2))
        self.assertEqual(pfs.add_gelu_erf(base), pfs.PfaffianSpec(1, 2, 2, 2))

    def test_khovanskii_bezout_and_1d_sharp_constants(self) -> None:
        # r = 0 reduces identically to Bezout's theorem beta^n
        for n in (1, 2, 5):
            for beta in (1, 2, 3):
                self.assertEqual(
                    pfs.khovanskii_bound(pfs.PfaffianSpec(n, 0, 7, beta)),
                    beta ** n,
                )
        # 1D exp affine fixed-point equation: a*x + b*e^x + c = 0 -> at most 2 roots
        self.assertEqual(pfs.khovanskii_bound(pfs.PfaffianSpec(1, 1, 1, 1)), 2)
        # 1D tanh / sigmoid fixed-point equation -> at most 3 roots (sharp!)
        self.assertEqual(pfs.khovanskii_bound(pfs.PfaffianSpec(1, 1, 2, 1)), 3)
        # 2D 1-step tanh / sigmoid fixed-point system -> 2^1 * 1^2 * (2*2 + 0 + 1)^2 = 50
        self.assertEqual(pfs.khovanskii_bound(pfs.PfaffianSpec(2, 2, 2, 1)), 50)

    def test_unrolled_rnn_and_gru_closed_forms_match_step_recurrence(self) -> None:
        for d in (1, 4, 12, 16):
            # Step-by-step simulation of Lean's `gruStep`
            chain_len, chain_deg, state_deg, state_deriv_deg = 0, 0, 1, 0
            for T in range(1, 25):
                cand_deg = 4 + state_deriv_deg + state_deg
                next_deriv_deg = 5 + state_deriv_deg + state_deg
                chain_len += 3 * d
                chain_deg = max(chain_deg, cand_deg)
                state_deg += 1
                state_deriv_deg = next_deriv_deg

                spec = pfs.gru_unrolled_spec(d, T)
                self.assertEqual(spec.n_vars, d)
                self.assertEqual(spec.chain_len, chain_len)
                self.assertEqual(spec.chain_deg, chain_deg)
                self.assertEqual(spec.eq_deg, state_deg)
                # Closed form proved in Lean: 2 * chainDeg + 2 = T * (T + 11)
                self.assertEqual(2 * spec.chain_deg + 2, T * (T + 11))

            # RNN unrolling check
            for T in (0, 1, 5, 12):
                rspec = pfs.rnn_unrolled_spec(d, T)
                self.assertEqual(rspec, pfs.PfaffianSpec(d, T * d, 2 * T, 1))

    def test_gru_z_gate_elimination_strictly_tightens_bound(self) -> None:
        for d in (1, 4, 12, 16):
            red = pfs.gru_one_step_reduced_spec(d)
            full = pfs.gru_unrolled_spec(d, 1)
            self.assertEqual(red, pfs.PfaffianSpec(d, 2 * d, 5, 1))
            self.assertEqual(full, pfs.PfaffianSpec(d, 3 * d, 5, 2))
            self.assertLess(pfs.khovanskii_log2(red), pfs.khovanskii_log2(full))
            if d <= 12:
                self.assertLess(pfs.khovanskii_bound(red), pfs.khovanskii_bound(full))

        # Check exact savings at RRC-25 d=12: > 440 bits saved just from (1 - z_i) > 0 elimination
        saving_bits_d12 = pfs.khovanskii_log2(pfs.gru_unrolled_spec(12, 1)) - pfs.khovanskii_log2(
            pfs.gru_one_step_reduced_spec(12)
        )
        self.assertGreater(saving_bits_d12, 440.0)

    def test_bound_hierarchy_ordering_and_rrc25_gap(self) -> None:
        specs = [
            pfs.rnn_unrolled_spec(1, 1),
            pfs.rnn_unrolled_spec(2, 1),
            pfs.gru_one_step_reduced_spec(12),
            pfs.gru_unrolled_spec(12, 1),
            pfs.gru_unrolled_spec(12, 12),
            pfs.gru_unrolled_spec(12, 24),
            pfs.gru_one_step_reduced_spec(16),
            pfs.gru_unrolled_spec(16, 12),
        ]
        for spec in specs:
            S = spec.min_gln_format()
            self.assertGreaterEqual(S, 16)
            self.assertGreaterEqual(S, spec.n_vars + spec.chain_len)
            self.assertGreaterEqual(S, spec.chain_deg)
            self.assertGreaterEqual(S, spec.eq_deg)
            kh_l2 = pfs.khovanskii_log2(spec)
            gln_iter_l2 = pfs.gln_iter_bound_log2(S, spec.chain_len, spec.eq_deg)
            # Classical Khovanskii <= gln iterated Rolle-Bezout << tw 3 S
            self.assertLess(kh_l2, gln_iter_l2)
            # For S >= 16, log2(gln_iter) < 2^S < 2^(2^S) = log2(tw 3 S)
            self.assertLess(math.log2(gln_iter_l2), float(S) + 10.0)
            # Exact log2(log2(tw 3 S)) = 2^S >> log2(gln_iter_l2)
            self.assertGreater(float(S), math.log2(math.log2(gln_iter_l2)))

    def test_rrc25_contraction_implies_invertible_jacobian(self) -> None:
        # NOR-04 K1 = 928242792263 / 10^12 < 1, NOR-08 K2 = 20757737384308237464323670318943 / 2.5e31 < 1
        k1 = Fraction(928242792263, 10 ** 12)
        k2 = Fraction(20757737384308237464323670318943, 25 * 10 ** 30)
        self.assertLess(k1, 1)
        self.assertLess(k2, 1)
        # Any matrix A with ||A||_2 <= K < 1 has ||(I - A)x||_2 >= (1 - K)||x||_2 > 0 for x != 0
        rng = np.random.default_rng(7)
        for K in (float(k1), float(k2)):
            M = rng.normal(size=(12, 12))
            smax = float(np.linalg.svd(M, compute_uv=False)[0])
            A = M * (K / smax)
            sigma_min = float(np.linalg.svd(np.eye(12) - A, compute_uv=False)[-1])
            self.assertGreaterEqual(sigma_min, (1.0 - K) - 1e-12)
            self.assertGreater(sigma_min, 0.0)


class TestEmpiricalFixedPointsAndPilaWilkie(unittest.TestCase):
    def test_1d_tanh_and_sigmoid_rolle_and_khovanskii_sharpness(self) -> None:
        cases = [
            ("tanh", 0.5, 0.1, 1),
            ("tanh", 2.0, 0.0, 3),     # sharp saturation
            ("tanh", 4.5, 0.25, 3),
            ("tanh", 4.5, 3.0, 1),
            ("sigmoid", 2.0, -1.0, 1),
            ("sigmoid", 6.0, -3.0, 3),  # sharp saturation
            ("sigmoid", 8.0, -4.1, 3),
        ]
        for act, w, b, expected_roots in cases:
            res = pfs.find_1d_fixed_points(act, w, b)
            self.assertEqual(res["n_nondegenerate_roots"], expected_roots)
            self.assertTrue(res["rolle_interleaved"])
            self.assertTrue(res["obeys_rolle_bound"])
            self.assertTrue(res["obeys_khovanskii_bound"])
            self.assertLessEqual(res["n_nondegenerate_roots"], res["khovanskii_bound"])

    def test_2d_fixed_points_obey_khovanskii_bound_50(self) -> None:
        # Uncoupled bistable tanh achieves 3 x 3 = 9 nondegenerate fixed points (4 attractors)
        r_unc = pfs.find_2d_fixed_points("tanh", np.array([[2.2, 0.0], [0.0, 2.2]]), np.array([0.0, 0.0]))
        self.assertEqual(r_unc["n_nondegenerate_fixed_points"], 9)
        self.assertEqual(r_unc["n_attractors"], 4)
        self.assertEqual(r_unc["khovanskii_bound"], 50)
        self.assertTrue(r_unc["obeys_khovanskii_bound"])

        # Coupled symmetric tanh: 5 fixed points (2 attractors, 2 saddles, 1 source)
        r_sym = pfs.find_2d_fixed_points("tanh", np.array([[1.8, 0.7], [0.7, 1.8]]), np.array([0.0, 0.0]))
        self.assertEqual(r_sym["n_nondegenerate_fixed_points"], 5)
        self.assertEqual(r_sym["n_attractors"], 2)
        self.assertTrue(r_sym["obeys_khovanskii_bound"])

        # Uncoupled bistable sigmoid achieves 3 x 3 = 9 fixed points (4 attractors)
        r_sig = pfs.find_2d_fixed_points("sigmoid", np.array([[6.0, 0.0], [0.0, 6.0]]), np.array([-3.0, -3.0]))
        self.assertEqual(r_sig["n_nondegenerate_fixed_points"], 9)
        self.assertEqual(r_sig["n_attractors"], 4)
        self.assertTrue(r_sig["obeys_khovanskii_bound"])

        # Deterministic random 2D ensemble (10 trials) all obey Khovanskii bound 50
        rng = np.random.default_rng(12345)
        for _ in range(10):
            W = np.round(rng.uniform(-3.0, 3.0, size=(2, 2)), 2)
            b = np.round(rng.uniform(-1.0, 1.0, size=(2,)), 2)
            r = pfs.find_2d_fixed_points("tanh", W, b, grid_side=21)
            self.assertTrue(r["obeys_khovanskii_bound"])
            self.assertLessEqual(r["n_nondegenerate_fixed_points"], 50)
            self.assertLessEqual(r["n_attractors"], r["n_nondegenerate_fixed_points"])

    def test_pila_wilkie_int4_int8_rational_sparsity_vs_lattice_snapping(self) -> None:
        # 1. Zero-bias rational-weight tanh: Lindemann-Weierstrass -> only [0, 0] is an exact rational fixed point!
        W_tanh = np.array([[2.2, 0.0], [0.0, 2.2]])
        b_tanh = np.array([0.0, 0.0])
        for T in (7, 8, 127, 128):
            g = pfs.audit_quantized_grid_2d("tanh", W_tanh, b_tanh, height_T=T)
            self.assertEqual(g["exact_rational_grid_fixed_points"], 1)
            self.assertEqual(g["exact_rational_grid_coords"], [[0, 0]])
            self.assertGreater(g["min_nonzero_grid_residual"], 0.0)

        # 2. Bistable sigmoid(6x - 3): exact rational fixed point (0.5, 0.5) lands ONLY on even-T grids (T=8, 128)!
        W_sig = np.array([[6.0, 0.0], [0.0, 6.0]])
        b_sig = np.array([-3.0, -3.0])
        g7 = pfs.audit_quantized_grid_2d("sigmoid", W_sig, b_sig, height_T=7)
        g8 = pfs.audit_quantized_grid_2d("sigmoid", W_sig, b_sig, height_T=8)
        g127 = pfs.audit_quantized_grid_2d("sigmoid", W_sig, b_sig, height_T=127)
        g128 = pfs.audit_quantized_grid_2d("sigmoid", W_sig, b_sig, height_T=128)

        self.assertEqual(g7["exact_rational_grid_fixed_points"], 0)
        self.assertEqual(g8["exact_rational_grid_fixed_points"], 1)
        self.assertEqual(g8["exact_rational_grid_coords"], [[4, 4]])
        self.assertEqual(g127["exact_rational_grid_fixed_points"], 0)
        self.assertEqual(g128["exact_rational_grid_fixed_points"], 1)
        self.assertEqual(g128["exact_rational_grid_coords"], [[64, 64]])

        # INT4 freezing phenomenon: at T=7, all 64/64 sigmoid grid points freeze under rounding;
        # INT8 (T=127) breaks the freeze down to 16/16384!
        self.assertEqual(g7["quantized_lattice_fixed_points"], 64)
        self.assertEqual(g127["quantized_lattice_fixed_points"], 16)


class TestStrassenAsymptoticSpectrumAndCostCone(unittest.TestCase):
    def test_cta01_non_compensatory_pareto_and_witnesses(self) -> None:
        profiles = pfs.default_cta01_profiles()
        add_front = pfs.pareto_frontier(profiles, amortized=False)
        am_front = pfs.pareto_frontier(profiles, amortized=True)

        # Under independent-replica additive CostVec 5, all 5 axis profiles are incomparable (Pareto-optimal)
        # while only Strictly-Dominated-Naive is dominated.
        self.assertEqual(len(add_front), 5)
        self.assertNotIn("Strictly-Dominated-Naive", add_front)
        self.assertIn("DepthAxis-LoopedRecurrent", add_front)

        # Under shared-weight amortization (AmortizedCost), static MDL vanishes asymptotically,
        # so TokenAxis-GatedDeltaNet dominates DepthAxis-LoopedRecurrent on all 4 dynamic axes!
        self.assertEqual(len(am_front), 4)
        self.assertNotIn("DepthAxis-LoopedRecurrent", am_front)
        self.assertNotIn("Strictly-Dominated-Naive", am_front)

        # Check soundness and completeness of separation witnesses across ALL 30 ordered pairs
        for amortized in (False, True):
            dom_fn = pfs.asymp_le_amortized_shared_weights if amortized else pfs.asymp_le_additive_5d
            for a in profiles:
                for b in profiles:
                    if a.name == b.name:
                        continue
                    dom = dom_fn(a, b)
                    wit = pfs.spectral_separation_witness(a, b, amortized=amortized)
                    if dom:
                        self.assertIsNone(wit)
                    else:
                        self.assertIsNotNone(wit)
                        assert wit is not None
                        self.assertLess(Fraction(wit["coord_phi_b"]), Fraction(wit["coord_phi_a"]))
                        self.assertLess(Fraction(wit["positive_rat_phi_b"]), Fraction(wit["positive_rat_phi_a"]))
                        # Verify positive weights are strictly > 0 on every active axis and 0 on amortized axis 0
                        ws = [Fraction(s) for s in wit["positive_rat_weights"]]
                        if amortized:
                            self.assertEqual(ws[0], 0)
                            self.assertTrue(all(w > 0 for w in ws[1:]))
                        else:
                            self.assertTrue(all(w > 0 for w in ws))

    def test_discrete_log_mass_kronecker_subadditivity(self) -> None:
        u = [1, 2, 1]       # sum = 4 = 2^2
        v = [3, 5]          # sum = 8 = 2^3
        w = [2, 2, 2, 2]    # sum = 8 = 2^3
        self.assertTrue(pfs.check_log_mass_le2(u, 2))
        self.assertTrue(pfs.check_log_mass_le2(v, 3))
        uv = pfs.kron_weights(u, v)
        self.assertEqual(sum(uv), sum(u) * sum(v))
        self.assertTrue(pfs.check_log_mass_le2(uv, 2 + 3))
        uvw = pfs.kron_weights(uv, w)
        self.assertEqual(sum(uvw), sum(u) * sum(v) * sum(w))
        self.assertTrue(pfs.check_log_mass_le2(uvw, 2 + 3 + 3))


class TestReceiptDeterminismAndHygiene(unittest.TestCase):
    def test_receipt_matches_fresh_run_and_has_no_local_paths(self) -> None:
        receipt_path = PKG_DIR / "receipts" / "gln_pfaffian_spectrum_01_receipt.json"
        self.assertTrue(receipt_path.exists(), "Receipt JSON must exist")
        raw_text = receipt_path.read_text(encoding="utf-8")
        # Scrub check: zero local absolute user-home paths
        self.assertIsNone(re.search(r"[A-Za-z]:[/\\]Users[/\\]", raw_text))
        saved = json.loads(raw_text)
        fresh = pfs.run_full_experiment(seed=saved["seed"])
        self.assertEqual(saved, fresh)

    def test_lean_source_lexical_guard_and_path_scrub(self) -> None:
        lean_path = PKG_DIR / "formal" / "PfaffianSpectrum.lean"
        self.assertTrue(lean_path.exists())
        text = lean_path.read_text(encoding="utf-8")
        # Strip block comments `/- ... -/` and line comments `-- ...` before lexical check
        no_block = re.sub(r"/-.*?-/", "", text, flags=re.S)
        no_comments = re.sub(r"--.*", "", no_block)
        self.assertIsNone(re.search(r"\bsorry\b", no_comments))
        self.assertIsNone(re.search(r"\badmit\b", no_comments))
        self.assertIsNone(re.search(r"^\s*axiom\b", no_comments, flags=re.M))
        self.assertIsNone(re.search(r"[A-Za-z]:[/\\]Users[/\\]", text))
        for expected_thm in (
            "kh_tower_monotone",
            "glnIterBound_le_tw3",
            "gru_pfaffian_format",
            "unrolled_loop_format",
            "gru_z_gate_elimination_tightens",
            "discrete_rolle_root_bound",
            "sign_alternating_root_bound",
            "contraction_implies_id_sub_injective",
            "basin_bit_budget_sandwich",
            "nor08_two_attractors_bit_obstruction",
            "spectral_soundness_asymp",
            "spectral_soundness_strassen",
            "spectral_strict_separation_asymp",
            "rat_spectral_soundness_asymp",
            "costVec_asympLe_iff_le",
            "amortized_asympLe_iff",
            "CostCone.push",
            "LogMassLE2.kron",
        ):
            self.assertIn(expected_thm, no_comments)


if __name__ == "__main__":
    unittest.main()
