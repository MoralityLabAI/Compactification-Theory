#!/usr/bin/env python3
"""Deterministic unit tests for CGC-03 empirical precision-conditioning & tensor-locus audit."""
from __future__ import annotations

import json
from pathlib import Path
import sys
import unittest

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import audit  # noqa: E402
import audit_qwen06b_runs as exp_a  # noqa: E402
import train_conditioning_sweep as exp_b  # noqa: E402


class TestCGC03EmpiricalAudit(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.receipt = audit.build_receipt()

    def test_experiment_a_all_64_qwen06b_runs(self) -> None:
        a = self.receipt["experiment_a_qwen06b_64run_audit"]
        self.assertEqual(a["n_suites"], 10)
        self.assertEqual(a["n_runs"], 64)
        self.assertTrue(a["counting_bound_all_ok"])
        self.assertEqual(a["total_quantized_evaluations_checked"], 704)

        # Well-fit cohort: stored info does not explain knee, conditioning dominates independently
        wf = a["cohorts"]["well_fit_err_le_0p16"]
        self.assertEqual(wf["n_runs"], 26)
        self.assertLess(wf["univariate"]["info_bits"]["r2"], 0.02)
        self.assertLess(wf["univariate"]["bits_per_param"]["pearson_r"], -0.50)
        self.assertGreater(wf["univariate"]["half_log2_hessian_top"]["pearson_r"], 0.75)
        self.assertGreater(wf["univariate"]["wq50"]["pearson_r"], 0.80)
        self.assertLess(wf["univariate"]["log2_rank1e2_over_W"]["pearson_r"], -0.70)
        self.assertGreater(wf["multivariate"]["partial_half_log2_hess_given_info"]["pearson_r"], 0.75)
        self.assertGreater(wf["multivariate"]["partial_wq50_given_info_W"]["pearson_r"], 0.65)

        # All 64 runs: conditioning adds massive incremental R^2 over stored info
        all64 = a["cohorts"]["all_64_runs"]
        self.assertGreater(all64["multivariate"]["delta_r2_from_hess_over_info"], 0.35)
        self.assertGreater(all64["multivariate"]["partial_half_log2_hess_given_info_W"]["pearson_r"], 0.50)

        # Fixed-W deep-2/deep-3 placement control: info negatively correlated with knee, conditioning positive
        deep = a["cohorts"]["deep2_deep3_fixed_W_16384"]
        self.assertEqual(deep["n_runs"], 10)
        self.assertLess(deep["univariate"]["info_bits"]["pearson_r"], 0.0)
        self.assertGreater(deep["univariate"]["half_log2_hessian_top"]["spearman_rho"], 0.70)
        self.assertGreater(deep["univariate"]["wq50"]["spearman_rho"], 0.80)

        # Honest discrepancy records are explicitly preserved
        disc = a["honest_discrepancies"]
        self.assertEqual(len(disc["pred_typ_systematic_overprediction_top8"]), 8)
        self.assertTrue(
            all(x["actual_minus_pred_typ"] < 0 for x in disc["pred_typ_systematic_overprediction_top8"])
        )
        self.assertGreaterEqual(len(disc["low_hessian_margin_collapsed_high_knee_runs"]), 2)
        self.assertGreaterEqual(len(disc["near_chance_1bit_knee_artifacts"]), 1)

    def test_experiment_b_controlled_conditioning_sweep(self) -> None:
        b = self.receipt["experiment_b_controlled_cpu_sweep"]
        self.assertTrue(b["counting_bound_all_ok"])

        # Track B1: Bilinear probe near V(det) obeys ~0.8-1.0 bit/octave at constant 8 bits
        b1 = b["track_b1_bilinear_probe_adam"]
        self.assertTrue(b1["stored_info_constant_8_bits"])
        self.assertGreater(b1["knee_vs_log2_kappa_slope_k_ge_4"], 0.75)
        self.assertLess(b1["knee_vs_log2_kappa_slope_k_ge_4"], 1.15)
        self.assertGreater(b1["knee_vs_log2_kappa_pearson"], 0.90)
        self.assertGreater(b1["wq50_vs_log2_kappa_slope_k_ge_4"], 0.85)
        self.assertGreater(b1["log2_w_l2_vs_log2_kappa_slope_k_ge_4"], 0.90)

        # Track B2a: SwiGLU Gate LoRA forced into near-rank-1 subspace exhibits strong conditioning blowup
        b2a = b["track_b2a_swiglu_lora_near_singular"]
        self.assertGreater(b2a["knee_vs_log2_kappa_slope_k_ge_4"], 0.70)
        self.assertGreater(b2a["knee_vs_log2_kappa_slope_memorized_k8_to_k64"], 0.85)
        self.assertGreater(b2a["knee_vs_log2_kappa_pearson"], 0.85)
        self.assertGreater(b2a["rows"][-1]["mean_knee_bits"], b2a["rows"][0]["mean_knee_bits"] + 3.5)

        # Track B2b: Matched SwiGLU nonlinear escape control stays flat
        b2b = b["track_b2b_swiglu_lora_nonlinear_escape"]
        self.assertTrue(b2b["stored_info_constant_8_bits"])
        self.assertLess(abs(b2b["knee_vs_log2_kappa_slope_all"]), 0.15)
        self.assertLess(b2b["rows"][-1]["mean_knee_bits"], 3.0)

        # Track B3: Orthogonal kappa=1 capacity scaling (8x stored bits) has no precision blowup
        b3 = b["track_b3_orthogonal_capacity_control"]
        self.assertEqual(b3["info_growth_factor"], 8.0)
        self.assertLess(b3["knee_vs_log2_items_slope"], 0.35)
        self.assertLessEqual(b3["max_mean_knee_bits"], 3.0)

        # Track B4: Plain GD stalls in stored bits at high kappa
        b4_rows = b["track_b4_plain_gd_stall_control"]["rows"]
        self.assertEqual(b4_rows[0]["mean_info_bits"], 8.0)
        self.assertLess(b4_rows[-1]["mean_info_bits"], 2.0)

    def test_experiment_c_qwen4b_receipt_and_invariants(self) -> None:
        c = self.receipt["experiment_c_qwen4b_verification"]
        self.assertTrue(c["path_and_secret_scrub_ok"])
        self.assertEqual(c["model_id"], "Qwen/Qwen3-4B")
        self.assertEqual(c["layers_audited"], [16, 20, 25, 30, 35])
        self.assertLess(c["exact_rank3_strassen_max"], 1e-15)

        # Real Qwen3-4B layer-20 gate_proj shows strong excess near V(Det) and lower Strassen norm vs Gaussian
        self.assertGreater(c["layer20_gate_proj_near_V_Det_1e3_ratio_vs_gauss"], 2.5)
        self.assertLess(c["layer20_gate_proj_strassen_ratio_vs_gauss"], 0.55)

        # CP rank-2 quantization knee vs cancelling-summand amplitude obeys ~1.0 bit/octave
        for fam in ("swiglu_trilinear_L16_L35", "gate_proj_blocks_L16_L35"):
            chk = c["cp_rank2_checks"][fam]
            self.assertGreater(chk["q1_vs_q5_amp_ratio_factor"], 1.5)
            self.assertGreater(chk["log2_amp_vs_neg_log2_det_spearman"], 0.65)
            self.assertGreater(chk["knee_pf_vs_log2_amp_slope"], 0.85)
            self.assertLess(chk["knee_pf_vs_log2_amp_slope"], 1.15)
            self.assertGreater(chk["det_neg_vs_q5_8bit_err_factor"], 8.0)

        # Frozen Qwen3-4B layer-35 & layer-16 LoRA intervention: constant 128 bits, strong knee blowup
        l35 = c["frozen_qwen4b_lora_checks"]["layer_35"]
        l16 = c["frozen_qwen4b_lora_checks"]["layer_16"]
        self.assertEqual(l35["knee_k1"], 3)
        self.assertEqual(l35["knee_k256"], 8)
        self.assertGreater(l35["knee_vs_log2_kappa_slope_k_ge_4"], 0.80)
        self.assertEqual(l16["knee_k1"], 2)
        self.assertEqual(l16["knee_k256"], 10)
        self.assertGreater(l16["knee_vs_log2_kappa_slope_k_ge_4"], 0.90)

    def test_quantizer_and_determinism_and_scrub(self) -> None:
        # Quantizer symmetry and endpoints
        self.assertEqual(exp_b.quantize_vec([0.0, 0.0], 4), [0.0, 0.0])
        self.assertEqual(exp_b.quantize_vec([-4.0, 1.0, 4.0], 1), [-4.0, 4.0, 4.0])

        # Stored receipt.json matches live recomputation byte-for-byte
        stored = json.loads((HERE / "receipt.json").read_text(encoding="utf-8"))
        self.assertEqual(stored, self.receipt)

        # Verify zero CRLF and zero local paths/tokens across all files in cgc03 deliverable
        wf = REPO_ROOT / ".github/workflows/cgc03-empirical-conditioning.yml"
        files = [p for p in HERE.iterdir() if p.is_file()] + ([wf] if wf.exists() else [])
        bad_patterns = (
            "c:" + "\\users",
            "d:" + "\\",
            "pa" + "tri",
            "gh" + "p_",
            "h" + "f_",
        )
        for p in files:
            raw = p.read_bytes()
            self.assertNotIn(b"\r\n", raw, f"CRLF detected in {p.name}")
            low = raw.decode("utf-8").lower()
            for bad in bad_patterns:
                self.assertNotIn(bad, low, f"Forbidden string {bad!r} in {p.name}")


if __name__ == "__main__":
    unittest.main()
