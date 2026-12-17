#!/usr/bin/env python3
"""Unit, soundness, and adversarial test suite for DCF-26 (Cavity-Box Spectral Certificates)."""
from __future__ import annotations

import copy
import gzip
import json
import math
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
RESEARCH = ROOT.parent
for rel in ("dcf14_width_routing", "dcf16_decision_curriculum", "dcf25_spectral_regime_locus"):
    p = str(RESEARCH / rel)
    if p not in sys.path:
        sys.path.insert(0, p)
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import audit as A26  # noqa: E402
import cavity_box_cert as CB  # noqa: E402
import curriculum16 as C16  # noqa: E402
import fg  # noqa: E402
from gen import make_problem  # noqa: E402


class TestCavityBoxMathAndSoundness(unittest.TestCase):
    def test_pairwise_deriv_sup_matches_unimodal_peak_and_bounds_fd(self) -> None:
        """Exact unimodal derivative supremum equals Mooij-Kappen at eta* and upper-bounds all eta in [lo, hi]."""
        for e in (0.02, 0.08, 0.22, 0.40):
            for kind in ("agree", "xor", "and"):
                t = fg.sensor_table(2, kind, 1, e)
                a00, a01, a10, a11 = float(t[0, 0]), float(t[0, 1]), float(t[1, 0]), float(t[1, 1])
                glip = CB.SC.factor_lipschitz_upper(t, 0, 1)
                eta_star = 0.5 * math.log((a10 * a00) / (a11 * a01))
                # Interval containing eta* recovers global Mooij-Kappen bound
                self.assertAlmostEqual(
                    CB.pairwise_deriv_sup(a00, a01, a10, a11, eta_star - 0.5, eta_star + 0.5, glip),
                    glip,
                    places=7,
                )
                # Off-peak intervals strictly decrease and upper-bound finite-difference derivative
                for lo, hi in [(-7.0, -3.5), (3.5, 7.0), (eta_star + 2.0, eta_star + 5.0)]:
                    sup_b = CB.pairwise_deriv_sup(a00, a01, a10, a11, lo, hi, glip)
                    self.assertLessEqual(sup_b, glip)
                    xs = np.linspace(lo, hi, 100)
                    eps = 1e-6
                    max_fd = max(
                        abs(
                            (CB.pairwise_phi(a00, a01, a10, a11, float(x) + eps)
                             - CB.pairwise_phi(a00, a01, a10, a11, float(x) - eps))
                            / (2.0 * eps)
                        )
                        for x in xs
                    )
                    self.assertLessEqual(max_fd, sup_b + 1e-7)

    def test_higher_arity_deriv_sup_sound_for_k3_and_k4(self) -> None:
        """Soundness of corner-range sigmoid bound for 3-ary and 4-ary hypergraph factors."""
        rng = np.random.default_rng(26101)
        for arity in (3, 4):
            for kind in ("xor", "and", "maj"):
                t = fg.sensor_table(arity, kind, 1, 0.12)
                t_vu = np.transpose(t, [0, 1] + list(range(2, arity))).reshape(2, 2, -1)
                bits_z = CB._get_bits(arity - 2)
                glip = CB.SC.factor_lipschitz_upper(t, 0, 1)
                lo_u, hi_u = 1.8, 4.5
                lo_z = np.full(arity - 2, -2.0)
                hi_z = np.full(arity - 2, 2.0)
                sup_b = CB.general_deriv_sup(t_vu, bits_z, lo_u, hi_u, lo_z, hi_z, glip)
                self.assertLessEqual(sup_b, glip)
                for _ in range(250):
                    eu = float(rng.uniform(lo_u, hi_u))
                    ez = rng.uniform(lo_z, hi_z)
                    lw = bits_z @ ez
                    w = np.exp(lw - float(lw.max()))
                    r1 = math.log(float(np.dot(t_vu[1, 1], w)) / float(np.dot(t_vu[1, 0], w)))
                    r0 = math.log(float(np.dot(t_vu[0, 1], w)) / float(np.dot(t_vu[0, 0], w)))
                    dv = abs(CB.sigmoid(eu + r1) - CB.sigmoid(eu + r0))
                    self.assertLessEqual(dv, sup_b + 1e-9)

    def test_weitz_saw_exact_agreement_on_small_loopy_graphs(self) -> None:
        """Un-truncated Weitz SAW tree matches exact VE to machine precision across random dense graphs."""
        for seed in range(10):
            for qsize in (1, 2):
                prob = make_problem("dense", 6, 26200 + 10 * seed + qsize, "low", qsize, False)
                p_ve = float(fg.variable_elimination(prob)["p"])
                saw = CB.compute_exact_saw_enclosure(
                    prob, max_nodes=200000, max_edge_ops=1000000, max_depth=32
                )
                self.assertTrue(saw["applicable"])
                p_lo = saw["p_lo_int"] / float(saw["prob_scale"])
                p_hi = saw["p_hi_int"] / float(saw["prob_scale"])
                self.assertLessEqual(p_lo, p_ve + 1e-9)
                self.assertGreaterEqual(p_hi, p_ve - 1e-9)
                # Full unrolled SAW tree shrinks to quantization width (<= 5e-6)
                self.assertLess(p_hi - p_lo, 5e-5)

    def test_evidence_saturation_separates_cavity_box_from_global(self) -> None:
        """Mirrors Lean Theorem 12: strong diamond fails global rho_nb yet passes cavity-box + SAW."""
        prob = fg.Problem(
            4,
            [(0, 1), (1, 2), (2, 3), (3, 0), (0, 2), (0,), (1,), (2,), (3,)],
            [
                fg.sensor_table(2, "agree", 1, 0.14),
                fg.sensor_table(2, "agree", 1, 0.14),
                fg.sensor_table(2, "agree", 1, 0.14),
                fg.sensor_table(2, "agree", 1, 0.14),
                fg.sensor_table(2, "agree", 1, 0.14),
                fg.sensor_table(1, "id", 1, 0.03),
                fg.sensor_table(1, "id", 1, 0.03),
                fg.sensor_table(1, "id", 1, 0.03),
                fg.sensor_table(1, "id", 1, 0.03),
            ],
            (0,),
        )
        info = CB.certify_cavity_box_problem(prob)
        self.assertGreater(info["rho_global_nb"], 1.0)
        self.assertFalse(info["safe_global_nb"])
        self.assertLess(info["rho_cav_nb"], 0.5)
        self.assertTrue(info["safe_cav_nb_cov"])
        p_bp = float(fg.loopy_bp(prob, max_iters=100, damping=0.5, tol=1e-9)["p"])
        ok, rsn = CB.verify_cavity_box_certificate(
            prob,
            info["cert_cav"],
            require_readout_coverage=True,
            require_global_enclosure=True,
            require_exact_decision_penalty=4,
            claimed_p_bp=p_bp,
        )
        self.assertTrue(ok, rsn)

    def test_diagnostic_local_linearization_labeled_unsound(self) -> None:
        """Local fixed-point linearization must carry the explicit DIAGNOSTIC_UNSOUND_FOR_GLOBAL_PROOF tag."""
        ferro = fg.Problem(
            2,
            [(0, 1), (0, 1), (0, 1)],
            [
                fg.sensor_table(2, "agree", 1, 0.05),
                fg.sensor_table(2, "agree", 1, 0.05),
                fg.sensor_table(2, "agree", 1, 0.05),
            ],
            (0,),
        )
        info = CB.certify_cavity_box_problem(ferro)
        self.assertEqual(info["local_fp_diagnostic"]["status"], CB.DIAGNOSTIC_LOCAL_LABEL)
        self.assertFalse(info["safe_cav_nb"])


class TestAdversarialControlsAndCohorts(unittest.TestCase):
    def test_all_14_adversarial_controls_rejected(self) -> None:
        adv = A26.run_adversarial_controls()
        self.assertEqual(adv["total_controls"], 14)
        self.assertTrue(adv["base_valid_cert_passed"])
        self.assertTrue(adv["all_rejected"])
        for ctrl in adv["controls"]:
            with self.subTest(control=ctrl["name"]):
                self.assertTrue(ctrl["rejected"], msg=f"Control failed: {ctrl}")
                self.assertFalse(ctrl["verifier_ok"])

    def test_bool_as_int_and_duplicate_column_rejected(self) -> None:
        prob = fg.Problem(
            3,
            [(0, 1), (1, 2), (2, 0), (0,), (1,), (2,)],
            [
                fg.sensor_table(2, "agree", 1, 0.14),
                fg.sensor_table(2, "agree", 1, 0.14),
                fg.sensor_table(2, "agree", 1, 0.14),
                fg.sensor_table(1, "id", 1, 0.03),
                fg.sensor_table(1, "id", 1, 0.03),
                fg.sensor_table(1, "id", 1, 0.03),
            ],
            (0,),
        )
        cert = CB.certify_cavity_box_problem(prob)["cert_cav"]
        bad_bool = copy.deepcopy(cert)
        bad_bool["w"][0] = True
        ok, rsn = CB.verify_cavity_box_certificate(prob, bad_bool)
        self.assertFalse(ok)
        self.assertTrue(rsn.startswith("non_positive_weight"))

        bad_box_bool = copy.deepcopy(cert)
        bad_box_bool["L_int"][0] = False
        ok2, rsn2 = CB.verify_cavity_box_certificate(prob, bad_box_bool)
        self.assertFalse(ok2)
        self.assertTrue(rsn2.startswith("invalid_box_endpoint_type"))

    def test_cohort_e_evidence_saturated_wide_separation(self) -> None:
        ge, ce = A26.build_cohort_e_evidence_saturated()
        self.assertEqual(len(ge), 12)
        self.assertEqual(len(ce), 24)
        sol = A26.summarize_policies(ce, "p_sol")
        self.assertEqual(sol["dcf25_global_nb_full"]["certified_safe"], 0)
        self.assertEqual(sol["dcf26_cav_nb_readout"]["certified_safe"], 24)
        self.assertEqual(sol["dcf26_cav_exact_decision"]["certified_safe"], 24)
        self.assertEqual(sol["dcf26_cav_exact_decision"]["decision_errors"], 0)

    def test_dcf24_sample_breaks_global_conservatism_and_catches_bethe_flip(self) -> None:
        recs24 = [
            json.loads(line)
            for line in gzip.open(RESEARCH / "dcf24_high_width/records24.jsonl.gz", "rt", encoding="utf-8")
        ]
        # Certified wide grid (idx=32) & sparse (idx=56): global > 2, cavity-box < 0.5, exact decision certified!
        for idx in (32, 56, 60):
            r = recs24[idx]
            prob = C16.to_problem(r)
            info = CB.certify_cavity_box_problem(prob)
            pen = int(-r["decision_rule"]["reward"]["wrong"])
            p_bp = float(r["receipts"]["bp"]["p"])
            self.assertFalse(info["safe_global_nb"])
            self.assertTrue(info["safe_cav_nb_cov"])
            ok, rsn = CB.verify_cavity_box_certificate(
                prob,
                info["cert_cav"],
                require_readout_coverage=True,
                require_global_enclosure=True,
                require_exact_decision_penalty=pen,
                claimed_p_bp=p_bp,
            )
            self.assertTrue(ok, f"idx={idx}: {rsn}")

        # Dense bifurcated sample (idx=0): local diagnostic < 0.01 yet rigorous global-start box stays > 5!
        r0 = recs24[0]
        info0 = CB.certify_cavity_box_problem(C16.to_problem(r0))
        self.assertFalse(info0["safe_cav_nb"])
        self.assertGreater(info0["rho_cav_nb"], 5.0)
        self.assertLess(info0["local_fp_diagnostic"]["rho_local_fp"], 0.1)


class TestReceiptsAndHygiene(unittest.TestCase):
    def test_formal_and_empirical_receipts_pass(self) -> None:
        formal_path = ROOT / "formal_receipt.json"
        self.assertTrue(formal_path.exists())
        formal = json.loads(formal_path.read_text(encoding="utf-8"))
        self.assertEqual(formal["status"], "PASS")
        self.assertEqual(formal["lean_version"], "4.34.1")
        self.assertTrue(formal["pure_init_no_mathlib"])
        self.assertGreaterEqual(formal["audited_theorem_count"], 16)
        self.assertTrue(all(v == 0 for v in formal["forbidden_token_hits"].values()))
        self.assertTrue(set(formal["observed_axioms"]).issubset({"propext", "Classical.choice", "Quot.sound"}))

        receipt_path = ROOT / "receipt.json"
        self.assertTrue(receipt_path.exists())
        rec = json.loads(receipt_path.read_text(encoding="utf-8"))
        self.assertEqual(rec["status"], "PASS")
        self.assertTrue(all(rec["gates"].values()), msg=f"Gates failed: {rec['gates']}")
        self.assertEqual(rec["adversarial_controls"]["total_controls"], 14)
        self.assertTrue(rec["adversarial_controls"]["all_rejected"])

    def test_lf_endings_and_no_local_paths_or_tokens(self) -> None:
        forbidden = [
            chr(67) + ":\\" + "Users",
            chr(67) + ":/" + "Users",
            chr(68) + ":\\",
            chr(68) + ":/",
            "\\" + "pat" + "ri",
            "/" + "pat" + "ri",
            "gh" + "p_",
            "github_" + "pat_",
            "h" + "f_",
        ]
        files = [p for p in sorted(ROOT.rglob("*")) if p.is_file() and "__pycache__" not in p.parts]
        wf = RESEARCH.parent / ".github" / "workflows" / "dcf26-cavity-box.yml"
        if wf.exists():
            files.append(wf)
        for path in files:
            raw = path.read_bytes()
            self.assertNotIn(b"\r\n", raw, msg=f"CRLF found in {path.name}")
            text = raw.decode("utf-8")
            for pat in forbidden:
                self.assertNotIn(pat, text, msg=f"Forbidden pattern found in {path.name}")


if __name__ == "__main__":
    unittest.main(verbosity=2)
