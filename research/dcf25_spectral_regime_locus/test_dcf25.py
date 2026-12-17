#!/usr/bin/env python3
"""Unit and adversarial test suite for DCF-25 (Spectral-Regime Exceptional Locus Z)."""
from __future__ import annotations

import copy
import gzip
import json
import math
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RESEARCH = ROOT.parent
for rel in ("dcf14_width_routing", "dcf16_decision_curriculum"):
    p = str(RESEARCH / rel)
    if p not in sys.path:
        sys.path.insert(0, p)
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import curriculum16 as C16  # noqa: E402
import fg  # noqa: E402
from gen import make_problem  # noqa: E402
import regime_audit as RA  # noqa: E402
import spectral_cert as SC  # noqa: E402


class TestSpectralCertCore(unittest.TestCase):
    def test_factor_lipschitz_closed_forms(self) -> None:
        for e in (0.02, 0.10, 0.25, 0.45):
            for kind in ("xor", "agree"):
                t = fg.sensor_table(2, kind, 1, e)
                lip = SC.factor_lipschitz_upper(t, 0, 1)
                self.assertAlmostEqual(lip, 1.0 - 2.0 * e, places=12)
            t_and = fg.sensor_table(2, "and", 1, e)
            expected_and = (1.0 - 2.0 * e) / (1.0 + 2.0 * math.sqrt(e * (1.0 - e)))
            self.assertAlmostEqual(SC.factor_lipschitz_upper(t_and, 0, 1), expected_and, places=12)
            # 3-ary xor has exact upper bound 1 - 2e
            t_xor3 = fg.sensor_table(3, "xor", 0, e)
            self.assertAlmostEqual(SC.factor_lipschitz_upper(t_xor3, 0, 1), 1.0 - 2.0 * e, places=12)
            # 3-ary maj/and have tight closed form <= 1 - 2e
            t_maj3 = fg.sensor_table(3, "maj", 1, e)
            self.assertAlmostEqual(SC.factor_lipschitz_upper(t_maj3, 0, 1), expected_and, places=12)

        # Hard noiseless constraint has Lipschitz 1.0
        t_hard = fg.sensor_table(3, "xor", 1, 0.0)
        self.assertEqual(SC.factor_lipschitz_upper(t_hard, 0, 1), 1.0)

    def test_acyclic_high_degree_star_separates_nb_from_linf(self) -> None:
        """Mirrors Lean Theorem 19: star with strong edges fails rho_inf yet passes rho_nb."""
        n = 24
        scopes = [(0, i) for i in range(1, n)] + [(i,) for i in range(n)]
        tables = [fg.sensor_table(2, "agree", i % 2, 0.02) for i in range(1, n)] + [
            fg.sensor_table(1, "id", i % 2, 0.15) for i in range(n)
        ]
        prob = fg.Problem(n, scopes, tables, (0,))
        info = SC.certify_problem(prob)
        self.assertTrue(info["acyclic"])
        self.assertGreater(info["rho_inf"], 10.0)
        self.assertFalse(info["safe_rho_inf"])
        self.assertEqual(info["rho_nb"], 0.0)
        self.assertTrue(info["safe_rho_nb"])
        self.assertTrue(info["safe_rho_nb_cov"])
        ok, reason = SC.verify_contraction_certificate(
            prob, info["cert_nb"], require_readout_coverage=True
        )
        self.assertTrue(ok, reason)
        # BP must match exact VE on covered acyclic query
        p_ex = fg.variable_elimination(prob)["p"]
        p_bp = fg.loopy_bp(prob, max_iters=100, damping=0.5, tol=1e-9)["p"]
        self.assertAlmostEqual(p_ex, p_bp, places=5)

    def test_uncovered_readout_locus_detected_on_chain(self) -> None:
        """Cross-block parity readout on a chain is caught by Z_readout even though rho_nb = 0."""
        prob = fg.Problem(
            3,
            [(0, 1), (1, 2), (0,), (2,)],
            [
                fg.sensor_table(2, "agree", 1, 0.02),
                fg.sensor_table(2, "agree", 1, 0.02),
                fg.sensor_table(1, "id", 1, 0.45),
                fg.sensor_table(1, "id", 1, 0.45),
            ],
            (0, 2),
        )
        info = SC.certify_problem(prob)
        self.assertTrue(info["acyclic"])
        self.assertTrue(info["safe_rho_nb"])
        self.assertFalse(info["q_covered"])
        self.assertFalse(info["safe_rho_nb_cov"])
        # Confirm actual BP cross-block parity error is huge (> 0.35)!
        p_ex = fg.variable_elimination(prob)["p"]
        p_bp = fg.loopy_bp(prob, max_iters=100, damping=0.5, tol=1e-9)["p"]
        self.assertGreater(abs(p_ex - p_bp), 0.35)

    def test_asymmetric_cycle_separates_weighted_nb_from_unweighted(self) -> None:
        """Mirrors Lean Theorem 18: cyclic graph with rho_inf > 1 yet rho(M_NB) < 1."""
        scopes = [(0, 1), (1, 2), (2, 0), (0, 3), (0, 4), (0, 5), (0,)]
        tables = [
            fg.sensor_table(2, "agree", 1, 0.25),
            fg.sensor_table(2, "xor", 0, 0.25),
            fg.sensor_table(2, "agree", 1, 0.25),
            fg.sensor_table(2, "agree", 1, 0.04),
            fg.sensor_table(2, "agree", 0, 0.04),
            fg.sensor_table(2, "agree", 1, 0.04),
            fg.sensor_table(1, "id", 1, 0.15),
        ]
        prob = fg.Problem(6, scopes, tables, (0,))
        info = SC.certify_problem(prob)
        self.assertFalse(info["acyclic"])
        self.assertGreater(info["rho_inf"], 2.0)
        self.assertFalse(info["safe_rho_inf"])
        self.assertLess(info["rho_nb"], 0.7)
        self.assertTrue(info["safe_rho_nb_cov"])
        ok, reason = SC.verify_contraction_certificate(
            prob, info["cert_nb"], require_readout_coverage=True
        )
        self.assertTrue(ok, reason)

    def test_aposteriori_banach_bound_exact_threshold(self) -> None:
        """Verifies Lean Theorem 5 exact a posteriori threshold B vs B - 1."""
        prob = fg.Problem(
            3,
            [(0, 1), (1, 2), (2, 0), (0,)],
            [
                fg.sensor_table(2, "agree", 1, 0.32),
                fg.sensor_table(2, "agree", 1, 0.32),
                fg.sensor_table(2, "agree", 1, 0.32),
                fg.sensor_table(1, "id", 1, 0.15),
            ],
            (0,),
        )
        cert = SC.certify_problem(prob)["cert_nb"]
        delta_int = 250
        w_max = max(cert["w"])
        exact_b = SC.compute_aposteriori_bound_int(cert["num"], cert["den"], delta_int, w_max)
        ok_pass, _ = SC.verify_contraction_certificate(
            prob, cert, require_readout_coverage=True, delta_int=delta_int, claimed_bound_int=exact_b
        )
        ok_fail, reason = SC.verify_contraction_certificate(
            prob,
            cert,
            require_readout_coverage=True,
            delta_int=delta_int,
            claimed_bound_int=exact_b - 1,
        )
        self.assertTrue(ok_pass)
        self.assertFalse(ok_fail)
        self.assertTrue(reason.startswith("forged_aposteriori_bound"))


class TestAdversarialControls(unittest.TestCase):
    def test_all_12_adversarial_controls_rejected(self) -> None:
        adv = RA.run_adversarial_controls()
        self.assertEqual(adv["total_controls"], 12)
        self.assertTrue(adv["base_valid_cert_passed"])
        self.assertTrue(adv["all_rejected"])
        for ctrl in adv["controls"]:
            with self.subTest(control=ctrl["name"]):
                self.assertTrue(ctrl["rejected"], msg=f"Control failed: {ctrl}")
                self.assertFalse(ctrl["verifier_ok"])

    def test_extra_swapped_column_tampering_rejected(self) -> None:
        """Verifier also rejects swapping/duplicating matrix entries or bool-as-int tricks."""
        prob = fg.Problem(
            3,
            [(0, 1), (1, 2), (2, 0), (0,)],
            [
                fg.sensor_table(2, "agree", 1, 0.30),
                fg.sensor_table(2, "agree", 1, 0.30),
                fg.sensor_table(2, "agree", 1, 0.30),
                fg.sensor_table(1, "id", 1, 0.15),
            ],
            (0,),
        )
        cert = SC.certify_problem(prob)["cert_nb"]
        # Bool passed as weight (Python bool is subclass of int!) must be rejected
        bad_bool = copy.deepcopy(cert)
        bad_bool["w"][0] = True
        ok, reason = SC.verify_contraction_certificate(prob, bad_bool)
        self.assertFalse(ok)
        self.assertTrue(reason.startswith("non_positive_weight"))

        # Duplicate column entry must be rejected
        bad_dup = copy.deepcopy(cert)
        for row in bad_dup["rows_int"]:
            if row:
                row.append(row[0])
                break
        ok2, reason2 = SC.verify_contraction_certificate(prob, bad_dup)
        self.assertFalse(ok2)
        self.assertTrue(reason2.startswith("duplicate_column_entry"))


class TestCohortDAndRealSamples(unittest.TestCase):
    def test_cohort_d_double_dissociation_and_patch_join(self) -> None:
        graphs, cells = RA.build_double_dissociation_cohort()
        self.assertEqual(len(graphs), 36)
        self.assertEqual(len(cells), 72)
        by_fam = RA.summarize_by_family(graphs)

        # Narrow non-contractive Z: width=2, 0/12 certified safe
        z_fam = by_fam["narrow_noncontractive_Z"]
        self.assertEqual(z_fam["width_max"], 2)
        self.assertEqual(z_fam["safe_rho_nb_full"], 0)
        self.assertGreater(z_fam["rho_nb_min"], 1.0)

        # Wide contractive U: width >= 6, 12/12 certified safe, tiny error
        w_fam = by_fam["wide_contractive_U"]
        self.assertGreaterEqual(w_fam["width_min"], 6)
        self.assertEqual(w_fam["safe_rho_nb_full"], 12)
        self.assertLess(w_fam["safe_nb_full_max_solver_err"], 0.01)

        # Asymmetric NB-only U: 0/12 unweighted rho_inf, 12/12 weighted rho_nb
        a_fam = by_fam["asymmetric_nb_only_U"]
        self.assertEqual(a_fam["safe_rho_inf_full"], 0)
        self.assertEqual(a_fam["safe_rho_nb_full"], 12)

        # Patch inclusion invariant & zero false-safe on CHS-01 full cert
        for g in graphs:
            if g["safe_rho_inf"]:
                self.assertTrue(g["safe_rho_nb"])
        pols = RA.summarize_policies(cells, "p_sol")
        self.assertEqual(pols["chs01_rho_nb_full"]["decision_errors"], 0)
        self.assertGreater(pols["width_le_4"]["decision_errors"], 0)

    def test_real_dcf_sample_certificates(self) -> None:
        # 1. DCF-14 test wide weak_dense instance (width >= 10) certified safe by rho_nb
        d14 = json.loads((RESEARCH / "dcf14_width_routing/receipt14_test.json").read_text(encoding="utf-8"))
        wide_weak = [
            r
            for r in d14["records"]
            if r["verified"]
            and r["spec"]["family"] == "weak_dense"
            and r["features"]["width_min_fill"] >= 10
        ]
        self.assertTrue(wide_weak)
        certified_wide_count = 0
        for r in wide_weak[:5]:
            sp = r["spec"]
            prob = make_problem(sp["family"], sp["n"], sp["seed"], sp["noise"], sp["query_size"], sp["misspec"])
            info = SC.certify_problem(prob)
            if info["safe_rho_nb_cov"]:
                certified_wide_count += 1
                ok, reason = SC.verify_contraction_certificate(
                    prob, info["cert_nb"], require_readout_coverage=True
                )
                self.assertTrue(ok, reason)
        self.assertGreater(certified_wide_count, 0)

        # 2. DCF-24 wide sample lies in Z_spec (rho_nb > 1)
        recs24 = [
            json.loads(line)
            for line in gzip.open(RESEARCH / "dcf24_high_width/records24.jsonl.gz", "rt", encoding="utf-8")
        ]
        for rec in recs24[:5]:
            prob = C16.to_problem(rec)
            info = SC.certify_problem(prob)
            self.assertGreater(info["rho_nb"], 1.0)
            self.assertFalse(info["safe_rho_nb"])


class TestReceiptsAndHygiene(unittest.TestCase):
    def test_formal_and_empirical_receipts_pass(self) -> None:
        formal_path = ROOT / "formal_receipt.json"
        self.assertTrue(formal_path.exists())
        formal = json.loads(formal_path.read_text(encoding="utf-8"))
        self.assertEqual(formal["status"], "PASS")
        self.assertEqual(formal["lean_version"], "4.34.1")
        self.assertTrue(formal["pure_init_no_mathlib"])
        self.assertGreaterEqual(formal["audited_theorem_count"], 20)
        self.assertTrue(all(v == 0 for v in formal["forbidden_token_hits"].values()))
        self.assertTrue(set(formal["observed_axioms"]).issubset({"propext", "Classical.choice", "Quot.sound"}))

        receipt_path = ROOT / "receipt.json"
        self.assertTrue(receipt_path.exists())
        rec = json.loads(receipt_path.read_text(encoding="utf-8"))
        self.assertEqual(rec["status"], "PASS")
        self.assertTrue(all(rec["gates"].values()))
        self.assertEqual(rec["adversarial_controls"]["total_controls"], 12)
        self.assertTrue(rec["adversarial_controls"]["all_rejected"])

    def test_lf_endings_and_no_local_paths_or_tokens(self) -> None:
        # Assemble forbidden substrings dynamically so no literal triggers repo hygiene scans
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
        wf = RESEARCH.parent / ".github" / "workflows" / "dcf25-spectral-regime.yml"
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
