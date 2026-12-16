"""AEG-02 comprehensive unit tests for exact algebraic verification, isolation, and economics."""
from __future__ import annotations

import copy
import json
from pathlib import Path
import tempfile
import unittest

from research.aeg02_algebraic_locus import algebraic_gym as gym
from research.aeg02_algebraic_locus import verifier as v


class AEG02Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.splits = {sp: gym.generate(sp) for sp in gym.SPLITS}
        cls.dev_pub, cls.dev_ref = cls.splits["development"]
        cls.dev_actions = [gym.act(c, "exact_certified") for c in cls.dev_pub]

    def test_three_disjoint_splits_total_144_balanced(self) -> None:
        total = 0
        seen: set[str] = set()
        for sp in gym.SPLITS:
            pub, ref = self.splits[sp]
            self.assertEqual(len(pub), 48)
            self.assertEqual(len(ref), 48)
            total += len(pub)
            fams = [c["family"] for c in pub]
            self.assertEqual(fams.count(v.FAMILY_VOJTA), 24)
            self.assertEqual(fams.count(v.FAMILY_TENSOR), 24)
            for fam, verdicts in v.VERDICTS_BY_FAMILY.items():
                for vd in verdicts:
                    cnt = sum(1 for r in ref if r["family"] == fam and r["expected_verdict"] == vd)
                    self.assertEqual(cnt, 12, f"{sp}/{fam}/{vd}")
            hashes = {r["instance_sha256"] for r in ref}
            self.assertEqual(len(hashes), 48)
            self.assertTrue(seen.isdisjoint(hashes), f"overlap involving {sp}")
            seen.update(hashes)
        self.assertEqual(total, 144)

    def test_public_observations_contain_no_referee_fields(self) -> None:
        forbidden = ("expected_verdict", "subtype", "naive_total_ops", "reward", "witness")
        for sp in gym.SPLITS:
            pub, _ = self.splits[sp]
            for challenge in pub:
                self.assertEqual(set(challenge), gym.PUBLIC_FIELDS)
                for key in forbidden:
                    self.assertNotIn(key, challenge)

    def test_all_four_policies_and_two_tier_routing_economics(self) -> None:
        totals = {pol: {"correct": 0, "eff": 0, "naive": 0, "sv": 0} for pol in gym.POLICIES}
        for sp in gym.SPLITS:
            pub, ref = self.splits[sp]
            for pol in gym.POLICIES:
                actions = [gym.act(c, pol) for c in pub]
                res = gym.score(
                    pub,
                    ref,
                    actions,
                    {"policy": pol},
                    expected_public_sha256=v.digest_canonical(pub),
                    expected_referee_sha256=v.digest_canonical(ref),
                )
                totals[pol]["correct"] += res["correct_count"]
                totals[pol]["eff"] += res["total_effective_ops"]
                totals[pol]["naive"] += res["total_naive_ops"]
                totals[pol]["sv"] += res["soundness_violations"]
        self.assertEqual(totals["exact_certified"]["correct"], 144)
        self.assertEqual(totals["selective_router"]["correct"], 144)
        self.assertEqual(totals["trusted_fallback"]["correct"], 144)
        self.assertEqual(totals["always_abstain"]["correct"], 0)
        for pol in gym.POLICIES:
            self.assertEqual(totals[pol]["sv"], 0, f"soundness violation in {pol}")
        # Two-tier selective router beats both full fallback and always-certify
        self.assertLess(totals["exact_certified"]["eff"], totals["trusted_fallback"]["eff"])
        self.assertLess(totals["selective_router"]["eff"], totals["exact_certified"]["eff"])

    def test_exceptional_locus_wronskian_vanishes_and_chebyshev_sharpness(self) -> None:
        cheb_count = 0
        except_count = 0
        for sp in gym.SPLITS:
            pub, ref = self.splits[sp]
            for c, r in zip(pub, ref):
                if c["family"] != v.FAMILY_VOJTA:
                    continue
                polys = c["instance"]["polys"]
                rad_r = len(polys) - 1
                if r["expected_verdict"] == "ON_EXCEPTIONAL_LOCUS":
                    except_count += 1
                    w_int = v.poly_wronskian_int(polys[:rad_r], v.OpCounter())
                    self.assertEqual(w_int, [], f"non-vanishing Wronskian on {sp}/{r['subtype']}")
                elif "chebyshev" in r["subtype"]:
                    cheb_count += 1
                    act = gym.act(c, "exact_certified")
                    w = act["witness"]
                    # Exact Mason-Stothers equality: max_deg + 1 == sum N^{(1)}
                    self.assertEqual(w["max_degree"] + 1, w["sum_truncated_degree"])
        self.assertEqual(cheb_count, 12)
        self.assertEqual(except_count, 36)

    def test_degenerate_rank1_and_rank2_on_vdet_are_classified_rank2_over_q(self) -> None:
        # Zero tensor, rank-1 tensor, and mode-u/v/w degenerate rank-2 tensors all have Det == 0 yet rank <= 2
        tensors = [
            [0, 0, 0, 0, 0, 0, 0, 0],
            [2, 4, 6, 12, 3, 6, 9, 18],      # rank 1: (2,3) x (1,3) x (1,2)
            [1, 2, 3, 5, 2, 4, 6, 10],       # mode-u rank 1 (row1 = 2*row0), full 2x2 slice => rank 2
            [1, 2, 2, 4, 3, 5, 6, 10],       # mode-v rank 1 => rank 2
            [1, 3, 2, 6, 4, 12, 5, 15],      # mode-w rank 1 => rank 2
        ]
        for t in tensors:
            self.assertEqual(v.cayley_hyperdet(t, v.OpCounter()), 0)
            vd, w, _ = v.solve_tensor_from_scratch(t)
            self.assertEqual(vd, "RANK2_OVER_Q")
            info, _ = v.verify_tensor_witness(t, vd, w)
            self.assertTrue(info["verified"])

    def test_adversarial_forgery_suite_rejects_all_controls(self) -> None:
        suite = gym.run_adversarial_forgery_suite()
        self.assertGreaterEqual(suite["total_controls"], 18)
        self.assertTrue(suite["all_rejected"])
        self.assertEqual(suite["false_acceptances"], 0)
        # Also verify grade() maps forged certify action to forged_witness_rejected (reward 0)
        forged = copy.deepcopy(self.dev_actions[0])
        forged["witness"]["quotient"] = []
        row = gym.grade(self.dev_pub[0], self.dev_ref[0], forged)
        self.assertEqual(row["grade_verdict"], "forged_witness_rejected")
        self.assertFalse(row["authorized"])
        self.assertFalse(row["correct"])

    def test_strict_canonical_parsers_reject_bool_float_and_noncanonical(self) -> None:
        for bad_int in (True, False, 1.0, "01", "-0", "+1", " 1", "1/2", None):
            with self.assertRaises(v.VerificationError):
                v.parse_canonical_int_str(bad_int)
        for bad_rat in (True, False, 0.5, "01", "-0", "+1", "2/4", "3/1", "1/-2", "0/1", "0/2", "1/0", "1/2/3"):
            with self.assertRaises(v.VerificationError):
                v.parse_canonical_rational_str(bad_rat)
        for bad_poly in ([True], [1.0], [1, 0], "1"):
            with self.assertRaises(v.VerificationError):
                v.parse_int_poly(bad_poly)
        for bad_tensor in ([True, 0, 0, 0, 0, 0, 0, 1], [1.0, 0, 0, 0, 0, 0, 0, 1], [1, 2, 3]):
            with self.assertRaises(v.VerificationError):
                v.parse_tensor(bad_tensor)

    def test_one_step_gym_isolation_and_reset_discipline(self) -> None:
        env = gym.AuthorizedExactAlgebraicGym(self.dev_pub, self.dev_ref)
        obs, info = env.reset(index=0)
        self.assertEqual(info["split"], "development")
        obs["instance"]["polys"][0][0] += 999999
        fresh, _ = env.reset(index=0)
        self.assertNotEqual(fresh["instance"]["polys"][0][0], obs["instance"]["polys"][0][0])
        _, reward, terminated, truncated, row = env.step(self.dev_actions[0])
        self.assertEqual(reward, 1)
        self.assertTrue(terminated)
        self.assertFalse(truncated)
        self.assertEqual(row["grade_verdict"], "true_certification")
        with self.assertRaisesRegex(v.VerificationError, "reset"):
            env.step(self.dev_actions[0])

    def test_export_run_score_cli_and_atomic_first_write(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            out_dir = Path(td)
            manifest = gym.export("train", out_dir)
            pub_path = out_dir / "public" / "train.json"
            first_bytes = pub_path.read_bytes()
            with self.assertRaises(FileExistsError):
                gym.export("train", out_dir)
            self.assertEqual(pub_path.read_bytes(), first_bytes)
            self.assertEqual(manifest["count"], 48)

            ans_path = out_dir / "answers.json"
            score_path = out_dir / "score.json"
            gym.main(["run", "--public", str(pub_path), "--policy", "selective_router", "--out", str(ans_path)])
            gym.main([
                "score",
                "--public", str(pub_path),
                "--referee", str(out_dir / "referee" / "train.json"),
                "--answers", str(ans_path),
                "--manifest", str(out_dir / "train.manifest.json"),
                "--out", str(score_path),
            ])
            scored = v.read_strict_json(score_path)
            self.assertEqual(scored["correct_count"], 48)
            self.assertEqual(scored["soundness_violations"], 0)

            # Reject NaN / Infinity / duplicate JSON keys
            bad_json = out_dir / "bad.json"
            for raw in ('{"x":NaN}', '{"x":Infinity}', '{"x":1,"x":2}'):
                bad_json.write_text(raw, encoding="utf-8")
                with self.assertRaises(v.VerificationError):
                    v.read_strict_json(bad_json)

    def test_deterministic_receipt_reproducible(self) -> None:
        r1 = gym.build_deterministic_receipt()
        r2 = gym.build_deterministic_receipt()
        self.assertEqual(v.canonical_json_bytes(r1), v.canonical_json_bytes(r2))
        self.assertEqual(r1["status"], "AEG02_EXACT_AUDIT_PASS")
        self.assertEqual(r1["total_tasks"], 144)
        self.assertTrue(all(r1["splits_disjoint"].values()))
        self.assertTrue(r1["adversarial_forgery_suite"]["all_rejected"])


if __name__ == "__main__":
    unittest.main()
