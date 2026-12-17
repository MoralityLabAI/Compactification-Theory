"""Unit tests and independent audit checks for FC-15 (Neural Provers & NPU LLM Prover)."""
from __future__ import annotations

import copy
import json
from pathlib import Path
import tempfile
import unittest

from research.refutation_bench.fc14 import benchmark as B
from research.refutation_bench.fc14 import curriculum as C
from research.refutation_bench.fc14 import verifier as V
from research.refutation_bench.fc15 import audit_npu_receipt as AUD
from research.refutation_bench.fc15 import manifest as MAN
from research.refutation_bench.fc15 import neural_prover as NP
from research.refutation_bench.fc15 import npu_prover as NPU


HERE = Path(__file__).resolve().parent


class TestExperimentANeuralProvers(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.tasks = C.build_corpus()
        cls.train_tasks = [t for t in cls.tasks if t["split"] == "train"]

    def test_fixed_point_mlp_deterministic_and_zero_false_certs(self) -> None:
        m1 = NP.ExactFixedPointMLPPolicy(hidden_dim=32, seed=1501)
        m2 = NP.ExactFixedPointMLPPolicy(hidden_dim=32, seed=1501)
        st1 = m1.train(self.train_tasks, epochs=6)
        st2 = m2.train(self.train_tasks, epochs=6)
        self.assertEqual(st1, st2)
        self.assertEqual(m1.W_s_col, m2.W_s_col)
        self.assertEqual(m1.W_a_col, m2.W_a_col)
        self.assertEqual(m1.v, m2.v)

        # Verify single-pass max_budget=16 matches direct budget=4 and budget=8 runs
        sample = [self.tasks[0], self.tasks[96], self.tasks[144], self.tasks[180]]
        for t in sample:
            r16 = m1.run(t, 16)
            if r16["solved"]:
                self.assertEqual(r16["polarity"], t["gold_label"])
            for K in (4, 8):
                rk = m1.run(t, K)
                self.assertEqual(rk["solved"], r16["solved"] and r16["steps"] <= K)
                if rk["solved"]:
                    self.assertEqual(rk["polarity"], t["gold_label"])
                    self.assertEqual(rk["steps"], r16["steps"])

    def test_learned_symbolic_rel_closes_ood_gap_strictly_from_train(self) -> None:
        rel = NP.LearnedSymbolicRelPolicy()
        stats = rel.train(self.train_tasks)
        self.assertEqual(stats["train_tasks"], 96)
        self.assertGreater(stats["nonzero_weights"], 0)
        for t in self.tasks:
            out = rel.run(t, 4)
            self.assertTrue(out["solved"], f"learned_symbolic_rel failed {t['task_id']} at K=4")
            self.assertEqual(out["polarity"], t["gold_label"])
            self.assertLessEqual(out["steps"], 4)


class TestExperimentBNpuProverAndAudit(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.tasks = C.build_corpus()

    def test_stratified_slice_balance_and_no_train_leakage(self) -> None:
        for per_split in (12, 16):
            sl = NPU.select_stratified_slice(self.tasks, per_split=per_split)
            self.assertEqual(len(sl), 3 * per_split)
            self.assertEqual(len({t["task_id"] for t in sl}), len(sl))
            for t in sl:
                self.assertNotEqual(t["split"], "train")
            for sp in NPU.NPU_SPLITS:
                sub = [t for t in sl if t["split"] == sp]
                self.assertEqual(len(sub), per_split)
                self.assertEqual(sum(1 for t in sub if t["gold_label"] == "positive"), per_split // 2)
                self.assertEqual(sum(1 for t in sub if t["gold_label"] == "negative"), per_split // 2)

    def test_prompt_gold_stripped_and_strict_parser(self) -> None:
        sample = NPU.select_stratified_slice(self.tasks, per_split=12)[0]
        env = B.CertificateSearchEnv(sample, budget=8)
        menu = [("probe", "state")] + env.legal_actions()
        prompt = NPU.build_user_prompt(env, 1, 8, [], menu)
        for priv in V.PRIVATE_KEYS:
            self.assertNotIn(priv, prompt)

        # Valid formats
        self.assertEqual(NPU.parse_llm_action("ACTION: 0", menu), (("probe", "state"), None))
        self.assertEqual(NPU.parse_llm_action("<think>reasoning</think>\nACTION: 1", menu), (menu[1], None))
        self.assertEqual(NPU.parse_llm_action('{"action": 2}', menu), (menu[2], None))
        self.assertEqual(NPU.parse_llm_action("3", menu), (menu[3], None))
        kind1, val1 = menu[1]
        self.assertEqual(NPU.parse_llm_action(f"{kind1}({val1})", menu), (menu[1], None))

        # Invalid / out-of-range / unparseable strictly rejected
        self.assertEqual(NPU.parse_llm_action("", menu)[0], None)
        self.assertEqual(NPU.parse_llm_action("ACTION: 999", menu)[0], None)
        self.assertEqual(NPU.parse_llm_action("join_locus(nonexistent_xyz)", menu)[0], None)
        self.assertEqual(NPU.parse_llm_action("I think maybe wronskian", menu)[0], None)

    def test_committed_npu_receipt_independent_replay_and_tamper_rejection(self) -> None:
        receipt_path = HERE / "npu_receipt.json"
        self.assertTrue(receipt_path.exists(), "npu_receipt.json must be committed")
        audit = AUD.audit_npu_receipt(receipt_path, self.tasks)
        self.assertEqual(audit["status"], "FC15_NPU_AUDIT_PASS")
        self.assertEqual(audit["soundness_false_certificates"], 0)
        self.assertEqual(audit["discrete_gpu_vram_mib"], 0)
        self.assertGreater(audit["episodes_replayed"], 0)

        # Tamper test: corrupting a verified certificate must fail audit
        data = json.loads(receipt_path.read_text(encoding="utf-8"))
        solved_ep = next((ep for ep in data["episodes"] if ep["solved"]), None)
        if solved_ep is not None:
            bad = copy.deepcopy(data)
            target = next(ep for ep in bad["episodes"] if ep["task_id"] == solved_ep["task_id"])
            target["verified_cert"] = {"polarity": "positive", "loci": ["forged_locus"]}
            with tempfile.TemporaryDirectory() as td:
                bad_path = Path(td) / "bad_npu_receipt.json"
                bad_path.write_text(json.dumps(bad, indent=2) + "\n", encoding="utf-8", newline="\n")
                with self.assertRaises(ValueError):
                    AUD.audit_npu_receipt(bad_path, self.tasks)


class TestBundleIntegrity(unittest.TestCase):
    def test_offline_receipt_and_manifest_pass(self) -> None:
        off_path = HERE / "offline_receipt.json"
        self.assertTrue(off_path.exists(), "offline_receipt.json must be committed")
        raw = off_path.read_text(encoding="utf-8")
        AUD.check_scrubbed_text(raw, "offline_receipt.json")
        off = json.loads(raw)
        self.assertEqual(off["status"], "FC15_OFFLINE_RECEIPT_PASS")
        self.assertEqual(off["soundness_false_certificates"], 0)
        self.assertEqual(off["experiment_b_offline_audit"]["status"], "FC15_NPU_AUDIT_PASS")

        expected = json.loads((HERE / "manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(expected["files"], MAN.inventory())


if __name__ == "__main__":
    unittest.main()
