#!/usr/bin/env python3
"""End-to-end verification test suite for CB26-MOL-BLC receipts, shards, Z-axis math, and manifest."""

from __future__ import annotations

import hashlib
import json
import sys
import unittest
from pathlib import Path

H26_DIR = Path(__file__).resolve().parent
REPO_ROOT = H26_DIR.parents[1]
CB_PKG_DIR = REPO_ROOT / "environments" / "compactification_bench"
for p in (str(CB_PKG_DIR), str(H26_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from compactification_bench.cb26_zaxis_frontier import verify_cb26_receipt
import domains as D

EXPECTED_PREFLIGHT_BLOB_SHA1 = "bc45006d675378ab963aae42dd3270939e25e150"


class TestCB26MolBlc(unittest.TestCase):
    def test_01_evalmath_preflight_unmodified_and_zero_sealed_collisions(self) -> None:
        raw = (H26_DIR / "evalmath_preflight.py").read_bytes()
        sha1 = hashlib.sha1(f"blob {len(raw)}\0".encode("ascii") + raw).hexdigest()
        self.assertEqual(sha1, EXPECTED_PREFLIGHT_BLOB_SHA1)
        seal = D.assert_zero_sealed_collision()
        self.assertEqual(seal["sealed_collisions"], 0)

    def test_02_official_arc2_public_pin_integrity(self) -> None:
        pin = json.loads((H26_DIR / "fixtures" / "arc2_official_public.json").read_text(encoding="utf-8"))
        self.assertEqual(pin["dev_count"], 12)
        self.assertEqual(pin["holdout_count"], 12)
        for split in ("dev", "holdout"):
            for task in pin[split]:
                self.assertEqual(len(task["upstream_raw_sha256"]), 64)
                self.assertGreaterEqual(len(task["train"]), 2)
                self.assertGreaterEqual(len(task["test"]), 1)

    def test_03_benchmark_receipt_sealed_and_four_domains_present(self) -> None:
        rec = json.loads((H26_DIR / "receipts" / "cb26_mol_blc_zaxis_benchmark.json").read_text(encoding="utf-8"))
        self.assertTrue(verify_cb26_receipt(rec))
        self.assertEqual(rec["hardware_envelope"]["gpu_vram_mib"], 0)
        self.assertEqual(rec["hardware_envelope"]["protected_sealed_reserves_reads"], 0)
        self.assertEqual(set(rec["domains"].keys()), {"stagecraft", "sudoku", "arc2", "arc3"})
        for dom, drec in rec["domains"].items():
            # Every domain must have 9 methods x 4 Z-rungs = 36 holdout Z-axis operating points
            self.assertEqual(len(drec["holdout_points"]), 36, f"{dom} holdout_points mismatch")
            z_vals = sorted({p["z_rung_label"] for p in drec["holdout_points"]})
            self.assertEqual(z_vals, ["16x", "2x", "4x", "8x"])
            # Physical weight excision check: 16x must have strictly fewer params than 2x!
            p_2x = [p["param_count"] for p in drec["holdout_points"] if p["method"] == "blc_mol_decomp_a1" and p["z_rung_label"] == "2x"][0]
            p_16x = [p["param_count"] for p in drec["holdout_points"] if p["method"] == "blc_mol_decomp_a1" and p["z_rung_label"] == "16x"][0]
            self.assertGreater(p_2x, p_16x * 4)

    def test_04_live_intellect4_campaign_and_official_arc2_logged(self) -> None:
        i4 = json.loads((H26_DIR / "receipts" / "intellect4_driver_campaign.json").read_text(encoding="utf-8"))
        self.assertTrue(verify_cb26_receipt(i4))
        self.assertGreaterEqual(i4["usage_summary"]["n_calls"], 16)
        self.assertGreaterEqual(i4["usage_summary"]["n_ok"], 12)
        self.assertEqual(i4["usage_summary"]["total_cost_usd"], 0.0)
        # Ensure zero API key leakage in logged transcript
        raw_txt = (H26_DIR / "receipts" / "intellect4_driver_campaign.json").read_text(encoding="utf-8")
        self.assertNotIn("pit_", raw_txt)

    def test_05_beholder_hive01_shards_verified_across_four_domains(self) -> None:
        for dom in ("stagecraft", "sudoku", "arc2", "arc3"):
            sdir = H26_DIR / "receipts" / "hive_shards" / dom
            mf = json.loads((sdir / "manifest.json").read_text(encoding="utf-8"))
            raw_jsonl = (sdir / "records.jsonl").read_bytes()
            self.assertEqual(hashlib.sha256(raw_jsonl).hexdigest(), mf["records_sha256"])
            lines = [json.loads(ln) for ln in raw_jsonl.decode("utf-8").splitlines() if ln.strip()]
            self.assertEqual(len(lines), mf["record_count"])
            self.assertGreaterEqual(len(lines), 16)
            for rec in lines:
                self.assertEqual(rec["record_tier"], "CAUSAL_MEASURED_TRAJECTORY")

    def test_06_evalmath_qualification_receipt_and_plots_exist(self) -> None:
        em = json.loads((H26_DIR / "receipts" / "evalmath_cb26_qualification.json").read_text(encoding="utf-8"))
        self.assertTrue(verify_cb26_receipt(em))
        self.assertEqual(em["evalmath_preflight_blob_sha1"], EXPECTED_PREFLIGHT_BLOB_SHA1)
        self.assertFalse(em["confirmation_authorized"])
        self.assertGreaterEqual(em["dev_cli_summary"]["total_contrasts"], 28)
        for chk in em["dev_cli_checks"]:
            self.assertEqual(chk["cli_report_schema"], "EvalMath/mechinterp-power-report/v2")
            self.assertFalse(chk["confirmation_authorized"])
        for pname in (
            "zaxis_3d_surface_four_domains.png",
            "zaxis_retention_curves_four_domains.png",
            "blc_module_decomposition_and_codec.png",
        ):
            p = H26_DIR / "plots" / pname
            self.assertTrue(p.is_file() and p.stat().st_size > 10_000, f"Missing/tiny plot {pname}")

    def test_07_sha256sums_manifest_integrity(self) -> None:
        mf_path = H26_DIR / "SHA256SUMS.txt"
        self.assertTrue(mf_path.is_file())
        lines = [ln for ln in mf_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        self.assertGreaterEqual(len(lines), 25)
        for ln in lines:
            expected, rel = ln.split("  ", 1)
            actual = hashlib.sha256((H26_DIR / rel).read_bytes()).hexdigest()
            self.assertEqual(actual, expected, f"SHA256 mismatch for {rel}")


if __name__ == "__main__":
    unittest.main()
