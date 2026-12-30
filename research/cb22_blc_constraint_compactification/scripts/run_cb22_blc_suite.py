#!/usr/bin/env python3
"""Run the CB22-BLC Stagecraft-Derived Symbolic & BLC Constraint Suite (`dev` + sealed `confirm`).

Protocol:
  1. Generate `dev` split (32 independent roots x 4 regimes = 128 worlds, seed 20262201).
  2. Calibrate solver hyperparameters (`gamma`, `matched_restarts`) strictly on `dev` and freeze.
  3. Evaluate all 6 primary contestants + `oracle_blc_ceiling` + `bounded_blc_hard` ablation on `dev`.
  4. Generate disjoint sealed `confirm` split (64 independent roots x 4 regimes = 256 worlds, seed 20262299).
  5. Evaluate on `confirm` with the FROZEN `dev`-calibrated config (zero tuning on `confirm`).
  6. Verify 100% CB22 schema compliance, 0.0% symbolic privacy leaks, and emit both receipts.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
BENCH_PKG_ROOT = REPO_ROOT / "environments" / "compactification_bench"
if str(BENCH_PKG_ROOT) not in sys.path:
    sys.path.insert(0, str(BENCH_PKG_ROOT))

from compactification_bench.blc_stagecraft_suite import (  # noqa: E402
    ALL_CONTESTANTS,
    CB22_REGIMES,
    CONFIRM_DEFAULT_ROOTS,
    CONFIRM_SEED,
    DEV_DEFAULT_ROOTS,
    DEV_SEED,
    calibrate_solver_config_on_dev,
    evaluate_blc_suite,
    generate_cb22_constraint_split,
)

RECEIPTS_DIR = REPO_ROOT / "research" / "cb22_blc_constraint_compactification" / "receipts"


def _print_receipt_summary(receipt: dict) -> None:
    split = receipt["split"]
    print(
        f"\n=== CB22-BLC Suite Receipt [{split.upper()}] "
        f"(N={receipt['num_roots']} roots, {receipt['num_worlds']} worlds, "
        f"wall={receipt['suite_wall_seconds']:.2f}s) ==="
    )
    print(f"split_sha256:   {receipt['split_sha256']}")
    print(f"receipt_sha256: {receipt['receipt_sha256']}")
    print(f"solver_config:  {receipt['solver_config']}")
    print(f"schema_valid:   {receipt['cb22_schema_validation']}")
    print(f"privacy_audit:  all_symbolic_zero_leak={receipt['privacy_quarantine_audit']['all_symbolic_zero_leak']}")
    hdr = (
        f"{'Contestant':30s} | {'OVR Ver':>7s} {'OVR FC':>6s} {'Pres':>6s} {'ms':>7s} | "
        + " | ".join(f"{r[:4]:>12s}" for r in CB22_REGIMES)
    )
    print(hdr)
    print("-" * len(hdr))
    entries = [(k, receipt["contestants"][k]) for k in ALL_CONTESTANTS] + [
        (k, v) for k, v in receipt["ablations"].items()
    ]
    for name, data in entries:
        ov = data["overall"]
        reg_cells = " | ".join(
            f"{data['by_regime'][r]['verified_utility']:.3f}/{data['by_regime'][r]['false_consistency_rate']:.2f}"
            for r in CB22_REGIMES
        )
        tag = f"{name}*" if data.get("is_oracle_upper_bound") else name
        print(
            f"{tag:30s} | {ov['verified_utility']:7.3f} {ov['false_consistency_rate']:6.3f} "
            f"{ov['preservation_of_correct_facts']:6.3f} {ov['resource_telemetry']['mean_total_ms']:7.4f} | "
            f"{reg_cells}"
        )


def main() -> int:
    parser = argparse.ArgumentParser(description="Run CB22-BLC Stagecraft symbolic & BLC suite.")
    parser.add_argument("--dev-roots", type=int, default=DEV_DEFAULT_ROOTS)
    parser.add_argument("--confirm-roots", type=int, default=CONFIRM_DEFAULT_ROOTS)
    parser.add_argument("--out-dir", type=Path, default=RECEIPTS_DIR)
    args = parser.parse_args()

    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Generate dev split and calibrate strictly on dev
    dev_split = generate_cb22_constraint_split("dev", num_roots=args.dev_roots, seed=DEV_SEED)
    frozen_config, calib_receipt = calibrate_solver_config_on_dev(dev_split, seed=DEV_SEED)

    # 2. Evaluate dev with frozen config
    dev_receipt = evaluate_blc_suite(
        dev_split,
        config=frozen_config,
        calibration_receipt=calib_receipt,
        seed=DEV_SEED,
        validate_all_records=True,
        include_sample_records=True,
    )
    assert dev_receipt["cb22_schema_validation"]["all_records_valid"], dev_receipt["cb22_schema_validation"]
    assert dev_receipt["privacy_quarantine_audit"]["all_symbolic_zero_leak"], dev_receipt["privacy_quarantine_audit"]

    dev_path = out_dir / "agent_b_blc_dev.json"
    dev_path.write_text(json.dumps(dev_receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    _print_receipt_summary(dev_receipt)

    # 3. Generate completely disjoint confirm split and evaluate using FROZEN dev config (NO refit!)
    confirm_split = generate_cb22_constraint_split("confirm", num_roots=args.confirm_roots, seed=CONFIRM_SEED)
    confirm_receipt = evaluate_blc_suite(
        confirm_split,
        config=frozen_config,
        calibration_receipt={
            "calibrated_on_split": "dev",
            "refit_on_confirm": False,
            "frozen_config": frozen_config.to_dict(),
            "dev_split_sha256": dev_split["split_sha256"],
        },
        seed=CONFIRM_SEED,
        validate_all_records=True,
        include_sample_records=True,
    )
    assert confirm_receipt["cb22_schema_validation"]["all_records_valid"], confirm_receipt["cb22_schema_validation"]
    assert confirm_receipt["privacy_quarantine_audit"]["all_symbolic_zero_leak"], (
        confirm_receipt["privacy_quarantine_audit"]
    )

    confirm_path = out_dir / "agent_b_blc_confirm.json"
    confirm_path.write_text(json.dumps(confirm_receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    _print_receipt_summary(confirm_receipt)

    print(f"\nWrote dev receipt:     {dev_path.relative_to(REPO_ROOT).as_posix()}")
    print(f"Wrote confirm receipt: {confirm_path.relative_to(REPO_ROOT).as_posix()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
