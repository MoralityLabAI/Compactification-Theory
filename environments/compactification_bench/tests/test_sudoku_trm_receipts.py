"""Verification tests for the empirical 9x9 Sudoku Large-TRM compactification receipts."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from compactification_bench.scoring import (
    validate_receipt_schema,
    verify_receipt_sha256,
)

RESULTS_DIR = Path(__file__).resolve().parents[1] / "experiments" / "sudoku_trm" / "results"
RECEIPT_FILES = [
    "receipt_stage2_structural_compact.json",
    "receipt_track_a_direct_compact.json",
    "receipt_track_b_cyborg_compact.json",
]


@pytest.mark.parametrize("fname", RECEIPT_FILES)
def test_sudoku_trm_receipt_schema_and_sha256(fname: str) -> None:
    path = RESULTS_DIR / fname
    assert path.exists(), f"Missing Sudoku TRM receipt: {path}"
    receipt = json.loads(path.read_text(encoding="utf-8"))
    errors = validate_receipt_schema(receipt)
    assert errors == [], f"Draft 2020-12 schema errors in {fname}: {errors}"
    assert verify_receipt_sha256(receipt), f"Canonical SHA-256 mismatch in {fname}"


def test_sudoku_trm_compression_and_track_invariants() -> None:
    s2 = json.loads((RESULTS_DIR / "receipt_stage2_structural_compact.json").read_text(encoding="utf-8"))
    ta = json.loads((RESULTS_DIR / "receipt_track_a_direct_compact.json").read_text(encoding="utf-8"))
    tb = json.loads((RESULTS_DIR / "receipt_track_b_cyborg_compact.json").read_text(encoding="utf-8"))

    # Pure Track A zero external code
    assert s2["byte_ledger"]["symbolic_code_zstd_bytes"] == 0
    assert s2["track_metrics"]["track_a_purity"]["passed"] is True
    assert s2["track_metrics"]["track_c_trajectory_depth"]["passed"] is True
    assert s2["track_metrics"]["track_d_slice_retention"]["passed"] is True
    assert s2["byte_ledger"]["mdl_compression_ratio"] > 9.0
    assert s2["byte_ledger"]["hbm_compression_ratio"] > 2.5

    # Track A Z^16 > 20x MDL compression, zero codebooks & zero external code
    assert ta["byte_ledger"]["symbolic_code_zstd_bytes"] == 0
    assert ta["byte_ledger"]["codebooks_bytes"] == 0
    assert ta["byte_ledger"]["mdl_compression_ratio"] > 20.0
    assert ta["track_metrics"]["track_c_trajectory_depth"]["passed"] is True
    assert ta["handoff_gates"]["mcp_deadline_fidelity"]["status"] == "PASS"

    # Track B bills exact canonical zstd -19 bytes and passes Track B, C, D, Constellation, MCP
    assert tb["byte_ledger"]["symbolic_code_zstd_bytes"] > 0
    assert tb["track_metrics"]["track_b_cyborg"]["passed"] is True
    assert tb["track_metrics"]["track_c_trajectory_depth"]["passed"] is True
    assert tb["track_metrics"]["track_d_slice_retention"]["passed"] is True
    assert tb["handoff_gates"]["constellation_packing"]["status"] == "PASS"
    assert tb["handoff_gates"]["mcp_deadline_fidelity"]["status"] == "PASS"
