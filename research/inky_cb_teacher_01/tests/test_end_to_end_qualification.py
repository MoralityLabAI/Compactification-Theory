"""End-to-end PI integration, reproducibility, schema, custody, and scrub tests."""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

STUDY_DIR = Path(__file__).resolve().parent.parent
WORKTREE_ROOT = STUDY_DIR.parent.parent
if str(WORKTREE_ROOT) not in sys.path:
    sys.path.insert(0, str(WORKTREE_ROOT))

from research.inky_cb_teacher_01.run_qualification import run_qualification
from research.inky_cb_teacher_01.src import (
    data_package,
    independent_reviewer,
    student_protocol,
    teacher_contract,
)

SCRUB_FORBIDDEN_PATTERN = re.compile(
    "|".join(
        [
            r"[A-Za-z]:\\",
            "One" + "Drive",
            "file:" + "///",
            r"\b" + "pat" + "ri" + r"\b",
            r"\b" + "ghp" + r"_[A-Za-z0-9]{12,}",
            r"\b" + "hf" + r"_[A-Za-z0-9]{16,}",
            r"\b" + "sk" + r"-[A-Za-z0-9_-]{16,}",
            "hug" + r"\." + "txt",
        ]
    ),
    re.IGNORECASE,
)


def test_end_to_end_qualification_matches_committed_receipt_and_is_deterministic() -> None:
    receipt_a = run_qualification(WORKTREE_ROOT, write_artifacts=False)
    receipt_b = run_qualification(WORKTREE_ROOT, write_artifacts=False)
    assert receipt_a["receipt_sha256"] == receipt_b["receipt_sha256"]

    on_disk_path = STUDY_DIR / "receipts" / "replay_qualification_receipt.json"
    assert on_disk_path.exists()
    on_disk = json.loads(on_disk_path.read_text(encoding="utf-8"))
    assert on_disk["receipt_sha256"] == receipt_a["receipt_sha256"]
    assert on_disk == receipt_a


def test_governance_verdict_and_zero_paid_spend() -> None:
    on_disk = json.loads(
        (STUDY_DIR / "receipts" / "replay_qualification_receipt.json").read_text(encoding="utf-8")
    )
    assert on_disk["overall_qualification_decision"] == "BANK_DETERMINISTIC_BASELINE"
    assert on_disk["prospective_live_verified"] is False
    assert on_disk["training_approval_status"] == "REQUIRES_SEPARATE_BUDGET_APPROVAL"

    acct = on_disk["execution_accounting"]
    assert acct["gpu_workloads_launched"] == 0
    assert acct["new_neural_training_runs"] == 0
    assert acct["paid_api_calls_executed"] == 0
    assert acct["actual_spend_usd"] == 0.0
    assert acct["jsonschema_draft_2020_12_enforced_without_bypass"] is True

    # Mechanism-03 pinned SHA-256 verification and counts
    assert on_disk["data_package_summary"]["n_examples"] == 24
    assert on_disk["data_package_summary"]["prospective_confirmed_count"] == 3
    idx = on_disk["artifact_sha256_lf_index"]
    assert (
        idx["research/inky_cb_teacher_01/pinned_inputs/mech03_summary.json"]
        == "18400758a4ba769bebeaf941607020848f9af2fa834b4be6de1532670c58010e"
    )
    assert (
        idx["research/inky_cb_teacher_01/pinned_inputs/mech03_manifest.json"]
        == "6d2c3620f0f9e02a32fe768aa20e5a2d67ec2cb24033adee5f71364e7527a181"
    )
    assert (
        idx["research/inky_cb_teacher_01/pinned_inputs/mech03_npu_hardware_receipt.json"]
        == "b96875cff538c9912cbf12318d8f283a8a32a440a30f706767a76606f9e4b235"
    )
    assert (
        idx["research/inky_cb_teacher_01/pinned_inputs/mech03_preregistration_manifest.json"]
        == "5517ec47e95e97279bf1f473be75d83a02e56ac4b549a3f461c54abfd4181fab"
    )


def test_zero_leakage_and_blc17_reserve_unopened() -> None:
    examples = data_package.load_dev_advisory_examples()
    audit = independent_reviewer.run_leakage_audit(WORKTREE_ROOT, examples)
    assert audit["audit_passed"] is True
    assert len(audit["checks"]) == 7
    assert all(audit["checks"].values())
    assert audit["checks"]["mech03_pinned_custody_and_hold_verified"] is True
    assert all(count == 0 for count in audit["overlap_counts"].values())
    assert audit["sealed_splits_verified"]["blc17_72_world_reserve"]["sealed_and_unopened"] is True
    assert (
        audit["sealed_splits_verified"]["mech03_prospective_blc21_quads"][
            "hold_and_empty_admissible_frontier"
        ]
        is True
    )


def test_all_committed_manifests_and_draft_2020_12_fixtures_valid() -> None:
    api_fixtures = json.loads(
        (STUDY_DIR / "manifests" / "api_payload_fixtures.json").read_text(encoding="utf-8")
    )
    teacher_contract.validate_api_payload_fixture(api_fixtures)
    assert api_fixtures["executed_against_paid_api"] is False
    assert api_fixtures["actual_spend_usd"] == 0.0

    student_manifest = json.loads(
        (STUDY_DIR / "manifests" / "student_comparison_protocol.json").read_text(encoding="utf-8")
    )
    assert student_manifest == student_protocol.build_student_comparison_protocol()

    costed_plan = json.loads(
        (STUDY_DIR / "manifests" / "costed_training_plan.json").read_text(encoding="utf-8")
    )
    assert costed_plan == independent_reviewer.build_costed_training_plan()
    assert costed_plan["approval_status"] == "REQUIRES_SEPARATE_BUDGET_APPROVAL"


def test_strict_scrub_hygiene_across_entire_study_directory() -> None:
    """Confirm zero local drive paths, usernames, cloud-sync/file URI strings, or secrets."""
    checked = 0
    violations: list[str] = []
    for path in sorted(STUDY_DIR.rglob("*")):
        if not path.is_file():
            continue
        if "__pycache__" in path.parts or path.suffix in {".pyc", ".pyo"}:
            continue
        checked += 1
        rel = path.relative_to(WORKTREE_ROOT).as_posix()
        text = path.read_text(encoding="utf-8-sig", errors="ignore")
        for lineno, line in enumerate(text.splitlines(), start=1):
            for match in SCRUB_FORBIDDEN_PATTERN.finditer(line):
                violations.append(f"{rel}:{lineno}: matched {match.group(0)!r}")
    assert checked >= 15
    assert violations == [], f"Scrub hygiene violations found: {violations[:10]}"
