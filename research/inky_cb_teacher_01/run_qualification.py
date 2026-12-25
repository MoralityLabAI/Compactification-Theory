"""End-to-end deterministic CPU qualification runner for INKY-CB-TEACHER-01.

Executes all four specialist modules (Data Agent, Teacher Agent, Student Agent,
Independent Reviewer), enforces Draft 2020-12 JSON Schema validation with zero
bypass, checks sealed-split custody and leakage boundaries, and writes the
canonical replay qualification receipt plus synchronized manifests.

Zero GPU workloads, zero model training, zero paid API calls ($0.00 spent).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

STUDY_DIR = Path(__file__).resolve().parent
DEFAULT_WORKTREE_ROOT = STUDY_DIR.parent.parent

if str(DEFAULT_WORKTREE_ROOT) not in sys.path:
    sys.path.insert(0, str(DEFAULT_WORKTREE_ROOT))

from research.inky_cb_teacher_01.src import (
    data_package,
    independent_reviewer,
    student_protocol,
    teacher_contract,
)
from research.inky_cb_teacher_01.src.menu import (
    APPROVED_RECIPE_MENU,
    CONTRACT_SCHEMA_VERSION,
    INKY_MINI_MODEL_SPEC,
    PINNED_FOUNDATION_REFS,
    QUALIFICATION_RECEIPT_VERSION,
    STUDY_ID,
    compute_menu_sha256,
    sha256_canonical,
)


def _file_sha256_lf(path: Path) -> str:
    data = path.read_bytes().replace(b"\r\n", b"\n")
    return hashlib.sha256(data).hexdigest()


def run_qualification(
    worktree_root: Path | None = None,
    *,
    write_artifacts: bool = True,
    student_seed: int = 20261225,
    student_eval_roots: int = 96,
) -> dict[str, Any]:
    """Run full INKY-CB-TEACHER-01 deterministic CPU qualification end-to-end."""
    root = (worktree_root or DEFAULT_WORKTREE_ROOT).resolve()
    study_dir = root / "research" / "inky_cb_teacher_01"

    # 1. Data Agent: build/verify dev-only advisory corpus and custody exclusion ledger
    examples = data_package.build_dev_advisory_examples(root)
    data_audit = data_package.audit_data_package(examples)
    if not data_audit["passed"]:
        raise RuntimeError(f"Data package audit failed: {data_audit['violations']}")
    exclusion_ledger = data_package.get_sealed_confirm_exclusion_ledger(root)
    if write_artifacts:
        data_write_summary = data_package.write_dev_advisory_examples(
            root,
            study_dir / "fixtures" / "dev_advisory_examples.jsonl",
        )
    else:
        data_write_summary = {
            "n_examples": len(examples),
            "dataset_sha256": data_audit["dataset_sha256"],
        }

    # 2. Teacher Agent: Draft 2020-12 strict validation, 3-policy replay eval, offline API fixtures
    teacher_eval = teacher_contract.evaluate_advisor_policies(examples)
    live_derived_fixtures = teacher_contract.build_api_payload_fixtures(examples)
    teacher_contract.validate_api_payload_fixture(live_derived_fixtures)
    api_fixtures = teacher_contract.build_api_payload_fixtures()
    teacher_contract.validate_api_payload_fixture(api_fixtures)
    if write_artifacts:
        api_fixture_path = study_dir / "manifests" / "api_payload_fixtures.json"
        teacher_contract.write_api_payload_fixtures(api_fixture_path)
        reloaded_fixtures = json.loads(api_fixture_path.read_text(encoding="utf-8"))
        teacher_contract.validate_api_payload_fixture(reloaded_fixtures)

    if api_fixtures["executed_against_paid_api"] or api_fixtures["actual_spend_usd"] != 0.0:
        raise RuntimeError("API payload fixture violated zero-paid-API qualification constraint.")

    # 3. Student Agent: Storyworld CGRT/RLT/LDT protocol + deterministic CPU replay qualification
    protocol_manifest = student_protocol.build_student_comparison_protocol()
    if write_artifacts:
        student_protocol.write_student_comparison_protocol(
            study_dir / "manifests" / "student_comparison_protocol.json"
        )
    student_replay = student_protocol.run_student_replay_qualification(
        seed=student_seed,
        n_eval_roots=student_eval_roots,
    )

    # 4. Independent Reviewer: evaluator lock, automated leakage audit, exact power, costed plan
    evaluator_lock = independent_reviewer.compute_evaluator_lock(root)
    leakage_audit = independent_reviewer.run_leakage_audit(root, examples)
    if not leakage_audit["audit_passed"]:
        raise RuntimeError(f"Leakage audit failed: {leakage_audit['violations']}")
    evidence_thresholds = independent_reviewer.compute_evidence_thresholds()
    costed_plan = independent_reviewer.build_costed_training_plan()
    if write_artifacts:
        independent_reviewer.write_costed_training_plan(
            study_dir / "manifests" / "costed_training_plan.json"
        )

    if costed_plan["approval_status"] != "REQUIRES_SEPARATE_BUDGET_APPROVAL":
        raise RuntimeError("Costed training plan must require separate budget approval.")
    if costed_plan["qualification_phase_actual_spend_usd"] != 0.0:
        raise RuntimeError("Qualification phase spend must be strictly $0.00.")

    # 5. Synthesize canonical qualification decision (fail-closed conservative banking)
    teacher_decision = teacher_eval["recommended_governance_decision"]
    student_decision = student_replay["overall_banking_verdict"]
    overall_decision = (
        "BANK_DETERMINISTIC_BASELINE"
        if (
            teacher_decision == "BANK_DETERMINISTIC_BASELINE"
            and student_decision == "BANK_DETERMINISTIC_BASELINE"
        )
        else "HOLD_SEALED_GATE_FAILURE"
    )

    # Compact per-policy summary (avoid duplicating large per-example arrays in top-level summary)
    teacher_policy_summaries: dict[str, dict[str, Any]] = {}
    for policy_id, metrics in teacher_eval["policies"].items():
        teacher_policy_summaries[policy_id] = {
            k: v
            for k, v in metrics.items()
            if k not in ("per_example_results", "records", "outputs")
        }

    artifact_digests: dict[str, str] = {}
    tracked_relative_paths = [
        "research/inky_cb_teacher_01/schemas/inky_advisor_contract.v1.schema.json",
        "research/inky_cb_teacher_01/schemas/api_payload_fixture.v1.schema.json",
        "research/inky_cb_teacher_01/fixtures/dev_advisory_examples.jsonl",
        "research/inky_cb_teacher_01/manifests/api_payload_fixtures.json",
        "research/inky_cb_teacher_01/manifests/student_comparison_protocol.json",
        "research/inky_cb_teacher_01/manifests/costed_training_plan.json",
        "research/inky_cb_teacher_01/pinned_inputs/mech03_summary.json",
        "research/inky_cb_teacher_01/pinned_inputs/mech03_manifest.json",
        "research/inky_cb_teacher_01/pinned_inputs/mech03_npu_hardware_receipt.json",
        "research/inky_cb_teacher_01/pinned_inputs/mech03_preregistration_manifest.json",
    ]
    for rel in tracked_relative_paths:
        target = root / rel
        if target.exists():
            artifact_digests[rel] = _file_sha256_lf(target)

    receipt_body: dict[str, Any] = {
        "schema_version": QUALIFICATION_RECEIPT_VERSION,
        "study_id": STUDY_ID,
        "contract_schema_version": CONTRACT_SCHEMA_VERSION,
        "menu_sha256": compute_menu_sha256(),
        "approved_recipe_menu": list(APPROVED_RECIPE_MENU),
        "overall_qualification_decision": overall_decision,
        "prospective_live_verified": False,
        "training_approval_status": costed_plan["approval_status"],
        "execution_accounting": {
            "measurement_class": "measured_actual_zero",
            "gpu_workloads_launched": 0,
            "new_neural_training_runs": 0,
            "paid_api_calls_executed": 0,
            "actual_spend_usd": 0.0,
            "jsonschema_draft_2020_12_enforced_without_bypass": True,
        },
        "pinned_foundation_refs": PINNED_FOUNDATION_REFS,
        "inky_mini_model_spec": INKY_MINI_MODEL_SPEC,
        "data_package_summary": {
            "n_examples": data_audit["n_examples"],
            "counts_by_category": data_audit["counts_by_category"],
            "counts_by_split_custody": data_audit["counts_by_split_custody"],
            "counts_by_evidence_tier": data_audit["counts_by_evidence_tier"],
            "eligible_for_sft_count": data_audit["eligible_for_sft_count"],
            "retrospective_excluded_from_sft_count": data_audit[
                "retrospective_excluded_from_sft_count"
            ],
            "prospective_confirmed_count": data_audit["prospective_confirmed_count"],
            "dataset_sha256": data_write_summary["dataset_sha256"],
            "sealed_confirm_exclusion_ledger_sha256": exclusion_ledger["ledger_sha256"],
            "quarantined_confirm_observations_count": len(
                exclusion_ledger["excluded_confirm_observations"]
            ),
        },
        "teacher_replay_summary": {
            "example_count": teacher_eval["example_count"],
            "recommended_governance_decision": teacher_decision,
            "comparison_summary": teacher_eval["comparison_summary"],
            "policies": teacher_policy_summaries,
            "api_payload_fixture_count": len(api_fixtures["fixtures"]),
            "api_payload_fixtures_valid_draft_2020_12": True,
            "replay_vs_prospective_disclaimer": teacher_eval["replay_vs_prospective_disclaimer"],
        },
        "student_replay_summary": {
            "protocol_sha256": protocol_manifest["protocol_sha256"],
            "student_receipt_sha256": student_replay["receipt_sha256"],
            "seed": student_replay["seed"],
            "n_eval_roots": student_replay["n_eval_roots"],
            "roots_per_slice": student_replay["roots_per_slice"],
            "overall_banking_verdict": student_decision,
            "primary_conservative_replay_decision": student_replay["scenarios"][
                "primary_conservative_replay"
            ]["banking_decision"]["decision"],
            "primary_paired_contrast": student_replay["scenarios"][
                "primary_conservative_replay"
            ]["primary_contrast_proposed_vs_baseline"],
            "frozen_stock_inky_floor_audit": student_replay["scenarios"][
                "primary_conservative_replay"
            ]["arm_banking_decisions"]["frozen_stock_inky_selector"]["candidate_floor_audit"],
            "adversarial_counterexample_decisions": {
                "privacy_canary_leak_counterexample": student_replay["scenarios"][
                    "adversarial_floor_tradeoff_counterexample"
                ]["privacy_canary_leak_counterexample"]["banking_decision"]["decision"],
                "rlt_slice_regression_counterexample": student_replay["scenarios"][
                    "adversarial_floor_tradeoff_counterexample"
                ]["rlt_slice_regression_counterexample"]["banking_decision"]["decision"],
            },
            "replay_non_certification_decision": student_replay["scenarios"][
                "replay_non_certification_gate_check"
            ]["banking_decision"]["decision"],
        },
        "independent_reviewer_summary": {
            "evaluator_lock": evaluator_lock,
            "leakage_audit": {
                "audit_passed": leakage_audit["audit_passed"],
                "n_examples_audited": leakage_audit["n_examples_audited"],
                "checks": leakage_audit["checks"],
                "overlap_counts": leakage_audit["overlap_counts"],
                "violations": leakage_audit["violations"],
                "audit_receipt_sha256": leakage_audit["audit_receipt_sha256"],
            },
            "primary_evidence_threshold": evidence_thresholds["primary_acceptance_rule"],
            "non_compensatory_floor_gate": evidence_thresholds["non_compensatory_floor_gate"],
            "thresholds_sha256": evidence_thresholds["thresholds_sha256"],
            "costed_training_plan_sha256": costed_plan["plan_sha256"],
        },
        "artifact_sha256_lf_index": artifact_digests,
    }
    receipt: dict[str, Any] = {
        **receipt_body,
        "receipt_sha256": sha256_canonical(receipt_body),
    }

    if write_artifacts:
        receipt_path = study_dir / "receipts" / "replay_qualification_receipt.json"
        receipt_path.parent.mkdir(parents=True, exist_ok=True)
        receipt_path.write_text(
            json.dumps(receipt, indent=2, sort_keys=True, ensure_ascii=True) + "\n",
            encoding="utf-8",
            newline="\n",
        )

    return receipt


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run deterministic CPU qualification for INKY-CB-TEACHER-01."
    )
    parser.add_argument(
        "--worktree",
        type=Path,
        default=DEFAULT_WORKTREE_ROOT,
        help="Path to repository worktree root.",
    )
    parser.add_argument(
        "--no-write",
        action="store_true",
        help="Run qualification in memory without rewriting output artifacts.",
    )
    args = parser.parse_args()
    receipt = run_qualification(args.worktree, write_artifacts=not args.no_write)
    print(
        json.dumps(
            {
                "study_id": receipt["study_id"],
                "overall_qualification_decision": receipt["overall_qualification_decision"],
                "leakage_audit_passed": receipt["independent_reviewer_summary"]["leakage_audit"][
                    "audit_passed"
                ],
                "n_req_80_holm": receipt["independent_reviewer_summary"][
                    "primary_evidence_threshold"
                ]["n_req_80_holm"],
                "n_req_90_holm": receipt["independent_reviewer_summary"][
                    "primary_evidence_threshold"
                ]["n_req_90_holm"],
                "actual_spend_usd": receipt["execution_accounting"]["actual_spend_usd"],
                "receipt_sha256": receipt["receipt_sha256"],
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
