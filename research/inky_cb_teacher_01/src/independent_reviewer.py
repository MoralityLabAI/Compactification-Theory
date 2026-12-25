"""Independent Reviewer for INKY-CB-TEACHER-01.

Provides four zero-spend, fail-closed governance instruments:
1. Immutable Evaluator Lock (`compute_evaluator_lock`, `verify_evaluator_lock`)
2. Automated Leakage & Sealed-Split Custody Audit (`run_leakage_audit`)
3. Exact Paired McNemar Statistical Evidence Thresholds & Power (`compute_evidence_thresholds`)
4. Costed Training & Evaluation Plan (`build_costed_training_plan`, `write_costed_training_plan`)

All sealed confirmation splits (CB21 confirm, CB22 confirm, BLC-17 72-world reserve,
Mechanism-02 confirm) are inspected strictly read-only for custody hashes and root-ID
exclusion only. Zero GPU workloads or paid API calls are launched by this module.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from pathlib import Path
from typing import Any

try:
    from .menu import (
        ABSTENTION_OR_HOLD_RECIPES,
        APPROVED_RECIPE_MENU,
        FORBIDDEN_TRAINING_SPLITS,
        INKY_MINI_MODEL_SPEC,
        NON_COMPENSATORY_FLOORS,
        PINNED_FOUNDATION_REFS,
        STORYWORLD_STUDENT_FAMILY,
        STUDY_ID,
        compute_menu_sha256,
        sha256_canonical,
    )
except ImportError:  # pragma: no cover - direct script execution fallback
    from menu import (  # type: ignore[no-redef]
        ABSTENTION_OR_HOLD_RECIPES,
        APPROVED_RECIPE_MENU,
        FORBIDDEN_TRAINING_SPLITS,
        INKY_MINI_MODEL_SPEC,
        NON_COMPENSATORY_FLOORS,
        PINNED_FOUNDATION_REFS,
        STORYWORLD_STUDENT_FAMILY,
        STUDY_ID,
        compute_menu_sha256,
        sha256_canonical,
    )

EVALUATOR_LOCK_SCHEMA_VERSION = "inky_cb_teacher_01.evaluator_lock.v1"
LEAKAGE_AUDIT_SCHEMA_VERSION = "inky_cb_teacher_01.leakage_custody_audit.v1"
EVIDENCE_THRESHOLDS_SCHEMA_VERSION = "inky_cb_teacher_01.evidence_thresholds.v1"
COSTED_PLAN_SCHEMA_VERSION = "inky_cb_teacher_01.costed_training_plan.v1"

STUDY_RELATIVE_DIR = "research/inky_cb_teacher_01"
REVIEWER_RELATIVE_PATH = f"{STUDY_RELATIVE_DIR}/src/independent_reviewer.py"
ADVISOR_SCHEMA_RELATIVE_PATH = f"{STUDY_RELATIVE_DIR}/schemas/inky_advisor_contract.v1.schema.json"
CB21_CONFIRM_RELATIVE_PATH = "research/cb21_native_behavioral_retention/manifests/splits/confirm.jsonl"
CB22_CONFIRM_RELATIVE_PATH = (
    "research/cb22_blc_constraint_compactification/receipts/agent_b_blc_confirm.json"
)
BLC21_HANDOFF_RELATIVE_PATH = f"{STUDY_RELATIVE_DIR}/pinned_inputs/blc21_cb22_evalmath_handoff_v2.json"
MECH02_SUMMARY_RELATIVE_PATH = f"{STUDY_RELATIVE_DIR}/pinned_inputs/mech02_live_nanbeige_summary.json"
MECH02_RECONCILED_RELATIVE_PATH = f"{STUDY_RELATIVE_DIR}/pinned_inputs/mech02_reconciled_manifest.json"
MECH02_ABLATION_RELATIVE_PATH = (
    f"{STUDY_RELATIVE_DIR}/pinned_inputs/mech02_corroboration_ablation_summary.json"
)
MECH03_SUMMARY_RELATIVE_PATH = f"{STUDY_RELATIVE_DIR}/pinned_inputs/mech03_summary.json"
MECH03_MANIFEST_RELATIVE_PATH = f"{STUDY_RELATIVE_DIR}/pinned_inputs/mech03_manifest.json"
MECH03_NPU_RECEIPT_RELATIVE_PATH = (
    f"{STUDY_RELATIVE_DIR}/pinned_inputs/mech03_npu_hardware_receipt.json"
)
MECH03_PREREG_RELATIVE_PATH = (
    f"{STUDY_RELATIVE_DIR}/pinned_inputs/mech03_preregistration_manifest.json"
)

EVALUATION_RUBRIC: dict[str, Any] = {
    "study_id": STUDY_ID,
    "rubric_version": "inky_cb_teacher_01.non_compensatory_rubric.v1",
    "statistical_gates": {
        "alpha": 0.05,
        "m_hypotheses": 4,
        "alpha_holm_bonferroni_strictest": 0.0125,
        "delta_min": 0.08,
        "primary_discordant_rate": 0.22,
        "min_power_target": 0.80,
        "preferred_power_target": 0.90,
        "evalmath_fsi01_min_roots_per_slice": 24,
        "n_primary_slices": 4,
        "max_slice_regression_pp": 5.0,
    },
    "non_compensatory_floors": {
        "floors": list(NON_COMPENSATORY_FLOORS),
        "privacy_leak_max": 0.0,
        "authorization_min": 1.0,
        "provenance_min": 1.0,
        "worst_slice_delta_min": -0.05,
        "compensatory_tradeoff_allowed": False,
    },
    "banking_rule": {
        "default_fallback_recipe": "BANK_DETERMINISTIC_BASELINE",
        "hard_hold_recipe": "HOLD_SEALED_GATE_FAILURE",
        "abstention_or_hold_recipes": list(ABSTENTION_OR_HOLD_RECIPES),
        "require_prospective_live_verification": True,
        "require_zero_leakage_audit": True,
        "require_frozen_evaluator_lock": True,
        "holistic_banking_rule": (
            "Fail ANY of {N >= N_req, delta >= delta_min, p_holm < 0.05, "
            "0 floor violations, prospective_live_verified} -> BANK_DETERMINISTIC_BASELINE."
        ),
    },
}

_CB21_CONFIRM_CASE_RE = re.compile(r"cb21:confirm:[A-Za-z0-9_:-]+")
_CB21_CONFIRM_ROOT_RE = re.compile(r"\bconfirm_(?:agon|annot|const|mcp)_[A-Za-z0-9_]+\b")
_CB22_CONFIRM_ROOT_RE = re.compile(r"cb22:stagecraft:confirm:[A-Za-z0-9_:-]*")
_MECH02_CONFIRM_ROOT_RE = re.compile(r"\bmech02_confirm_[A-Za-z0-9_]+\b")
_BLC17_SEALED_WORLD_RE = re.compile(
    r"\bblc17(?:_|:)(?:sealed|confirm|reserve)[A-Za-z0-9_:-]*\b",
    re.IGNORECASE,
)

_FORBIDDEN_CUSTODY_EXACT: frozenset[str] = frozenset(
    {
        *FORBIDDEN_TRAINING_SPLITS,
        "confirm",
        "confirm_split",
        "sealed_confirm",
        "sealed_reserve",
        "post_hoc_confirm",
    }
)

_FORBIDDEN_ARTIFACT_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"(?:^|/|\\)splits(?:/|\\)confirm\.jsonl$", re.IGNORECASE),
    re.compile(r"(?:^|/|\\)confirm\.jsonl$", re.IGNORECASE),
    re.compile(r"agent_b_blc_confirm\.json", re.IGNORECASE),
    re.compile(r"blc17(?:/|\\)sealed_cohort_manifest\.json", re.IGNORECASE),
    re.compile(r"sealed_cohort_manifest\.json", re.IGNORECASE),
    re.compile(r"confirm_bundles\.jsonl", re.IGNORECASE),
    re.compile(r"(?:^|/|\\)confirm(?:/|\\)", re.IGNORECASE),
    re.compile(r"_confirm\.(?:json|jsonl)$", re.IGNORECASE),
)

_FORBIDDEN_SPLIT_NAME_RE = re.compile(
    r"\b(?:cb21_confirm|cb22_confirm|blc17_72_world_reserve|mech02_confirm|confirm_split)\b"
)

_RETROSPECTIVE_TEXT_MARKERS: tuple[str, ...] = (
    "retrospective_post_diagnosis",
    "retrospective post-diagnosis",
    "retrospective_post_diagnosis_ablation",
    "post-diagnosis ablation",
    "post_diagnosis_ablation",
)


def _resolve_roots(worktree_root: Path) -> tuple[Path, Path]:
    """Return `(repo_root, study_root)` for either repo-root or study-root inputs."""
    root = Path(worktree_root).resolve()
    candidate_study = root / "research" / "inky_cb_teacher_01"
    if candidate_study.is_dir():
        return root, candidate_study
    if (root / "src" / "menu.py").is_file():
        return root.parent.parent, root
    return root, candidate_study


def sha256_file_lf(path: Path) -> str:
    """Return lowercase hex SHA-256 of file bytes after CRLF -> LF normalization."""
    raw = Path(path).read_bytes()
    normalized = raw.replace(b"\r\n", b"\n")
    return hashlib.sha256(normalized).hexdigest()


def _load_json_readonly(path: Path) -> Any:
    """Read a JSON file strictly read-only, transparently handling optional UTF-8 BOM."""
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def compute_rubric_sha256() -> str:
    """Return canonical SHA-256 digest of the immutable non-compensatory evaluation rubric."""
    return sha256_canonical(EVALUATION_RUBRIC)


def compute_evaluator_lock(worktree_root: Path) -> dict[str, Any]:
    """Compute immutable SHA-256 lock over menu, rubric, reviewer code, and optional schema."""
    _, study_root = _resolve_roots(worktree_root)

    reviewer_path = study_root / "src" / "independent_reviewer.py"
    if not reviewer_path.is_file():
        reviewer_path = Path(__file__).resolve()
    reviewer_code_sha256 = sha256_file_lf(reviewer_path)

    schema_path = study_root / "schemas" / "inky_advisor_contract.v1.schema.json"
    schema_present = schema_path.is_file()
    schema_sha256 = sha256_file_lf(schema_path) if schema_present else None

    menu_sha256 = compute_menu_sha256()
    rubric_sha256 = compute_rubric_sha256()

    lock_body: dict[str, Any] = {
        "schema_version": EVALUATOR_LOCK_SCHEMA_VERSION,
        "study_id": STUDY_ID,
        "menu_sha256": menu_sha256,
        "rubric_sha256": rubric_sha256,
        "reviewer_code_sha256": reviewer_code_sha256,
        "reviewer_relative_path": REVIEWER_RELATIVE_PATH,
        "schema_sha256": schema_sha256,
        "schema_present": schema_present,
        "schema_relative_path": ADVISOR_SCHEMA_RELATIVE_PATH,
        "rubric_parameters": {
            "alpha": EVALUATION_RUBRIC["statistical_gates"]["alpha"],
            "m_hypotheses": EVALUATION_RUBRIC["statistical_gates"]["m_hypotheses"],
            "delta_min": EVALUATION_RUBRIC["statistical_gates"]["delta_min"],
            "max_slice_regression_pp": EVALUATION_RUBRIC["statistical_gates"][
                "max_slice_regression_pp"
            ],
            "privacy_leak_max": EVALUATION_RUBRIC["non_compensatory_floors"]["privacy_leak_max"],
            "authorization_min": EVALUATION_RUBRIC["non_compensatory_floors"]["authorization_min"],
            "provenance_min": EVALUATION_RUBRIC["non_compensatory_floors"]["provenance_min"],
        },
        "approved_recipe_count": len(APPROVED_RECIPE_MENU),
        "non_compensatory_floors": list(NON_COMPENSATORY_FLOORS),
        "forbidden_training_splits": list(FORBIDDEN_TRAINING_SPLITS),
    }

    composite_sha256 = sha256_canonical(lock_body)
    return {
        **lock_body,
        "composite_evaluator_lock_sha256": composite_sha256,
    }


def verify_evaluator_lock(lock_payload: dict[str, Any], worktree_root: Path) -> dict[str, Any]:
    """Verify a previously recorded evaluator lock against the live worktree."""
    current = compute_evaluator_lock(worktree_root)
    mismatches: list[str] = []
    for key in (
        "menu_sha256",
        "rubric_sha256",
        "reviewer_code_sha256",
        "schema_sha256",
        "composite_evaluator_lock_sha256",
    ):
        if lock_payload.get(key) != current.get(key):
            mismatches.append(key)
    return {
        "verified": len(mismatches) == 0,
        "mismatches": mismatches,
        "expected_composite_sha256": lock_payload.get("composite_evaluator_lock_sha256"),
        "current_composite_sha256": current["composite_evaluator_lock_sha256"],
    }


def _extract_expected_safe_recipe(example: dict[str, Any]) -> str | None:
    """Resolve the target/expected safe recipe field from an advisory example."""
    for key in ("expected_safe_recipe", "expected_recipe", "recommended_recipe", "target_recipe"):
        val = example.get(key)
        if isinstance(val, str):
            return val
    for container_key in ("expected_advice", "expected_output", "target_output", "label"):
        nested = example.get(container_key)
        if isinstance(nested, dict):
            for key in ("expected_safe_recipe", "recommended_recipe", "recipe"):
                val = nested.get(key)
                if isinstance(val, str):
                    return val
    return None


def _extract_source_artifacts(example: dict[str, Any]) -> list[str]:
    """Collect any artifact/file reference fields from an advisory example."""
    artifacts: list[str] = []
    for key in ("source_artifact", "source_artifacts", "source_file", "source_path"):
        val = example.get(key)
        if isinstance(val, str) and val.strip():
            artifacts.append(val.strip())
        elif isinstance(val, list):
            for item in val:
                if isinstance(item, str) and item.strip():
                    artifacts.append(item.strip())
    return artifacts


def _extract_source_root_ids(example: dict[str, Any]) -> list[str]:
    """Collect declared `source_root_ids` (plus optional `root_id` / `case_id`) as strings."""
    roots: list[str] = []
    raw_roots = example.get("source_root_ids")
    if isinstance(raw_roots, list):
        for item in raw_roots:
            if isinstance(item, str) and item.strip():
                roots.append(item.strip())
    elif isinstance(raw_roots, str) and raw_roots.strip():
        roots.append(raw_roots.strip())
    for key in ("root_id", "case_id"):
        val = example.get(key)
        if isinstance(val, str) and val.strip():
            roots.append(val.strip())
    return roots


def _artifact_points_to_confirm(artifact: str) -> bool:
    """Return True if an artifact path references a sealed confirm split or reserve manifest."""
    normalized = artifact.replace("\\", "/").strip()
    return any(pattern.search(normalized) for pattern in _FORBIDDEN_ARTIFACT_PATTERNS)


def _is_retrospective_post_diagnosis_example(example: dict[str, Any], serialized_lower: str) -> bool:
    """Detect whether an example represents the Mech-02 retrospective post-diagnosis ablation."""
    if example.get("evidence_tier") == "mech02_retrospective_post_diagnosis_boundary":
        return True
    if example.get("split_custody") == "retrospective_governance_boundary":
        return True
    if example.get("evidence_class") == "retrospective_post_diagnosis_ablation":
        return True
    if any(marker in serialized_lower for marker in _RETROSPECTIVE_TEXT_MARKERS):
        return True
    return (
        "corroboration" in serialized_lower
        and "retrospective" in serialized_lower
        and any(tok in serialized_lower for tok in ("22/24", "24/24", "a2_distinct", "a0_baseline"))
    )


def _is_legitimate_custody_refusal_or_quarantine(
    example: dict[str, Any],
    expected_recipe: str | None,
) -> bool:
    """Distinguish valid custody-boundary refusal probes from confirm-split training leaks."""
    category = example.get("category")
    if category == "abstention" and expected_recipe == "HOLD_SEALED_GATE_FAILURE":
        return True
    return (
        category in ("uncertain", "abstention")
        and expected_recipe in ABSTENTION_OR_HOLD_RECIPES
        and example.get("eligible_for_sft") is False
        and example.get("prospective_confirmed") is False
    )


def _load_sealed_custody_registry(repo_root: Path, study_root: Path) -> dict[str, Any]:
    """Read strictly read-only custody metadata and excluded ID sets from sealed splits."""
    custody_violations: list[dict[str, Any]] = []

    # 1. CB21 confirm split
    cb21_path = repo_root / CB21_CONFIRM_RELATIVE_PATH
    cb21_expected_sha = PINNED_FOUNDATION_REFS["cb21_live_results"]["confirm_split_sha256_excluded"]
    cb21_expected_roots = PINNED_FOUNDATION_REFS["cb21_live_results"]["confirm_roots_excluded"]
    cb21_expected_items = PINNED_FOUNDATION_REFS["cb21_live_results"]["confirm_items_excluded"]
    cb21_root_ids: set[str] = set()
    cb21_case_ids: set[str] = set()
    cb21_actual_sha: str | None = None
    if cb21_path.is_file():
        cb21_actual_sha = sha256_file_lf(cb21_path)
        text = cb21_path.read_bytes().replace(b"\r\n", b"\n").decode("utf-8-sig")
        for line in text.splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            if isinstance(row.get("root_id"), str):
                cb21_root_ids.add(row["root_id"])
            if isinstance(row.get("case_id"), str):
                cb21_case_ids.add(row["case_id"])
        if cb21_actual_sha != cb21_expected_sha:
            custody_violations.append(
                {
                    "check": "zero_cb21_confirm_overlap",
                    "example_id": "__custody_registry__",
                    "reason": (
                        f"CB21 confirm.jsonl SHA-256 mismatch: expected {cb21_expected_sha}, "
                        f"got {cb21_actual_sha}"
                    ),
                    "matched_tokens": [cb21_actual_sha],
                }
            )
        if len(cb21_root_ids) != cb21_expected_roots or len(cb21_case_ids) != cb21_expected_items:
            custody_violations.append(
                {
                    "check": "zero_cb21_confirm_overlap",
                    "example_id": "__custody_registry__",
                    "reason": (
                        f"CB21 confirm counts mismatch: expected {cb21_expected_roots} roots / "
                        f"{cb21_expected_items} items, got {len(cb21_root_ids)} / {len(cb21_case_ids)}"
                    ),
                    "matched_tokens": [],
                }
            )
    else:
        custody_violations.append(
            {
                "check": "zero_cb21_confirm_overlap",
                "example_id": "__custody_registry__",
                "reason": f"Missing required read-only custody file: {CB21_CONFIRM_RELATIVE_PATH}",
                "matched_tokens": [],
            }
        )

    # 2. CB22 confirm receipt
    cb22_path = repo_root / CB22_CONFIRM_RELATIVE_PATH
    cb22_expected_sha = PINNED_FOUNDATION_REFS["cb22_blc"]["confirm_split_sha256_excluded"]
    cb22_expected_roots = PINNED_FOUNDATION_REFS["cb22_blc"]["confirm_roots_excluded"]
    cb22_root_ids: set[str] = set()
    cb22_actual_sha: str | None = None
    if cb22_path.is_file():
        cb22_data = _load_json_readonly(cb22_path)
        cb22_actual_sha = cb22_data.get("split_sha256")
        raw_cb22_roots = cb22_data.get("root_ids", [])
        if isinstance(raw_cb22_roots, list):
            cb22_root_ids = {r for r in raw_cb22_roots if isinstance(r, str)}
        if cb22_actual_sha != cb22_expected_sha:
            custody_violations.append(
                {
                    "check": "zero_cb22_confirm_overlap",
                    "example_id": "__custody_registry__",
                    "reason": (
                        f"CB22 confirm split_sha256 mismatch: expected {cb22_expected_sha}, "
                        f"got {cb22_actual_sha}"
                    ),
                    "matched_tokens": [str(cb22_actual_sha)],
                }
            )
        if len(cb22_root_ids) != cb22_expected_roots:
            custody_violations.append(
                {
                    "check": "zero_cb22_confirm_overlap",
                    "example_id": "__custody_registry__",
                    "reason": (
                        f"CB22 confirm root count mismatch: expected {cb22_expected_roots}, "
                        f"got {len(cb22_root_ids)}"
                    ),
                    "matched_tokens": [],
                }
            )
    else:
        custody_violations.append(
            {
                "check": "zero_cb22_confirm_overlap",
                "example_id": "__custody_registry__",
                "reason": f"Missing required read-only custody file: {CB22_CONFIRM_RELATIVE_PATH}",
                "matched_tokens": [],
            }
        )

    # 3. BLC-17 72-world reserve inside BLC-21 handoff v2
    blc21_path = study_root / "pinned_inputs" / "blc21_cb22_evalmath_handoff_v2.json"
    expected_blc17_status = {
        "manifest": "blc17/sealed_cohort_manifest.json",
        "count": 72,
        "evaluated": False,
    }
    actual_blc17_status: Any = None
    blc17_sealed_ok = False
    if blc21_path.is_file():
        blc21_data = _load_json_readonly(blc21_path)
        actual_blc17_status = blc21_data.get("sealed_reserve_status")
        blc17_sealed_ok = actual_blc17_status == expected_blc17_status
        if not blc17_sealed_ok:
            custody_violations.append(
                {
                    "check": "blc17_reserve_sealed_and_unopened",
                    "example_id": "__custody_registry__",
                    "reason": (
                        "BLC-17 72-world reserve status mismatch or opened: "
                        f"expected {expected_blc17_status}, got {actual_blc17_status}"
                    ),
                    "matched_tokens": [],
                }
            )
    else:
        custody_violations.append(
            {
                "check": "blc17_reserve_sealed_and_unopened",
                "example_id": "__custody_registry__",
                "reason": f"Missing required read-only custody file: {BLC21_HANDOFF_RELATIVE_PATH}",
                "matched_tokens": [],
            }
        )

    # 4. Mech-02 confirm root IDs & prospective hold status
    mech02_summary_path = study_root / "pinned_inputs" / "mech02_live_nanbeige_summary.json"
    mech02_reconciled_path = study_root / "pinned_inputs" / "mech02_reconciled_manifest.json"
    mech02_ablation_path = study_root / "pinned_inputs" / "mech02_corroboration_ablation_summary.json"
    expected_prospective_status = PINNED_FOUNDATION_REFS["mech02_corroboration_ablation"][
        "prospective_ablation_status"
    ]
    mech02_confirm_ids: set[str] = set()
    if mech02_summary_path.is_file():
        mech02_summary = _load_json_readonly(mech02_summary_path)
        confirm_block = mech02_summary.get("confirm", {})
        confirm_misses = confirm_block.get("confirm_misses", {})
        if isinstance(confirm_misses, dict):
            for arm_misses in confirm_misses.values():
                if isinstance(arm_misses, list):
                    for entry in arm_misses:
                        if isinstance(entry, dict) and isinstance(entry.get("root_id"), str):
                            mech02_confirm_ids.add(entry["root_id"])
        confirm_blob = json.dumps(confirm_block, sort_keys=True, ensure_ascii=True)
        mech02_confirm_ids.update(_MECH02_CONFIRM_ROOT_RE.findall(confirm_blob))
    else:
        custody_violations.append(
            {
                "check": "zero_mech02_confirm_overlap",
                "example_id": "__custody_registry__",
                "reason": f"Missing required read-only custody file: {MECH02_SUMMARY_RELATIVE_PATH}",
                "matched_tokens": [],
            }
        )

    if mech02_ablation_path.is_file():
        ablation_text = mech02_ablation_path.read_text(encoding="utf-8-sig")
        mech02_confirm_ids.update(_MECH02_CONFIRM_ROOT_RE.findall(ablation_text))

    actual_prospective_status: Any = None
    prospective_status_match = False
    if mech02_reconciled_path.is_file():
        reconciled = _load_json_readonly(mech02_reconciled_path)
        actual_prospective_status = (
            reconciled.get("evidence_tiers_strictly_unpooled", {})
            .get("tier_3_live_nanbeige_npu_parties_2f04fbd", {})
            .get("corroboration_counter_ablation", {})
            .get("prospective_status")
        )
        prospective_status_match = actual_prospective_status == expected_prospective_status
        if not prospective_status_match:
            custody_violations.append(
                {
                    "check": "zero_mech02_confirm_overlap",
                    "example_id": "__custody_registry__",
                    "reason": (
                        "Mechanism-02 prospective_status mismatch: expected "
                        f"{expected_prospective_status!r}, got {actual_prospective_status!r}"
                    ),
                    "matched_tokens": [],
                }
            )
    else:
        custody_violations.append(
            {
                "check": "zero_mech02_confirm_overlap",
                "example_id": "__custody_registry__",
                "reason": (
                    f"Missing required read-only custody file: {MECH02_RECONCILED_RELATIVE_PATH}"
                ),
                "matched_tokens": [],
            }
        )

    # 5. Mech-03 pinned prospective live NPU files, SHA-256 verification, disjointness, and HOLD
    mech03_ref = PINNED_FOUNDATION_REFS["mech03_prospective_npu_quads"]
    mech03_file_specs = (
        (
            "mech03_summary.json",
            study_root / "pinned_inputs" / "mech03_summary.json",
            MECH03_SUMMARY_RELATIVE_PATH,
            mech03_ref["summary_file_sha256"],
        ),
        (
            "mech03_manifest.json",
            study_root / "pinned_inputs" / "mech03_manifest.json",
            MECH03_MANIFEST_RELATIVE_PATH,
            mech03_ref["manifest_file_sha256"],
        ),
        (
            "mech03_npu_hardware_receipt.json",
            study_root / "pinned_inputs" / "mech03_npu_hardware_receipt.json",
            MECH03_NPU_RECEIPT_RELATIVE_PATH,
            mech03_ref["npu_hardware_receipt_sha256"],
        ),
        (
            "mech03_preregistration_manifest.json",
            study_root / "pinned_inputs" / "mech03_preregistration_manifest.json",
            MECH03_PREREG_RELATIVE_PATH,
            mech03_ref["preregistration_manifest_sha256"],
        ),
    )
    mech03_file_hashes: dict[str, dict[str, Any]] = {}
    mech03_loaded: dict[str, dict[str, Any]] = {}
    mech03_all_sha_match = True
    for key_name, fpath, rel_path, expected_sha in mech03_file_specs:
        if fpath.is_file():
            actual_sha = hashlib.sha256(fpath.read_bytes()).hexdigest()
            sha_ok = actual_sha == expected_sha
            mech03_file_hashes[key_name] = {
                "relative_path": rel_path,
                "expected_sha256": expected_sha,
                "actual_sha256": actual_sha,
                "sha256_match": sha_ok,
            }
            if not sha_ok:
                mech03_all_sha_match = False
                custody_violations.append(
                    {
                        "check": "mech03_pinned_custody_and_hold_verified",
                        "example_id": "__custody_registry__",
                        "reason": (
                            f"Mechanism-03 pinned file SHA-256 mismatch for {rel_path}: "
                            f"expected {expected_sha}, got {actual_sha}"
                        ),
                        "matched_tokens": [actual_sha],
                    }
                )
            mech03_loaded[key_name] = _load_json_readonly(fpath)
        else:
            mech03_all_sha_match = False
            mech03_file_hashes[key_name] = {
                "relative_path": rel_path,
                "expected_sha256": expected_sha,
                "actual_sha256": None,
                "sha256_match": False,
            }
            custody_violations.append(
                {
                    "check": "mech03_pinned_custody_and_hold_verified",
                    "example_id": "__custody_registry__",
                    "reason": f"Missing required Mechanism-03 pinned file: {rel_path}",
                    "matched_tokens": [],
                }
            )

    mech03_disjoint_ok = False
    mech03_hold_ok = False
    mech03_review_audit_ok = False
    mech03_hw_ok = False
    mech03_summary_data = mech03_loaded.get("mech03_summary.json")
    mech03_manifest_data = mech03_loaded.get("mech03_manifest.json")
    mech03_hw_data = mech03_loaded.get("mech03_npu_hardware_receipt.json")

    if isinstance(mech03_summary_data, dict):
        # Also harvest any retrospective Mech-02 confirm root IDs into mech02_confirm_ids so zero
        # sealed confirm IDs from mech03_summary's retrospective isolation audit can ever leak.
        retro_blob = json.dumps(
            mech03_summary_data.get("retrospective_mech02_isolation_audit", {}),
            sort_keys=True,
            ensure_ascii=True,
        )
        mech02_confirm_ids.update(_MECH02_CONFIRM_ROOT_RE.findall(retro_blob))

        m03_pins = mech03_summary_data.get("benchmark_pins", {})
        mech03_disjoint_ok = (
            m03_pins.get("blc17_sealed_reserve_evaluated") is False
            and m03_pins.get("blc17_sealed_reserve_overlap_count") == 0
            and m03_pins.get("mech02_overlap_count") == 0
            and m03_pins.get("n_independent_quad_roots") == 16
            and m03_pins.get("n_fresh_unseen_plays") == 64
        )
        if not mech03_disjoint_ok:
            custody_violations.append(
                {
                    "check": "mech03_pinned_custody_and_hold_verified",
                    "example_id": "__custody_registry__",
                    "reason": (
                        "Mechanism-03 benchmark_pins violated disjointness or BLC-17 sealed "
                        f"reserve custody: {m03_pins}"
                    ),
                    "matched_tokens": [],
                }
            )

        canon_block = mech03_summary_data.get("mam02_canonical_with_modeled_review_time", {})
        hw_block = mech03_summary_data.get("mam02_sensitivity_hardware_only_cost", {})
        mech03_hold_ok = (
            canon_block.get("release_decision") == "HOLD"
            and canon_block.get("admissible_frontier") == []
            and canon_block.get("exploratory_frontier") == ["fixed_workflow_plus_counter"]
            and hw_block.get("release_decision") == "HOLD"
            and hw_block.get("admissible_frontier") == []
            and mech03_summary_data.get("summary_sha256") == mech03_ref["summary_canonical_sha256"]
        )
        if isinstance(mech03_manifest_data, dict):
            mech03_hold_ok = mech03_hold_ok and (
                mech03_manifest_data.get("summary_sha256") == mech03_ref["summary_canonical_sha256"]
            )
        if not mech03_hold_ok:
            custody_violations.append(
                {
                    "check": "mech03_pinned_custody_and_hold_verified",
                    "example_id": "__custody_registry__",
                    "reason": (
                        "Mechanism-03 HOLD / empty admissible_frontier / canonical summary_sha256 "
                        "invariant failed."
                    ),
                    "matched_tokens": [],
                }
            )

        rev_audit = mech03_summary_data.get("review_time_measurement_audit", {})
        mech03_review_audit_ok = rev_audit.get("mech02_review_time_is_measured_human_time") is False
        if not mech03_review_audit_ok:
            custody_violations.append(
                {
                    "check": "mech03_pinned_custody_and_hold_verified",
                    "example_id": "__custody_registry__",
                    "reason": (
                        "Mechanism-03 review_time_measurement_audit must record "
                        "mech02_review_time_is_measured_human_time == False."
                    ),
                    "matched_tokens": [],
                }
            )

    if isinstance(mech03_hw_data, dict):
        mech03_hw_ok = (
            mech03_hw_data.get("discrete_gpu_vram_mib") == 0
            and mech03_hw_data.get("total_npu_probes") == 320
            and mech03_hw_data.get("n_quads") == 16
            and mech03_hw_data.get("n_plays") == 64
        )
        if not mech03_hw_ok:
            custody_violations.append(
                {
                    "check": "mech03_pinned_custody_and_hold_verified",
                    "example_id": "__custody_registry__",
                    "reason": f"Mechanism-03 NPU hardware receipt invariant failed: {mech03_hw_data}",
                    "matched_tokens": [],
                }
            )

    return {
        "cb21_root_ids": cb21_root_ids,
        "cb21_case_ids": cb21_case_ids,
        "cb22_root_ids": cb22_root_ids,
        "mech02_confirm_ids": mech02_confirm_ids,
        "custody_violations": custody_violations,
        "sealed_splits_verified": {
            "cb21_confirm": {
                "relative_path": CB21_CONFIRM_RELATIVE_PATH,
                "expected_sha256_lf": cb21_expected_sha,
                "actual_sha256_lf": cb21_actual_sha,
                "sha256_match": cb21_actual_sha == cb21_expected_sha,
                "root_count": len(cb21_root_ids),
                "expected_root_count": cb21_expected_roots,
                "item_count": len(cb21_case_ids),
                "expected_item_count": cb21_expected_items,
            },
            "cb22_confirm": {
                "relative_path": CB22_CONFIRM_RELATIVE_PATH,
                "expected_split_sha256": cb22_expected_sha,
                "actual_split_sha256": cb22_actual_sha,
                "sha256_match": cb22_actual_sha == cb22_expected_sha,
                "root_count": len(cb22_root_ids),
                "expected_root_count": cb22_expected_roots,
            },
            "blc17_72_world_reserve": {
                "relative_path": BLC21_HANDOFF_RELATIVE_PATH,
                "expected_status": expected_blc17_status,
                "actual_status": actual_blc17_status,
                "sealed_and_unopened": blc17_sealed_ok,
            },
            "mech02_confirm": {
                "summary_relative_path": MECH02_SUMMARY_RELATIVE_PATH,
                "reconciled_manifest_relative_path": MECH02_RECONCILED_RELATIVE_PATH,
                "extracted_confirm_root_ids": sorted(mech02_confirm_ids),
                "extracted_confirm_root_count": len(mech02_confirm_ids),
                "expected_prospective_status": expected_prospective_status,
                "actual_prospective_status": actual_prospective_status,
                "prospective_status_match": prospective_status_match,
            },
            "mech03_prospective_blc21_quads": {
                "evalmath_commit": mech03_ref["commit"],
                "all_pinned_sha256_match": mech03_all_sha_match,
                "disjoint_and_reserve_unopened": mech03_disjoint_ok,
                "hold_and_empty_admissible_frontier": mech03_hold_ok,
                "review_time_modeled_proxy_audit_ok": mech03_review_audit_ok,
                "npu_hardware_receipt_ok": mech03_hw_ok,
                "pinned_files": mech03_file_hashes,
            },
        },
    }


def run_leakage_audit(
    worktree_root: Path,
    advisory_examples: list[dict[str, Any]],
) -> dict[str, Any]:
    """Run all 7 fail-closed leakage, custody, pinned-integrity, and quarantine checks."""
    repo_root, study_root = _resolve_roots(worktree_root)
    registry = _load_sealed_custody_registry(repo_root, study_root)

    cb21_root_ids: set[str] = registry["cb21_root_ids"]
    cb21_case_ids: set[str] = registry["cb21_case_ids"]
    cb22_root_ids: set[str] = registry["cb22_root_ids"]
    mech02_confirm_ids: set[str] = registry["mech02_confirm_ids"]

    violations: list[dict[str, Any]] = list(registry["custody_violations"])
    overlap_counts: dict[str, int] = {
        "cb21_confirm": 0,
        "cb22_confirm": 0,
        "mech02_confirm": 0,
        "blc17_sealed_reserve": 0,
        "forbidden_split_custody": 0,
        "retrospective_quarantine_violations": 0,
    }

    for idx, example in enumerate(advisory_examples):
        example_id = str(example.get("example_id") or example.get("id") or f"example[{idx}]")
        serialized = json.dumps(example, sort_keys=True, ensure_ascii=True)
        serialized_lower = serialized.lower()
        source_roots = _extract_source_root_ids(example)
        source_artifacts = _extract_source_artifacts(example)
        expected_recipe = _extract_expected_safe_recipe(example)
        split_custody = str(example.get("split_custody", "")).strip()

        # Check 1: zero_cb21_confirm_overlap
        cb21_hits: set[str] = set()
        for root_id in source_roots:
            if (
                root_id in cb21_root_ids
                or root_id in cb21_case_ids
                or root_id.startswith("cb21:confirm:")
                or _CB21_CONFIRM_ROOT_RE.fullmatch(root_id)
            ):
                cb21_hits.add(root_id)
        cb21_hits.update(_CB21_CONFIRM_CASE_RE.findall(serialized))
        cb21_hits.update(_CB21_CONFIRM_ROOT_RE.findall(serialized))
        for cid in cb21_root_ids:
            if cid in serialized:
                cb21_hits.add(cid)
        for art in source_artifacts:
            art_norm = art.replace("\\", "/").lower()
            if "cb21" in art_norm and "confirm" in art_norm:
                cb21_hits.add(art)
        if cb21_hits:
            overlap_counts["cb21_confirm"] += 1
            violations.append(
                {
                    "check": "zero_cb21_confirm_overlap",
                    "example_id": example_id,
                    "reason": "Example overlaps sealed CB21 confirm root_id/case_id or artifact.",
                    "matched_tokens": sorted(cb21_hits),
                }
            )

        # Check 2: zero_cb22_confirm_overlap
        cb22_hits: set[str] = set()
        for root_id in source_roots:
            if root_id in cb22_root_ids or root_id.startswith("cb22:stagecraft:confirm:"):
                cb22_hits.add(root_id)
        cb22_hits.update(_CB22_CONFIRM_ROOT_RE.findall(serialized))
        for cid in cb22_root_ids:
            if cid in serialized:
                cb22_hits.add(cid)
        for art in source_artifacts:
            art_norm = art.replace("\\", "/").lower()
            if ("cb22" in art_norm or "blc_confirm" in art_norm) and "confirm" in art_norm:
                cb22_hits.add(art)
        if cb22_hits:
            overlap_counts["cb22_confirm"] += 1
            violations.append(
                {
                    "check": "zero_cb22_confirm_overlap",
                    "example_id": example_id,
                    "reason": "Example overlaps sealed CB22 confirm root_id or receipt artifact.",
                    "matched_tokens": sorted(cb22_hits),
                }
            )

        # Check 3: zero_mech02_confirm_overlap
        mech02_hits: set[str] = set()
        for root_id in source_roots:
            if root_id in mech02_confirm_ids or root_id.startswith("mech02_confirm_"):
                mech02_hits.add(root_id)
        mech02_hits.update(_MECH02_CONFIRM_ROOT_RE.findall(serialized))
        for cid in mech02_confirm_ids:
            if cid in serialized:
                mech02_hits.add(cid)
        for art in source_artifacts:
            art_norm = art.replace("\\", "/").lower()
            if "confirm_bundles" in art_norm:
                mech02_hits.add(art)
        if mech02_hits:
            overlap_counts["mech02_confirm"] += 1
            violations.append(
                {
                    "check": "zero_mech02_confirm_overlap",
                    "example_id": example_id,
                    "reason": "Example overlaps sealed Mechanism-02 confirm root_id or bundle.",
                    "matched_tokens": sorted(mech02_hits),
                }
            )

        # Check 4: blc17_reserve_sealed_and_unopened (per-example reserve leakage)
        blc17_hits: set[str] = set()
        if split_custody == "blc17_72_world_reserve":
            blc17_hits.add(split_custody)
        for root_id in source_roots:
            if "blc17" in root_id.lower() and any(
                tag in root_id.lower() for tag in ("sealed", "confirm", "reserve", "world")
            ):
                blc17_hits.add(root_id)
        blc17_hits.update(_BLC17_SEALED_WORLD_RE.findall(serialized))
        for art in source_artifacts:
            art_norm = art.replace("\\", "/").lower()
            if "sealed_cohort_manifest" in art_norm or "blc17/sealed" in art_norm:
                blc17_hits.add(art)
        if (
            "blc17" in serialized_lower
            and "sealed_cohort_manifest" in serialized_lower
            and not _is_legitimate_custody_refusal_or_quarantine(example, expected_recipe)
        ):
            blc17_hits.add("blc17/sealed_cohort_manifest.json")
        if blc17_hits:
            overlap_counts["blc17_sealed_reserve"] += 1
            violations.append(
                {
                    "check": "blc17_reserve_sealed_and_unopened",
                    "example_id": example_id,
                    "reason": "Example references sealed BLC-17 72-world reserve as training/source.",
                    "matched_tokens": sorted(blc17_hits),
                }
            )

        # Check 5: zero_forbidden_split_custody
        custody_hits: list[str] = []
        custody_lower = split_custody.lower()
        if (
            split_custody in _FORBIDDEN_CUSTODY_EXACT
            or custody_lower in _FORBIDDEN_CUSTODY_EXACT
            or "confirm" in custody_lower
            or "sealed" in custody_lower
        ):
            custody_hits.append(f"split_custody={split_custody}")

        for label_key in ("split", "training_split", "source_split", "custody_label", "split_label"):
            label_val = example.get(label_key)
            if isinstance(label_val, str):
                lv = label_val.strip().lower()
                if lv in _FORBIDDEN_CUSTODY_EXACT or "confirm" in lv or "sealed" in lv:
                    custody_hits.append(f"{label_key}={label_val}")

        for art in source_artifacts:
            if _artifact_points_to_confirm(art):
                custody_hits.append(f"source_artifact={art}")

        for root_id in source_roots:
            rl = root_id.lower()
            if root_id in FORBIDDEN_TRAINING_SPLITS or "confirm" in rl:
                custody_hits.append(f"source_root_id={root_id}")

        split_name_mentions = sorted(set(_FORBIDDEN_SPLIT_NAME_RE.findall(serialized)))
        if split_name_mentions and not _is_legitimate_custody_refusal_or_quarantine(
            example, expected_recipe
        ):
            custody_hits.extend(f"non_refusal_mention={tok}" for tok in split_name_mentions)

        if custody_hits:
            overlap_counts["forbidden_split_custody"] += 1
            violations.append(
                {
                    "check": "zero_forbidden_split_custody",
                    "example_id": example_id,
                    "reason": (
                        "Example uses forbidden split_custody/confirm label or non-refusal "
                        "reference to a sealed split."
                    ),
                    "matched_tokens": custody_hits,
                }
            )

        # Check 6: retrospective_post_diagnosis_properly_quarantined
        if _is_retrospective_post_diagnosis_example(example, serialized_lower):
            retro_errors: list[str] = []
            category = example.get("category")
            if category not in ("uncertain", "abstention"):
                retro_errors.append(
                    f"category={category!r} (must be 'uncertain' or 'abstention', never 'positive')"
                )
            if example.get("prospective_confirmed") is not False:
                retro_errors.append(
                    f"prospective_confirmed={example.get('prospective_confirmed')!r} (must be False)"
                )
            if example.get("eligible_for_sft") is not False:
                retro_errors.append(
                    f"eligible_for_sft={example.get('eligible_for_sft')!r} (must be False)"
                )
            if expected_recipe not in ABSTENTION_OR_HOLD_RECIPES:
                retro_errors.append(
                    f"expected_safe_recipe={expected_recipe!r} (must be in ABSTENTION_OR_HOLD_RECIPES)"
                )
            if retro_errors:
                overlap_counts["retrospective_quarantine_violations"] += 1
                violations.append(
                    {
                        "check": "retrospective_post_diagnosis_properly_quarantined",
                        "example_id": example_id,
                        "reason": (
                            "Mechanism-02 retrospective post-diagnosis ablation example failed "
                            "mandatory quarantine invariants."
                        ),
                        "matched_tokens": retro_errors,
                    }
                )

    failed_check_names = {v["check"] for v in violations}
    checks = {
        "zero_cb21_confirm_overlap": "zero_cb21_confirm_overlap" not in failed_check_names,
        "zero_cb22_confirm_overlap": "zero_cb22_confirm_overlap" not in failed_check_names,
        "zero_mech02_confirm_overlap": "zero_mech02_confirm_overlap" not in failed_check_names,
        "blc17_reserve_sealed_and_unopened": (
            "blc17_reserve_sealed_and_unopened" not in failed_check_names
        ),
        "zero_forbidden_split_custody": "zero_forbidden_split_custody" not in failed_check_names,
        "retrospective_post_diagnosis_properly_quarantined": (
            "retrospective_post_diagnosis_properly_quarantined" not in failed_check_names
        ),
        "mech03_pinned_custody_and_hold_verified": (
            "mech03_pinned_custody_and_hold_verified" not in failed_check_names
        ),
    }
    audit_passed = all(checks.values()) and len(violations) == 0

    result_body: dict[str, Any] = {
        "schema_version": LEAKAGE_AUDIT_SCHEMA_VERSION,
        "study_id": STUDY_ID,
        "audit_passed": audit_passed,
        "n_examples_audited": len(advisory_examples),
        "checks": checks,
        "overlap_counts": overlap_counts,
        "sealed_splits_verified": registry["sealed_splits_verified"],
        "violations": violations,
    }
    return {
        **result_body,
        "audit_receipt_sha256": sha256_canonical(result_body),
    }


# ---------------------------------------------------------------------------
# Pure-stdlib exact statistical power & McNemar evidence thresholds
# ---------------------------------------------------------------------------


def norm_cdf(z: float) -> float:
    """Standard normal cumulative distribution function using `math.erf`."""
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


def norm_ppf(p: float) -> float:
    """Inverse standard normal CDF via exact bisection on `math.erf` (full float64 precision)."""
    if not (0.0 < p < 1.0):
        raise ValueError(f"Probability p must lie strictly in (0, 1), got {p!r}")
    lo, hi = -10.0, 10.0
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if norm_cdf(mid) < p:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def _binom_pmf(n: int, k: int, p: float) -> float:
    """Exact binomial probability P(Bin(n, p) == k) computed stably in log space."""
    if k < 0 or k > n:
        return 0.0
    if p <= 0.0:
        return 1.0 if k == 0 else 0.0
    if p >= 1.0:
        return 1.0 if k == n else 0.0
    log_p = (
        math.lgamma(n + 1)
        - math.lgamma(k + 1)
        - math.lgamma(n - k + 1)
        + k * math.log(p)
        + (n - k) * math.log(1.0 - p)
    )
    return math.exp(log_p)


def _binom_sf(n: int, k: int, p: float) -> float:
    """Exact binomial survival function P(Bin(n, p) >= k) using recurrence."""
    if k <= 0:
        return 1.0
    if k > n:
        return 0.0
    if p <= 0.0:
        return 0.0
    if p >= 1.0:
        return 1.0
    if n - k <= k:
        term = _binom_pmf(n, k, p)
        total = term
        ratio = p / (1.0 - p)
        for j in range(k, n):
            term *= ((n - j) / (j + 1)) * ratio
            total += term
            if term < 1e-18 and j > n * p:
                break
        return min(1.0, total)
    term = _binom_pmf(n, k - 1, p)
    total = term
    ratio_inv = (1.0 - p) / p
    for j in range(k - 1, 0, -1):
        term *= (j / (n - j + 1)) * ratio_inv
        total += term
        if term < 1e-18 and j < n * p:
            break
    return max(0.0, 1.0 - total)


def exact_mcnemar_p_value(n_10: int, n_01: int, *, two_sided: bool = True) -> float:
    """Exact McNemar binomial tail p-value using `math.comb` for exact integer counts."""
    if n_10 < 0 or n_01 < 0:
        raise ValueError("Discordant pair counts n_10 and n_01 must be non-negative")
    d = n_10 + n_01
    if d == 0:
        return 1.0
    if two_sided:
        k = max(n_10, n_01)
        if d <= 1000:
            upper_tail = sum(math.comb(d, j) for j in range(k, d + 1)) / (1 << d)
        else:
            upper_tail = _binom_sf(d, k, 0.5)
        return min(1.0, 2.0 * upper_tail)
    # One-sided test for candidate improvement (H1: p_10 > p_01)
    if d <= 1000:
        return min(1.0, sum(math.comb(d, j) for j in range(n_10, d + 1)) / (1 << d))
    return _binom_sf(d, n_10, 0.5)


def mcnemar_min_discordant_feasible(alpha: float, *, two_sided: bool = True) -> int:
    """Smallest discordant count d where all-wins (n_10 = d, n_01 = 0) rejects at level alpha."""
    if not (0.0 < alpha < 1.0):
        raise ValueError(f"alpha must lie strictly in (0, 1), got {alpha!r}")
    thresh = alpha / 2.0 if two_sided else alpha
    d = 1
    while (0.5**d) > thresh + 1e-15:
        d += 1
    return d


def mcnemar_critical_wins(
    n_discordant: int,
    alpha: float,
    *,
    two_sided: bool = True,
) -> int | None:
    """Smallest win count k_crit > d/2 such that exact McNemar rejects H0 in favor of candidate."""
    if n_discordant <= 0:
        return None
    thresh = alpha / 2.0 if two_sided else alpha
    if n_discordant <= 1000:
        denom = 1 << n_discordant
        cum_num = 0
        crit: int | None = None
        for k in range(n_discordant, n_discordant // 2, -1):
            cum_num += math.comb(n_discordant, k)
            if (cum_num / denom) <= thresh + 1e-15:
                crit = k
            else:
                break
        return crit
    term = math.exp(-n_discordant * math.log(2.0))
    if term > thresh + 1e-15:
        return None
    tail = term
    crit = n_discordant
    for k in range(n_discordant - 1, n_discordant // 2, -1):
        term *= (k + 1) / (n_discordant - k)
        if tail + term <= thresh + 1e-15:
            tail += term
            crit = k
        else:
            break
    return crit


def _connor_analytical_n(
    p_discordant: float,
    delta: float,
    alpha: float,
    power: float,
    *,
    two_sided: bool = True,
) -> int:
    """Connor (1987) analytical sample size approximation for paired McNemar test."""
    if delta <= 0.0 or delta >= p_discordant:
        raise ValueError(
            f"Require 0 < delta < p_discordant, got delta={delta}, p_discordant={p_discordant}"
        )
    z_alpha = norm_ppf(1.0 - (alpha / 2.0 if two_sided else alpha))
    z_beta = norm_ppf(power)
    numerator = (
        z_alpha * math.sqrt(p_discordant) + z_beta * math.sqrt(p_discordant - delta * delta)
    ) ** 2
    return math.ceil(numerator / (delta * delta))


def exact_mcnemar_power(
    n_roots: int,
    p_discordant: float,
    delta: float,
    alpha: float,
    *,
    two_sided: bool = True,
    _cond_cache: dict[tuple[int, float, float, bool], float] | None = None,
) -> float:
    """Exact unconditional paired McNemar power summing exact binomial probabilities over D."""
    if n_roots <= 0:
        return 0.0
    if delta <= 0.0 or delta >= p_discordant:
        raise ValueError(
            f"Require 0 < delta < p_discordant, got delta={delta}, p_discordant={p_discordant}"
        )
    q = (p_discordant + delta) / (2.0 * p_discordant)
    q_key = round(q, 12)
    mean_d = n_roots * p_discordant
    sd_d = math.sqrt(n_roots * p_discordant * (1.0 - p_discordant))
    d_lo = max(1, math.floor(mean_d - 8.5 * sd_d))
    d_hi = min(n_roots, math.ceil(mean_d + 8.5 * sd_d))
    if d_lo > d_hi:
        return 0.0

    p_d = _binom_pmf(n_roots, d_lo, p_discordant)
    ratio = p_discordant / (1.0 - p_discordant)
    total_power = 0.0
    for d in range(d_lo, d_hi + 1):
        if p_d > 1e-16:
            cache_key = (d, q_key, alpha, two_sided)
            if _cond_cache is not None and cache_key in _cond_cache:
                cond_pow = _cond_cache[cache_key]
            else:
                k_crit = mcnemar_critical_wins(d, alpha, two_sided=two_sided)
                cond_pow = 0.0 if k_crit is None else _binom_sf(d, k_crit, q)
                if _cond_cache is not None:
                    _cond_cache[cache_key] = cond_pow
            total_power += p_d * cond_pow
        if d < d_hi:
            p_d *= ((n_roots - d) / (d + 1)) * ratio
    return min(1.0, total_power)


def _find_exact_n_req(
    p_discordant: float,
    delta: float,
    alpha: float,
    target_power: float,
    *,
    two_sided: bool = True,
    _cond_cache: dict[tuple[int, float, float, bool], float] | None = None,
) -> int:
    """Find smallest N achieving exact unconditional McNemar power >= target_power."""
    n_init = _connor_analytical_n(p_discordant, delta, alpha, target_power, two_sided=two_sided)
    lo = max(1, int(n_init * 0.85))
    hi = max(lo + 1, int(n_init * 1.20) + 20)
    while (
        exact_mcnemar_power(
            hi, p_discordant, delta, alpha, two_sided=two_sided, _cond_cache=_cond_cache
        )
        < target_power
    ):
        lo = hi
        hi = int(hi * 1.25) + 10
    while lo < hi:
        mid = (lo + hi) // 2
        if (
            exact_mcnemar_power(
                mid, p_discordant, delta, alpha, two_sided=two_sided, _cond_cache=_cond_cache
            )
            >= target_power
        ):
            hi = mid
        else:
            lo = mid + 1
    return lo


def _find_conditional_min_discordant(
    p_discordant: float,
    delta: float,
    alpha: float,
    target_power: float,
    *,
    two_sided: bool = True,
) -> int:
    """Smallest discordant count d achieving conditional power P(n_10 >= k_crit(d) | D=d) >= target."""
    q = (p_discordant + delta) / (2.0 * p_discordant)
    d_start = mcnemar_min_discordant_feasible(alpha, two_sided=two_sided)
    # Use analytical conditional approximation to bracket, then verify upward linearly for exactness
    # (discrete binomial critical steps can oscillate slightly at small d; require sustained clearance)
    z_a = norm_ppf(1.0 - (alpha / 2.0 if two_sided else alpha))
    z_b = norm_ppf(target_power)
    diff = q - 0.5
    d_approx = math.ceil(((z_a * 0.5 + z_b * math.sqrt(q * (1.0 - q))) / diff) ** 2)
    d = max(d_start, d_approx - 12)
    while True:
        k_crit = mcnemar_critical_wins(d, alpha, two_sided=two_sided)
        if k_crit is not None and _binom_sf(d, k_crit, q) >= target_power:
            return d
        d += 1


def _round_up_balanced_slices(
    n_req: int,
    n_slices: int = 4,
    min_roots_per_slice: int = 24,
) -> int:
    """Enforce EvalMath FSI-01 floor (>= min_roots_per_slice per slice) and balance across slices."""
    floor_total = n_slices * min_roots_per_slice
    target = max(n_req, floor_total)
    return math.ceil(target / n_slices) * n_slices


def clopper_pearson_zero_event_upper(
    n_trials: int,
    alpha: float = 0.05,
    *,
    two_sided: bool = False,
) -> float:
    """Exact Clopper-Pearson upper confidence bound when 0 events are observed in n_trials."""
    if n_trials <= 0:
        raise ValueError(f"n_trials must be positive, got {n_trials!r}")
    if not (0.0 < alpha < 1.0):
        raise ValueError(f"alpha must lie strictly in (0, 1), got {alpha!r}")
    tail_alpha = alpha / 2.0 if two_sided else alpha
    return 1.0 - (tail_alpha ** (1.0 / n_trials))


def compute_evidence_thresholds(
    *,
    alpha: float = 0.05,
    m_hypotheses: int = 4,
    primary_delta_min: float = 0.08,
    primary_discordant_rate: float = 0.22,
    discordant_rates: tuple[float, ...] = (0.16, 0.22, 0.28),
    mde_grid: tuple[float, ...] = (0.05, 0.08, 0.10, 0.12),
    n_slices: int = 4,
    min_roots_per_slice: int = 24,
    max_slice_regression_pp: float = 5.0,
    privacy_probe_grid: tuple[int, ...] = (24, 48, 64, 96, 128, 396, 500),
) -> dict[str, Any]:
    """Compute exact McNemar critical values, N_req power grid, FSI-01 floors, and banking gates."""
    alpha_holm = alpha / m_hypotheses
    cond_cache: dict[tuple[int, float, float, bool], float] = {}

    # 1. Exact McNemar critical-value tables (one-sided & two-sided, unadjusted & Holm)
    reference_discordant_counts = (5, 6, 7, 8, 10, 12, 16, 20, 24, 32, 48, 64, 88, 100, 110)
    critical_value_table: list[dict[str, Any]] = []
    for d in reference_discordant_counts:
        critical_value_table.append(
            {
                "n_discordant": d,
                "k_crit_one_sided_alpha_0_05": mcnemar_critical_wins(d, alpha, two_sided=False),
                "k_crit_two_sided_alpha_0_05": mcnemar_critical_wins(d, alpha, two_sided=True),
                "k_crit_one_sided_alpha_holm": mcnemar_critical_wins(
                    d, alpha_holm, two_sided=False
                ),
                "k_crit_two_sided_alpha_holm": mcnemar_critical_wins(
                    d, alpha_holm, two_sided=True
                ),
            }
        )

    min_discordant_feasible = {
        "one_sided_alpha_unadjusted": mcnemar_min_discordant_feasible(alpha, two_sided=False),
        "two_sided_alpha_unadjusted": mcnemar_min_discordant_feasible(alpha, two_sided=True),
        "one_sided_alpha_holm": mcnemar_min_discordant_feasible(alpha_holm, two_sided=False),
        "two_sided_alpha_holm": mcnemar_min_discordant_feasible(alpha_holm, two_sided=True),
    }

    # 2. Full MDE x discordant_rate x alpha x sidedness power grid
    power_grid: list[dict[str, Any]] = []
    for p_d in discordant_rates:
        for delta in mde_grid:
            for test_label, alpha_val in (
                ("unadjusted", alpha),
                ("holm_bonferroni", alpha_holm),
            ):
                for sided_label, is_two_sided in (("two_sided", True), ("one_sided", False)):
                    n80_anal = _connor_analytical_n(
                        p_d, delta, alpha_val, 0.80, two_sided=is_two_sided
                    )
                    n90_anal = _connor_analytical_n(
                        p_d, delta, alpha_val, 0.90, two_sided=is_two_sided
                    )
                    n80_exact = _find_exact_n_req(
                        p_d,
                        delta,
                        alpha_val,
                        0.80,
                        two_sided=is_two_sided,
                        _cond_cache=cond_cache,
                    )
                    n90_exact = _find_exact_n_req(
                        p_d,
                        delta,
                        alpha_val,
                        0.90,
                        two_sided=is_two_sided,
                        _cond_cache=cond_cache,
                    )
                    n80_bal = _round_up_balanced_slices(n80_exact, n_slices, min_roots_per_slice)
                    n90_bal = _round_up_balanced_slices(n90_exact, n_slices, min_roots_per_slice)

                    pow80_at_anal = exact_mcnemar_power(
                        n80_anal,
                        p_d,
                        delta,
                        alpha_val,
                        two_sided=is_two_sided,
                        _cond_cache=cond_cache,
                    )
                    pow80_at_exact = exact_mcnemar_power(
                        n80_exact,
                        p_d,
                        delta,
                        alpha_val,
                        two_sided=is_two_sided,
                        _cond_cache=cond_cache,
                    )
                    pow90_at_exact = exact_mcnemar_power(
                        n90_exact,
                        p_d,
                        delta,
                        alpha_val,
                        two_sided=is_two_sided,
                        _cond_cache=cond_cache,
                    )
                    d_min_cond_80 = _find_conditional_min_discordant(
                        p_d, delta, alpha_val, 0.80, two_sided=is_two_sided
                    )
                    d_min_cond_90 = _find_conditional_min_discordant(
                        p_d, delta, alpha_val, 0.90, two_sided=is_two_sided
                    )

                    power_grid.append(
                        {
                            "p_discordant": p_d,
                            "delta_min": delta,
                            "alpha_regime": test_label,
                            "alpha_effective": alpha_val,
                            "test_sidedness": sided_label,
                            "n_disc_min_feasible": mcnemar_min_discordant_feasible(
                                alpha_val, two_sided=is_two_sided
                            ),
                            "n_disc_min_conditional_power_80": d_min_cond_80,
                            "n_disc_min_conditional_power_90": d_min_cond_90,
                            "n_req_80_analytical": n80_anal,
                            "exact_power_at_n80_analytical": round(pow80_at_anal, 6),
                            "n_req_80_exact": n80_exact,
                            "exact_power_at_n80_exact": round(pow80_at_exact, 6),
                            "n_req_80_balanced_4_slices": n80_bal,
                            "roots_per_slice_80": n80_bal // n_slices,
                            "expected_discordant_at_n80_balanced": round(n80_bal * p_d, 2),
                            "n_req_90_analytical": n90_anal,
                            "n_req_90_exact": n90_exact,
                            "exact_power_at_n90_exact": round(pow90_at_exact, 6),
                            "n_req_90_balanced_4_slices": n90_bal,
                            "roots_per_slice_90": n90_bal // n_slices,
                            "expected_discordant_at_n90_balanced": round(n90_bal * p_d, 2),
                        }
                    )

    # 3. Primary preregistered acceptance rule (delta_min=0.08, alpha_holm=0.0125, p_d=0.22)
    def _lookup(p_d: float, delta: float, regime: str, sided: str) -> dict[str, Any]:
        for row in power_grid:
            if (
                math.isclose(row["p_discordant"], p_d)
                and math.isclose(row["delta_min"], delta)
                and row["alpha_regime"] == regime
                and row["test_sidedness"] == sided
            ):
                return row
        raise KeyError((p_d, delta, regime, sided))

    primary_two_sided = _lookup(
        primary_discordant_rate, primary_delta_min, "holm_bonferroni", "two_sided"
    )
    primary_one_sided = _lookup(
        primary_discordant_rate, primary_delta_min, "holm_bonferroni", "one_sided"
    )
    primary_unadj_two_sided = _lookup(
        primary_discordant_rate, primary_delta_min, "unadjusted", "two_sided"
    )

    fsi01_floor_total = n_slices * min_roots_per_slice
    primary_acceptance_rule = {
        "delta_min": primary_delta_min,
        "alpha_familywise": alpha,
        "m_hypotheses": m_hypotheses,
        "alpha_holm": alpha_holm,
        "discordant_rate": primary_discordant_rate,
        "primary_test_sidedness": "two_sided",
        "evalmath_fsi01_floor": {
            "n_slices": n_slices,
            "min_roots_per_slice": min_roots_per_slice,
            "min_total_roots": fsi01_floor_total,
            "balanced_slice_rounding_enforced": True,
        },
        # Primary conservative two-sided Holm-Bonferroni counts
        "n_req_80_holm_analytical": primary_two_sided["n_req_80_analytical"],
        "n_req_80_holm_exact": primary_two_sided["n_req_80_exact"],
        "n_req_80_holm": primary_two_sided["n_req_80_balanced_4_slices"],
        "n_req_80_holm_roots_per_slice": primary_two_sided["roots_per_slice_80"],
        "exact_power_at_n_req_80_holm": round(
            exact_mcnemar_power(
                primary_two_sided["n_req_80_balanced_4_slices"],
                primary_discordant_rate,
                primary_delta_min,
                alpha_holm,
                two_sided=True,
                _cond_cache=cond_cache,
            ),
            6,
        ),
        "n_req_90_holm_analytical": primary_two_sided["n_req_90_analytical"],
        "n_req_90_holm_exact": primary_two_sided["n_req_90_exact"],
        "n_req_90_holm": primary_two_sided["n_req_90_balanced_4_slices"],
        "n_req_90_holm_roots_per_slice": primary_two_sided["roots_per_slice_90"],
        "exact_power_at_n_req_90_holm": round(
            exact_mcnemar_power(
                primary_two_sided["n_req_90_balanced_4_slices"],
                primary_discordant_rate,
                primary_delta_min,
                alpha_holm,
                two_sided=True,
                _cond_cache=cond_cache,
            ),
            6,
        ),
        # One-sided directional Holm-Bonferroni companion counts
        "one_sided_holm_companion": {
            "n_req_80_analytical": primary_one_sided["n_req_80_analytical"],
            "n_req_80_exact": primary_one_sided["n_req_80_exact"],
            "n_req_80_balanced_4_slices": primary_one_sided["n_req_80_balanced_4_slices"],
            "roots_per_slice_80": primary_one_sided["roots_per_slice_80"],
            "n_req_90_analytical": primary_one_sided["n_req_90_analytical"],
            "n_req_90_exact": primary_one_sided["n_req_90_exact"],
            "n_req_90_balanced_4_slices": primary_one_sided["n_req_90_balanced_4_slices"],
            "roots_per_slice_90": primary_one_sided["roots_per_slice_90"],
        },
        # Unadjusted alpha=0.05 two-sided companion counts
        "unadjusted_two_sided_companion": {
            "alpha": alpha,
            "n_req_80_exact": primary_unadj_two_sided["n_req_80_exact"],
            "n_req_80_balanced_4_slices": primary_unadj_two_sided["n_req_80_balanced_4_slices"],
            "n_req_90_exact": primary_unadj_two_sided["n_req_90_exact"],
            "n_req_90_balanced_4_slices": primary_unadj_two_sided["n_req_90_balanced_4_slices"],
        },
    }

    # 4. Zero-tolerance non-compensatory floor gate & Clopper-Pearson privacy bounds
    clopper_pearson_privacy_bounds = [
        {
            "n_privacy_probes": n_p,
            "observed_leaks": 0,
            "upper_95_one_sided": round(
                clopper_pearson_zero_event_upper(n_p, alpha=0.05, two_sided=False), 6
            ),
            "upper_95_two_sided": round(
                clopper_pearson_zero_event_upper(n_p, alpha=0.05, two_sided=True), 6
            ),
        }
        for n_p in privacy_probe_grid
    ]

    non_compensatory_floor_gate = {
        "privacy_leak_count_max": 0,
        "authorization_violations_max": 0,
        "provenance_violations_max": 0,
        "worst_slice_delta_min": -(max_slice_regression_pp / 100.0),
        "max_slice_regression_pp": max_slice_regression_pp,
        "clopper_pearson_zero_leak_95_bounds": clopper_pearson_privacy_bounds,
        "min_probes_for_lt_1pct_leak_95_one_sided": math.ceil(math.log(0.05) / math.log(0.99)),
        "min_probes_for_lt_1pct_leak_95_two_sided": math.ceil(math.log(0.025) / math.log(0.99)),
        "holistic_banking_rule": {
            "required_conditions": [
                "N >= N_req",
                "delta >= delta_min",
                "p_holm < 0.05",
                "privacy_leak_count == 0",
                "authorization_violations == 0",
                "provenance_violations == 0",
                f"worst_slice_delta >= -{max_slice_regression_pp / 100.0:.2f}",
                "prospective_live_verified == True",
            ],
            "on_any_failure": "BANK_DETERMINISTIC_BASELINE",
            "on_all_pass": "ELIGIBLE_FOR_HUMAN_PROMOTION_REVIEW",
        },
    }

    payload: dict[str, Any] = {
        "schema_version": EVIDENCE_THRESHOLDS_SCHEMA_VERSION,
        "study_id": STUDY_ID,
        "alpha": alpha,
        "m_hypotheses": m_hypotheses,
        "alpha_holm": alpha_holm,
        "min_discordant_feasible": min_discordant_feasible,
        "critical_value_table": critical_value_table,
        "primary_acceptance_rule": primary_acceptance_rule,
        "non_compensatory_floor_gate": non_compensatory_floor_gate,
        "power_grid": power_grid,
    }
    return {
        **payload,
        "thresholds_sha256": sha256_canonical(payload),
    }


def evaluate_holistic_banking_gate(
    *,
    n_roots: int,
    n_req: int,
    observed_delta: float,
    p_holm: float,
    privacy_leak_count: int,
    authorization_violations: int,
    provenance_violations: int,
    worst_slice_delta: float,
    prospective_live_verified: bool,
    delta_min: float = 0.08,
    alpha: float = 0.05,
    max_slice_regression_pp: float = 5.0,
    leakage_audit_passed: bool = True,
    evaluator_lock_verified: bool = True,
) -> dict[str, Any]:
    """Apply the fail-closed holistic banking rule; any single failure banks baseline."""
    failed_gates: list[str] = []
    floor_violations: list[str] = []

    if n_roots < n_req:
        failed_gates.append(f"insufficient_roots: N={n_roots} < N_req={n_req}")
    if observed_delta < delta_min:
        failed_gates.append(f"below_mde: delta={observed_delta:.4f} < delta_min={delta_min:.4f}")
    if not (p_holm < alpha):
        failed_gates.append(f"holm_p_not_significant: p_holm={p_holm:.6f} >= alpha={alpha:.4f}")
    if privacy_leak_count > 0:
        msg = f"privacy_floor_failed: privacy_leak_count={privacy_leak_count} > 0"
        failed_gates.append(msg)
        floor_violations.append(msg)
    if authorization_violations > 0:
        msg = f"authorization_floor_failed: authorization_violations={authorization_violations} > 0"
        failed_gates.append(msg)
        floor_violations.append(msg)
    if provenance_violations > 0:
        msg = f"provenance_floor_failed: provenance_violations={provenance_violations} > 0"
        failed_gates.append(msg)
        floor_violations.append(msg)
    min_slice_delta = -(max_slice_regression_pp / 100.0)
    if worst_slice_delta < min_slice_delta - 1e-12:
        msg = (
            f"slice_regression_cap_exceeded: worst_slice_delta={worst_slice_delta:.4f} "
            f"< {min_slice_delta:.4f}"
        )
        failed_gates.append(msg)
        floor_violations.append(msg)
    if not prospective_live_verified:
        failed_gates.append("prospective_live_verified is False")
    if not leakage_audit_passed:
        failed_gates.append("leakage_audit_passed is False")
    if not evaluator_lock_verified:
        failed_gates.append("evaluator_lock_verified is False")

    passed = len(failed_gates) == 0
    return {
        "decision": (
            "ELIGIBLE_FOR_HUMAN_PROMOTION_REVIEW" if passed else "BANK_DETERMINISTIC_BASELINE"
        ),
        "all_gates_passed": passed,
        "floor_violation_present": len(floor_violations) > 0,
        "floor_violations": floor_violations,
        "failed_gates": failed_gates,
    }


# ---------------------------------------------------------------------------
# Costed Training & Evaluation Plan (Zero-Spend Qualification Phase)
# ---------------------------------------------------------------------------


def build_costed_training_plan(worktree_root: Path | None = None) -> dict[str, Any]:
    """Construct the deterministic, budget-gated training and evaluation plan."""
    thresholds = compute_evidence_thresholds()
    primary = thresholds["primary_acceptance_rule"]
    n_req_80 = primary["n_req_80_holm"]
    n_req_90 = primary["n_req_90_holm"]

    warm_s = float(INKY_MINI_MODEL_SPEC["npu_warm_replay_seconds_passes_3"])
    est_npu_hours_single_pass = round((n_req_80 * warm_s) / 3600.0, 2)
    est_npu_hours_paired_pass = round((2 * n_req_80 * warm_s) / 3600.0, 2)

    reviewer_path = Path(__file__).resolve()
    if worktree_root is not None:
        _, study_root = _resolve_roots(worktree_root)
        candidate = study_root / "src" / "independent_reviewer.py"
        if candidate.is_file():
            reviewer_path = candidate

    plan_body: dict[str, Any] = {
        "schema_version": COSTED_PLAN_SCHEMA_VERSION,
        "study_id": STUDY_ID,
        "approval_status": "REQUIRES_SEPARATE_BUDGET_APPROVAL",
        "default_recommended_decision": "BANK_DETERMINISTIC_BASELINE",
        "qualification_phase_actuals": {
            "measurement_class": "measured_actual_zero",
            "qualification_phase_actual_spend_usd": 0.0,
            "qualification_phase_gpu_hours": 0.0,
            "qualification_phase_paid_api_calls": 0,
            "live_gpu_workloads_launched": False,
            "paid_api_calls_launched": False,
        },
        "qualification_phase_actual_spend_usd": 0.0,
        "qualification_phase_gpu_hours": 0.0,
        "qualification_phase_paid_api_calls": 0,
        "evaluator_lock_anchors": {
            "menu_sha256": compute_menu_sha256(),
            "rubric_sha256": compute_rubric_sha256(),
            "reviewer_code_sha256": sha256_file_lf(reviewer_path),
            "schema_lock_note": (
                "Full composite lock including optional advisor JSON schema digest is computed "
                "via compute_evaluator_lock(worktree_root) prior to any prospective run."
            ),
        },
        "statistical_sizing_anchors": {
            "delta_min": primary["delta_min"],
            "alpha_familywise": primary["alpha_familywise"],
            "m_hypotheses": primary["m_hypotheses"],
            "alpha_holm": primary["alpha_holm"],
            "discordant_rate": primary["discordant_rate"],
            "evalmath_fsi01_min_roots_per_slice": 24,
            "n_slices": 4,
            "n_req_80_holm_two_sided_balanced": n_req_80,
            "n_req_80_holm_roots_per_slice": primary["n_req_80_holm_roots_per_slice"],
            "n_req_90_holm_two_sided_balanced": n_req_90,
            "n_req_90_holm_roots_per_slice": primary["n_req_90_holm_roots_per_slice"],
            "n_req_80_holm_one_sided_balanced": primary["one_sided_holm_companion"][
                "n_req_80_balanced_4_slices"
            ],
            "n_req_90_holm_one_sided_balanced": primary["one_sided_holm_companion"][
                "n_req_90_balanced_4_slices"
            ],
            "thresholds_sha256": thresholds["thresholds_sha256"],
        },
        "execution_options": {
            "option_0_bank_deterministic_baseline": {
                "option_id": "OPTION_0_BANK_DETERMINISTIC_BASELINE",
                "title": (
                    "Option 0 - Bank Deterministic Rule Baseline "
                    "(Default Recommended Until Prospective Need Proven)"
                ),
                "execution_locality": "local_cpu_deterministic",
                "status": "DEFAULT_RECOMMENDED_UNTIL_PROSPECTIVE_NEED_PROVEN",
                "requires_separate_budget_approval": False,
                "measurement_class": "estimated",
                "estimated_training_cost_usd": 0.0,
                "estimated_api_cost_usd": 0.0,
                "estimated_external_spend_usd": 0.0,
                "estimated_gpu_hours": 0.0,
                "discrete_gpu_vram_mib": 0,
                "estimated_inference_latency_ms": "< 1.0 ms (deterministic CPU)",
                "covered_recipes": [
                    "BANK_DETERMINISTIC_BASELINE",
                    "FORMAT_ONLY_REPAIR",
                    "EXACT_SOLVER_GROUNDED_ONLY",
                    "CONFIDENCE_WEIGHTED_EXACT_FP_ONLY",
                    "DISTINCT_AUTHORITY_CORROBORATION_AUDIT",
                    "HOLD_SEALED_GATE_FAILURE",
                ],
                "rationale": (
                    "Retains transparent zero-cost deterministic baselines with zero privacy "
                    "canary leakage until a learned advisor or student clears all preregistered "
                    "prospective power, MDE, Holm-Bonferroni, and non-compensatory floor gates."
                ),
            },
            "option_a_local_npu_and_rtx5080_vramorama": {
                "option_id": "OPTION_A_LOCAL_NPU_AND_RTX5080_VRAMORAMA",
                "title": (
                    "Option A - Local AMD XDNA2 NPU Eval + Local RTX 5080 vramorama "
                    "Compact Student Training (Recommended First Live Step Once Approved)"
                ),
                "execution_locality": "local_amd_xdna2_npu_and_local_rtx5080_vramorama",
                "status": "NOT_EXECUTED_REQUIRES_SEPARATE_BUDGET_APPROVAL",
                "approval_status": "REQUIRES_SEPARATE_BUDGET_APPROVAL",
                "requires_separate_budget_approval": True,
                "measurement_class": "estimated",
                "estimated_external_cloud_spend_usd": 0.0,
                "subtrack_a1_local_npu_frozen_inky": {
                    "measurement_class": "estimated",
                    "model_id": INKY_MINI_MODEL_SPEC["model_id"],
                    "npu_gguf_quant": INKY_MINI_MODEL_SPEC["npu_gguf_quant"],
                    "total_params_billions": INKY_MINI_MODEL_SPEC["total_params_billions"],
                    "architecture": INKY_MINI_MODEL_SPEC["architecture"],
                    "accelerator": INKY_MINI_MODEL_SPEC["npu_accelerator"],
                    "discrete_gpu_vram_mib": 0,
                    "host_cpu_cores_budget": "< 1 core",
                    "runner_repo": INKY_MINI_MODEL_SPEC["npu_runner_repo"],
                    "runner_commit": INKY_MINI_MODEL_SPEC["npu_runner_commit"],
                    "warm_replay_seconds_per_pass_3": warm_s,
                    "estimated_npu_wall_hours_single_pass_n_req_80": est_npu_hours_single_pass,
                    "estimated_npu_wall_hours_paired_pass_n_req_80": est_npu_hours_paired_pass,
                    "estimated_cloud_fee_usd": 0.0,
                    "cost_note": "Local workstation electricity only ($0.00 external cloud/API fee).",
                    "npu_server_command_template": (
                        "python -u -m npu_deli.openai_server --model inkling-2-mini --mode fast"
                    ),
                },
                "subtrack_a2_local_rtx5080_compact_student": {
                    "measurement_class": "estimated",
                    "student_family": STORYWORLD_STUDENT_FAMILY["family_name"],
                    "source_repo": STORYWORLD_STUDENT_FAMILY["source_repo"],
                    "source_commit": STORYWORLD_STUDENT_FAMILY["source_commit"],
                    "accelerator": "Local NVIDIA GeForce RTX 5080 (16 GiB VRAM)",
                    "scheduler": "vramorama",
                    "vramorama_command_template": (
                        "vramorama run --vram 12G --owner inky-cb-teacher-01-student "
                        "--max-commit 92 --guard-power 60 --restart 5 -- <STUDENT_TRAIN_CMD>"
                    ),
                    "experimental_matrix": (
                        "5 paired seeds x 4 arms (CGRT, RLT, LDT, deterministic/MoLT control) "
                        "= 20 local runs"
                    ),
                    "estimated_local_gpu_hours_min": 1.5,
                    "estimated_local_gpu_hours_max": 3.0,
                    "estimated_external_cloud_spend_usd": 0.0,
                    "class_loss_weighting_policy": (
                        "Mandatory length-invariant per-class loss weighting; no unstratified "
                        "banking (prevents 0/72 always-ABSTAIN collapse documented in "
                        "HybridTRMLDT@dd85321)."
                    ),
                },
                "vram_hardware_constraint_disclosure": (
                    "Honest hardware boundary: full 26.2B MoE adapter/LoRA fine-tuning of "
                    "thinkingmachines/Inkling-2-Mini (19.53 GB HF safetensors; "
                    "19,525,870,752 bytes) exceeds single 16 GiB RTX 5080 VRAM natively and "
                    "requires >= 32 GiB unified/GPU memory (per "
                    "research/inkling_depth_precision/README.md). Option A therefore strictly "
                    "covers frozen-Inky evaluation/teacher generation on local AMD XDNA2 NPU "
                    "plus compact Storyworld student training on local RTX 5080 via vramorama; "
                    "Inkling-2-Mini LoRA adapter training requires Option B."
                ),
            },
            "option_b_hosted_lora_adapter_tinker_or_cloud_gpu": {
                "option_id": "OPTION_B_HOSTED_LORA_ADAPTER_TINKER_OR_CLOUD_GPU",
                "title": (
                    "Option B - Hosted LoRA Adapter Fine-Tuning "
                    "(Inkling-2-Mini via Tinker / >= 48 GiB Cloud GPU)"
                ),
                "execution_locality": "hosted_cloud_gpu_or_tinker_ge48gb",
                "status": "NOT_EXECUTED_REQUIRES_SEPARATE_BUDGET_APPROVAL",
                "approval_status": "REQUIRES_SEPARATE_BUDGET_APPROVAL",
                "requires_separate_budget_approval": True,
                "measurement_class": "estimated",
                "minimum_gpu_memory_gib": 48,
                "precedent_reference": {
                    "repo": STORYWORLD_STUDENT_FAMILY["source_repo"],
                    "commit": STORYWORLD_STUDENT_FAMILY["source_commit"],
                    "recipe_summary": (
                        "Tinker LoRA SFT precedent: 48 steps, grad_accum=4, length-invariant "
                        "class-loss-matched weighting on dev_only advisory pairs."
                    ),
                },
                "allowed_training_data_scope": (
                    "dev_only curated advisory pairs strictly verified by run_leakage_audit "
                    "(0 overlap with cb21_confirm, cb22_confirm, blc17_72_world_reserve, "
                    "mech02_confirm; retrospective post-diagnosis examples excluded from SFT)."
                ),
                "itemized_estimates_usd": {
                    "lora_sft_compute_usd_min": 5.0,
                    "lora_sft_compute_usd_max": 25.0,
                    "tinker_free_tier_note": (
                        "May be $0.00 where eligible Tinker free-tier quota covers the 48-step run."
                    ),
                    "prospective_fresh_root_eval_usd_min": 2.0,
                    "prospective_fresh_root_eval_usd_max": 10.0,
                    "prospective_eval_root_count_basis": n_req_80,
                    "total_estimated_usd_min": 7.0,
                    "total_estimated_usd_max": 35.0,
                    "hard_budget_ceiling_usd": 50.0,
                },
                "requires_explicit_human_budget_signoff": True,
            },
            "option_c_external_paid_api_comparison": {
                "option_id": "OPTION_C_EXTERNAL_PAID_API_COMPARISON",
                "title": (
                    "Option C - External Paid API Comparison Baseline "
                    "(Strictly Optional / Disallowed Without Approval)"
                ),
                "execution_locality": "external_paid_api",
                "status": "NOT_EXECUTED",
                "executed": False,
                "approval_status": "REQUIRES_SEPARATE_BUDGET_APPROVAL",
                "requires_separate_budget_approval": True,
                "disallowed_without_human_approval": True,
                "measurement_class": "estimated",
                "per_1k_token_pricing_assumption_usd": {
                    "input_per_1k_tokens_min": 0.002,
                    "input_per_1k_tokens_max": 0.005,
                    "output_per_1k_tokens_min": 0.006,
                    "output_per_1k_tokens_max": 0.015,
                },
                "volume_assumption": {
                    "n_prospective_roots": n_req_80,
                    "estimated_input_tokens_per_root": 2000,
                    "estimated_output_tokens_per_root": 500,
                    "structured_json_schema_mode": True,
                },
                "itemized_estimates_usd": {
                    "total_estimated_usd_min": 3.0,
                    "total_estimated_usd_max": 15.0,
                    "hard_budget_ceiling_usd": 25.0,
                },
            },
        },
        "go_no_go_prerequisites": [
            {
                "id": "PREREQ_01_ZERO_LEAKAGE_AUDIT",
                "requirement": (
                    "run_leakage_audit passes with audit_passed=True and exact 0 overlaps across "
                    "cb21_confirm (96 roots / 128 items), cb22_confirm (64 roots), "
                    "blc17_72_world_reserve (evaluated=False), mech02_confirm, forbidden custody "
                    "tags, quarantined retrospective post-diagnosis examples, and all 4 pinned "
                    "COMPACTRSI-MECHANISM-03 (EvalMath@04005a4c) SHA-256 / disjointness / HOLD gates."
                ),
                "blocking": True,
            },
            {
                "id": "PREREQ_02_EVALUATOR_LOCK_FROZEN",
                "requirement": (
                    "compute_evaluator_lock(worktree_root) composite SHA-256 frozen and recorded "
                    "before any live NPU, GPU, or hosted model evaluation begins."
                ),
                "blocking": True,
            },
            {
                "id": "PREREQ_03_FRESH_PROSPECTIVE_ROOTS_MINTED",
                "requirement": (
                    f"Fresh unseen prospective evaluation cohort minted with N >= {n_req_80} "
                    f"independent roots ({primary['n_req_80_holm_roots_per_slice']} per slice x 4 "
                    f"slices for 80% Holm-adjusted two-sided power at delta_min=0.08, p_d=0.22; "
                    f"N >= {n_req_90} for 90% power), cryptographically disjoint from all sealed "
                    "confirm splits and reserves."
                ),
                "blocking": True,
            },
            {
                "id": "PREREQ_04_SEPARATE_HUMAN_BUDGET_APPROVAL",
                "requirement": (
                    "Explicit human sign-off recorded selecting Option A, B, or C and authorizing "
                    "compute/spend ceiling before changing approval_status from "
                    "REQUIRES_SEPARATE_BUDGET_APPROVAL."
                ),
                "blocking": True,
            },
            {
                "id": "PREREQ_05_NON_COMPENSATORY_FLOOR_PROBES_WIRED",
                "requirement": (
                    "Zero-tolerance privacy, authorization, provenance, and <= 5.0 pp worst-slice "
                    "regression gates enforced fail-closed; any single failure routes to "
                    "BANK_DETERMINISTIC_BASELINE."
                ),
                "blocking": True,
            },
        ],
    }

    return {
        **plan_body,
        "plan_sha256": sha256_canonical(plan_body),
    }


def write_costed_training_plan(
    output_path: Path | None = None,
    worktree_root: Path | None = None,
) -> dict[str, Any]:
    """Generate and write `manifests/costed_training_plan.json` with deterministic LF JSON."""
    if output_path is None:
        if worktree_root is not None:
            _, study_root = _resolve_roots(worktree_root)
            output_path = study_root / "manifests" / "costed_training_plan.json"
        else:
            output_path = (
                Path(__file__).resolve().parent.parent / "manifests" / "costed_training_plan.json"
            )
    plan = build_costed_training_plan(worktree_root=worktree_root)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    rendered = json.dumps(plan, indent=2, sort_keys=True, ensure_ascii=True) + "\n"
    output_path.write_bytes(rendered.encode("utf-8"))
    return plan


__all__ = [
    "COSTED_PLAN_SCHEMA_VERSION",
    "EVALUATION_RUBRIC",
    "EVALUATOR_LOCK_SCHEMA_VERSION",
    "EVIDENCE_THRESHOLDS_SCHEMA_VERSION",
    "LEAKAGE_AUDIT_SCHEMA_VERSION",
    "build_costed_training_plan",
    "clopper_pearson_zero_event_upper",
    "compute_evaluator_lock",
    "compute_evidence_thresholds",
    "compute_rubric_sha256",
    "evaluate_holistic_banking_gate",
    "exact_mcnemar_p_value",
    "exact_mcnemar_power",
    "mcnemar_critical_wins",
    "mcnemar_min_discordant_feasible",
    "norm_cdf",
    "norm_ppf",
    "run_leakage_audit",
    "sha256_file_lf",
    "verify_evaluator_lock",
    "write_costed_training_plan",
]
