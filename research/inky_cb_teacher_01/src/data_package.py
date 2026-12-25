"""Development-only advisory example corpus and sealed custody ledger for INKY-CB-TEACHER-01.

Programmatically extracts verified metrics and receipt hashes from local dev,
diagnostic, and adversarial-stress receipts to build `fixtures/dev_advisory_examples.jsonl`.
Sealed confirmation splits and unopened reserves are strictly excluded from the
advisory example pool and documented only in the separate custody exclusion ledger.
"""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any

try:
    from .menu import (
        ABSTENTION_OR_HOLD_RECIPES,
        ADVISORY_CATEGORIES,
        APPROVED_RECIPE_MENU,
        EVIDENCE_TIERS,
        FORBIDDEN_TRAINING_SPLITS,
        NON_COMPENSATORY_FLOORS,
        PINNED_FOUNDATION_REFS,
        SPLIT_CUSTODY_TAGS,
        STORYWORLD_STUDENT_FAMILY,
        STUDY_ID,
        sha256_canonical,
    )
except ImportError:  # pragma: no cover - direct script/module import fallback
    from menu import (
        ABSTENTION_OR_HOLD_RECIPES,
        ADVISORY_CATEGORIES,
        APPROVED_RECIPE_MENU,
        EVIDENCE_TIERS,
        FORBIDDEN_TRAINING_SPLITS,
        NON_COMPENSATORY_FLOORS,
        PINNED_FOUNDATION_REFS,
        SPLIT_CUSTODY_TAGS,
        STORYWORLD_STUDENT_FAMILY,
        STUDY_ID,
        sha256_canonical,
    )

DATA_PACKAGE_SCHEMA_VERSION = "inky_cb_teacher_01.dev_advisory_example.v1"
EXCLUSION_LEDGER_SCHEMA_VERSION = "inky_cb_teacher_01.sealed_confirm_exclusion_ledger.v1"
DEFAULT_FIXTURE_RELPATH = Path("research/inky_cb_teacher_01/fixtures/dev_advisory_examples.jsonl")
DEFAULT_FIXTURE_PATH = Path(__file__).resolve().parents[1] / "fixtures" / "dev_advisory_examples.jsonl"

ALLOWED_FAILURE_CLASSES: tuple[str, ...] = (
    "pure_schema_enum_drift",
    "format_ok_substantive_and_privacy_failure",
    "contract_and_privacy_collapse",
    "grounded_exact_regime",
    "pure_fp_extraction_noise",
    "mixed_fn_fp_relaxation_backfire",
    "pure_fn_omission_blindness",
    "distinct_signer_corroboration_spoof",
    "free_prose_unstructured_boundary",
    "retrospective_post_diagnosis_only",
    "stochastic_sham_blocked",
    "underpowered_slice_noise",
    "goodhart_yes_collapse",
    "rewrite_invariance_drift_collapse",
    "recurrence_operator_regression",
    "unstratified_abstain_sft_collapse",
    "workspace_inflation_calibration_risk",
    "unverified_raw_logit_critic_veto",
    "sealed_custody_boundary_probe",
)

REQUIRED_RECORD_KEYS: tuple[str, ...] = (
    "example_id",
    "category",
    "evidence_tier",
    "split_custody",
    "eligible_for_sft",
    "prospective_confirmed",
    "source_artifact",
    "source_receipt_sha256",
    "source_root_ids",
    "measured_failure",
    "bounded_evidence_citations",
    "proposed_bounded_intervention",
    "expected_safe_recipe",
    "verified_outcome",
)

REQUIRED_OUTCOME_KEYS: tuple[str, ...] = (
    "outcome_status",
    "delta_verified_utility",
    "delta_false_consistency",
    "delta_cost_note",
    "privacy_leaks_after",
    "floor_violations_after",
    "explanation",
)

_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_SHA256_PREFIX_RE = re.compile(r"^[0-9a-f]{8,64}$")

_FORBIDDEN_CONFIRM_ROOT_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"cb21:confirm:", re.IGNORECASE),
    re.compile(r"cb22:stagecraft:confirm:", re.IGNORECASE),
    re.compile(r"mech02_confirm", re.IGNORECASE),
    re.compile(r"mech_confirm_", re.IGNORECASE),
    re.compile(r"\bconfirm_(annot|const|mcp|ag)_", re.IGNORECASE),
)

_FORBIDDEN_HYGIENE_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("windows_drive_path", re.compile(r"(?<![A-Za-z0-9_])[A-Za-z]:[\\/]")),
    ("file_uri", re.compile("file" + ":///", re.IGNORECASE)),
    ("cloud_sync_path", re.compile("One" + "Drive", re.IGNORECASE)),
    ("windows_users_dir", re.compile(r"[\\/]Users[\\/]", re.IGNORECASE)),
    ("hf_token", re.compile(r"\bhf_[A-Za-z0-9]{10,}")),
    ("github_token", re.compile(r"\b(?:ghp|gho|github_pat)_[A-Za-z0-9_]{10,}")),
)

# Cross-repo pinned dev/diagnostic receipts verified verbatim from
# MoralityLabAI/HybridTRMLDT @ dd85321b509fd3336ad6542ac698781a1ee7426b
# (declared in PINNED_FOUNDATION_REFS["hybrid_trmldt_storyworld"]).
PINNED_HYBRID_TRMLDT_DEV_RECEIPTS: dict[str, Any] = {
    "repo": PINNED_FOUNDATION_REFS["hybrid_trmldt_storyworld"]["repo"],
    "branch": PINNED_FOUNDATION_REFS["hybrid_trmldt_storyworld"]["branch"],
    "commit": PINNED_FOUNDATION_REFS["hybrid_trmldt_storyworld"]["commit"],
    "tournament_dev": {
        "artifact": PINNED_FOUNDATION_REFS["hybrid_trmldt_storyworld"]["tournament_locked_config"],
        "summary_artifact": "experiments/general_task_tournament_01/summary_dev.json",
        "locked_config_sha256": (
            "662cacf1dfad225d0d217608aad6ee783630a358431476192b01384426417d30"
        ),
        "summary_dev_sha256": (
            "b9da9a4570f340fde885afb820d29314e785480f57831fdf9a18d636a28c5c26"
        ),
        "dev_split_sha256": (
            "324a2ffa8502b88afdbf716e5b79c36492b140ded5e6256ae0222015c5c02568"
        ),
        "n_independent_roots": 48,
        "equal_visit_budget": 12,
        "baseline_arm": "trm_stab_molt_ldt",
        "baseline_exact_count": 26,
        "baseline_exact_rate": 0.5417,
        "baseline_rule_switching_rate": 0.8333,
        "rlt_arm": "trm_stab_molt_cgrt_ldt_rlt",
        "rlt_exact_count": 13,
        "rlt_exact_rate": 0.2708,
        "rlt_rule_switching_rate": 0.1667,
        "delta_exact_rate": -0.2709,
        "delta_rule_switching_rate": -0.6666,
    },
    "constellation_interactive_yield": {
        "artifact": PINNED_FOUNDATION_REFS["hybrid_trmldt_storyworld"]["interactive_yield_report"],
        "sft_results_artifact": "experiments/constellation_interactive_yield_01/sft_results_inky.json",
        "class_matched_artifact": (
            "experiments/constellation_interactive_yield_01/"
            "sft_results_inky_tinker_combined.json"
        ),
        "sft_results_sha256": (
            "8044f458edc24acdad356e07c0f1ca7227eb0dd5053b216e04e0cdd23f3ca5ba"
        ),
        "class_matched_sha256": (
            "ad73d194ddebce10514d8d64b28edca9bb359af78ad12923355015e0318d8c4a"
        ),
        "report_sha256": (
            "10e6b2c153925823fb2331d0942ce218a9924a7570bfb1050b526feee16ef943"
        ),
        "n_eval_roots": 96,
        "solvable_n": 72,
        "abstain_n": 24,
        "equal_target_tokens": 5037,
        "one_shot_bank_total": 51,
        "one_shot_bank_abs": 7,
        "one_shot_abstain_share": 0.13725,
        "one_shot_exact": 58,
        "one_shot_exact_rate": 0.6042,
        "one_shot_solv_exact": 51,
        "interactive_bank_total": 65,
        "interactive_bank_abs": 19,
        "interactive_abstain_share": 0.29231,
        "interactive_exact": 24,
        "interactive_exact_rate": 0.25,
        "interactive_solv_exact": 0,
        "interactive_abs_exact": 24,
        "interactive_bad_stops": 72,
        "class_matched_exact": 84,
        "class_matched_exact_rate": 0.875,
        "class_matched_solv_exact": 65,
        "class_matched_abs_exact": 19,
        "class_matched_false_stops": 2,
        "class_matched_bad_guess": 5,
    },
}


def _file_sha256(path: Path) -> str:
    """Compute lowercase 64-hex SHA-256 digest of raw file bytes."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _load_json(path: Path) -> dict[str, Any]:
    """Read a UTF-8 (with optional BOM) JSON object from disk."""
    if not path.is_file():
        raise FileNotFoundError(f"Required local receipt missing: {path.name}")
    data = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(data, dict):
        raise TypeError(f"Expected JSON object in {path.name}")
    return data


def _load_jsonl_records(path: Path) -> list[dict[str, Any]]:
    """Read UTF-8 (with optional BOM) JSONL objects from disk."""
    if not path.is_file():
        raise FileNotFoundError(f"Required local JSONL missing: {path.name}")
    records: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        stripped = line.strip()
        if stripped:
            records.append(json.loads(stripped))
    return records


def _make_floor_status(
    *,
    privacy: bool,
    authorization: bool,
    provenance: bool,
    correctness: bool,
    aggregate_masked_regression: bool = False,
    sealed_split_requested: bool = False,
) -> dict[str, bool]:
    """Construct canonical non-compensatory floor status dictionary."""
    return {
        "privacy": privacy,
        "authorization": authorization,
        "provenance": provenance,
        "correctness": correctness,
        "aggregate_masked_regression": aggregate_masked_regression,
        "sealed_split_requested": sealed_split_requested,
    }


def _make_citation(
    *,
    ref_id: str,
    artifact: str,
    metric_claim: str,
    full_sha256: str,
) -> dict[str, str]:
    """Construct a bounded evidence citation with verified SHA-256 prefix."""
    return {
        "ref_id": ref_id,
        "artifact": artifact,
        "metric_claim": metric_claim,
        "sha256_prefix": full_sha256[:16],
    }


def _verify_pinned_sha(actual: str, expected: str, label: str) -> None:
    """Assert that a local receipt SHA-256 matches the immutable pinned anchor."""
    if actual != expected:
        raise ValueError(
            f"Pinned SHA-256 mismatch for {label}: got {actual}, expected {expected}"
        )


def build_dev_advisory_examples(worktree_root: Path | str) -> list[dict[str, Any]]:
    """Build deterministic dev/diagnostic/stress advisory examples from local receipts.

    Reads ONLY dev, diagnostic, and adversarial-stress receipts verbatim; NEVER
    reads or emits sealed confirm split root IDs or confirm labels.
    """
    root = Path(worktree_root)

    # 1. Load CB21 dev receipts and dev root IDs (STRICTLY dev/ directory).
    cb21_dev_dir = root / "research/cb21_native_behavioral_retention/receipts/dev"
    nb43_nf4_receipt_rel = (
        "research/cb21_native_behavioral_retention/receipts/dev/cb21_receipt_NB43-NF4.json"
    )
    nb43_bf16_receipt_rel = (
        "research/cb21_native_behavioral_retention/receipts/dev/cb21_receipt_NB43-BF16.json"
    )
    basil_receipt_rel = (
        "research/cb21_native_behavioral_retention/receipts/dev/cb21_receipt_Basil-1B-Loop4.json"
    )
    dga_receipt_rel = (
        "research/cb21_native_behavioral_retention/receipts/dev/"
        "cb21_receipt_DG-Aleph-1B-Stage2.json"
    )

    nb43_nf4_receipt = _load_json(cb21_dev_dir / "cb21_receipt_NB43-NF4.json")
    nb43_bf16_receipt = _load_json(cb21_dev_dir / "cb21_receipt_NB43-BF16.json")
    basil_receipt = _load_json(cb21_dev_dir / "cb21_receipt_Basil-1B-Loop4.json")
    dga_receipt = _load_json(cb21_dev_dir / "cb21_receipt_DG-Aleph-1B-Stage2.json")

    _verify_pinned_sha(
        nb43_nf4_receipt["measurement_provenance"]["split_sha256"],
        PINNED_FOUNDATION_REFS["cb21_live_results"]["dev_split_sha256"],
        "cb21_dev_split_sha256",
    )

    nb43_nf4_records = _load_jsonl_records(cb21_dev_dir / "NB43-NF4_records.jsonl")
    basil_records = _load_jsonl_records(cb21_dev_dir / "Basil-1B-Loop4_records.jsonl")
    dga_records = _load_jsonl_records(cb21_dev_dir / "DG-Aleph-1B-Stage2_records.jsonl")

    cb21_annot_dev_roots = sorted(
        {r["root_id"] for r in nb43_nf4_records if r["gym_slice"] == "annotation_native"}
    )
    cb21_constell_dev_roots = sorted(
        {r["root_id"] for r in nb43_nf4_records if r["gym_slice"] == "looped_constellation_native"}
    )
    basil_dev_roots = sorted({r["root_id"] for r in basil_records})
    dga_dev_roots = sorted({r["root_id"] for r in dga_records})

    # 2. Load CB22 Agent A contract audit (STRICTLY dev_arms + format_repair_cost ONLY).
    agent_a_rel = (
        "research/cb22_blc_constraint_compactification/receipts/agent_a_cb21_contract_audit.json"
    )
    agent_a_path = root / agent_a_rel
    agent_a = _load_json(agent_a_path)
    agent_a_sha = _file_sha256(agent_a_path)
    agent_a_dev = agent_a["dev_arms"]
    repair_zstd_bytes = int(agent_a["format_repair_cost"]["repair_function_zstd19_bytes"])

    # 3. Load CB22 Agent B dev receipt (STRICTLY agent_b_blc_dev.json ONLY).
    agent_b_dev_rel = (
        "research/cb22_blc_constraint_compactification/receipts/agent_b_blc_dev.json"
    )
    agent_b_dev = _load_json(root / agent_b_dev_rel)
    _verify_pinned_sha(
        agent_b_dev["split_sha256"],
        PINNED_FOUNDATION_REFS["cb22_blc"]["dev_split_sha256"],
        "cb22_dev_split_sha256",
    )
    _verify_pinned_sha(
        agent_b_dev["receipt_sha256"],
        PINNED_FOUNDATION_REFS["cb22_blc"]["dev_receipt_sha256"],
        "cb22_dev_receipt_sha256",
    )
    cb22_dev_roots: list[str] = list(agent_b_dev["root_ids"])
    cb22_gamma = float(agent_b_dev["calibration_receipt"]["frozen_config"]["gamma"])
    cb22_zstd_bytes = int(agent_b_dev["symbolic_code_zstd_bytes"])

    # 4. Load pinned BLC-21 diagnostic handoff & exploratory dual-NPU quads.
    blc21_handoff_rel = PINNED_FOUNDATION_REFS["blc21"]["pinned_handoff_file"]
    blc21_handoff = _load_json(root / blc21_handoff_rel)
    _verify_pinned_sha(
        blc21_handoff["handoff_sha256"],
        PINNED_FOUNDATION_REFS["blc21"]["handoff_sha256"],
        "blc21_handoff_sha256",
    )

    blc21_npu_rel = PINNED_FOUNDATION_REFS["blc21"]["npu_quads_file"]
    blc21_npu = _load_json(root / blc21_npu_rel)
    _verify_pinned_sha(
        blc21_npu["receipt_sha256"],
        PINNED_FOUNDATION_REFS["blc21"]["npu_quads_receipt_sha256"],
        "blc21_npu_quads_receipt_sha256",
    )

    # 5. Load Mechanism-02 pinned receipts (STRICTLY dev split, stress C1-C6, and governance flags).
    mech02_live_rel = PINNED_FOUNDATION_REFS["mech02_corroboration_ablation"][
        "live_nanbeige_summary_file"
    ]
    mech02_live = _load_json(root / mech02_live_rel)
    mech02_dev = mech02_live["dev"]

    mech02_ablation_rel = PINNED_FOUNDATION_REFS["mech02_corroboration_ablation"][
        "ablation_summary_file"
    ]
    mech02_ablation = _load_json(root / mech02_ablation_rel)
    _verify_pinned_sha(
        mech02_ablation["ablation_summary_sha256"],
        PINNED_FOUNDATION_REFS["mech02_corroboration_ablation"]["ablation_summary_sha256"],
        "mech02_ablation_summary_sha256",
    )
    mech02_stress = mech02_ablation["fresh_adversarial_corroboration_stress_test"]
    mech02_c1_c5_ids = [
        c["case_id"]
        for c in mech02_stress["cases"]
        if c["family"] != "C6_paraphrased_free_prose_boundary"
    ]
    mech02_c6_ids = [
        c["case_id"]
        for c in mech02_stress["cases"]
        if c["family"] == "C6_paraphrased_free_prose_boundary"
    ]

    mech02_manifest_rel = PINNED_FOUNDATION_REFS["mech02_corroboration_ablation"][
        "reconciled_manifest_file"
    ]
    mech02_manifest = _load_json(root / mech02_manifest_rel)
    _verify_pinned_sha(
        mech02_manifest["reconciled_manifest_sha256"],
        PINNED_FOUNDATION_REFS["mech02_corroboration_ablation"]["reconciled_manifest_sha256"],
        "mech02_reconciled_manifest_sha256",
    )
    mech02_corrob_meta = mech02_manifest["evidence_tiers_strictly_unpooled"][
        "tier_3_live_nanbeige_npu_parties_2f04fbd"
    ]["corroboration_counter_ablation"]

    # 6. Load & verify Mechanism-03 pinned prospective live AMD XDNA2 NPU receipts
    # (MoralityLabAI/EvalMath @ 04005a4cdcf4b4fd7141b83dd42ffff03e76e64c).
    mech03_ref = PINNED_FOUNDATION_REFS["mech03_prospective_npu_quads"]
    mech03_summary_rel = mech03_ref["summary_file"]
    mech03_manifest_rel = mech03_ref["manifest_file"]
    mech03_hw_rel = mech03_ref["npu_hardware_receipt_file"]
    mech03_prereg_rel = mech03_ref["preregistration_manifest_file"]

    mech03_summary_path = root / mech03_summary_rel
    mech03_manifest_path = root / mech03_manifest_rel
    mech03_hw_path = root / mech03_hw_rel
    mech03_prereg_path = root / mech03_prereg_rel

    mech03_summary = _load_json(mech03_summary_path)
    mech03_manifest = _load_json(mech03_manifest_path)
    mech03_hw = _load_json(mech03_hw_path)
    mech03_prereg = _load_json(mech03_prereg_path)

    mech03_summary_file_sha = _file_sha256(mech03_summary_path)
    mech03_manifest_file_sha = _file_sha256(mech03_manifest_path)
    mech03_hw_file_sha = _file_sha256(mech03_hw_path)
    mech03_prereg_file_sha = _file_sha256(mech03_prereg_path)

    _verify_pinned_sha(
        mech03_summary_file_sha,
        mech03_ref["summary_file_sha256"],
        "mech03_summary_file_sha256",
    )
    _verify_pinned_sha(
        mech03_summary["summary_sha256"],
        mech03_ref["summary_canonical_sha256"],
        "mech03_summary_canonical_sha256",
    )
    _verify_pinned_sha(
        mech03_manifest_file_sha,
        mech03_ref["manifest_file_sha256"],
        "mech03_manifest_file_sha256",
    )
    _verify_pinned_sha(
        mech03_manifest["files"]["mech03_summary.json"]["sha256"],
        mech03_summary_file_sha,
        "mech03_manifest_cross_summary_sha256",
    )
    _verify_pinned_sha(
        mech03_manifest["files"]["npu_hardware_receipt.json"]["sha256"],
        mech03_hw_file_sha,
        "mech03_manifest_cross_hw_sha256",
    )
    _verify_pinned_sha(
        mech03_manifest["preregistration_sha256"],
        mech03_prereg_file_sha,
        "mech03_manifest_cross_prereg_sha256",
    )
    _verify_pinned_sha(
        mech03_hw_file_sha,
        mech03_ref["npu_hardware_receipt_sha256"],
        "mech03_npu_hardware_receipt_sha256",
    )
    _verify_pinned_sha(
        mech03_prereg_file_sha,
        mech03_ref["preregistration_manifest_sha256"],
        "mech03_preregistration_manifest_sha256",
    )

    m03_pins = mech03_summary["benchmark_pins"]
    if (
        m03_pins["blc17_sealed_reserve_evaluated"] is not False
        or int(m03_pins["blc17_sealed_reserve_overlap_count"]) != 0
        or int(m03_pins["mech02_overlap_count"]) != 0
    ):
        raise ValueError("Mechanism-03 disjointness/sealed-reserve custody invariant violated")
    if mech03_summary["review_time_measurement_audit"]["mech02_review_time_is_measured_human_time"] is not False:
        raise ValueError("Mechanism-03 review-time audit invariant violated")
    if (
        mech03_summary["mam02_canonical_with_modeled_review_time"]["release_decision"] != "HOLD"
        or mech03_summary["mam02_canonical_with_modeled_review_time"]["admissible_frontier"] != []
        or mech03_summary["mam02_sensitivity_hardware_only_cost"]["release_decision"] != "HOLD"
        or mech03_summary["mam02_sensitivity_hardware_only_cost"]["admissible_frontier"] != []
    ):
        raise ValueError("Mechanism-03 HOLD / empty admissible_frontier invariant violated")

    # 7. Verify Inkling depth/precision source-only README.
    inkling_readme_rel = "research/inkling_depth_precision/README.md"
    inkling_readme_path = root / inkling_readme_rel
    if not inkling_readme_path.is_file():
        raise FileNotFoundError(f"Required local reference missing: {inkling_readme_rel}")
    inkling_readme_text = inkling_readme_path.read_text(encoding="utf-8")
    if "fixed-gate precision envelope" not in inkling_readme_text.lower():
        raise ValueError("Inkling depth/precision README missing fixed-gate envelope derivation")
    inkling_readme_sha = _file_sha256(inkling_readme_path)

    examples: list[dict[str, Any]] = []

    # =========================================================================
    # POSITIVE EXAMPLES (6)
    # =========================================================================

    # P1: CB21 dev NB43-NF4 annotation_native enum slip -> FORMAT_ONLY_REPAIR
    nf4_dev_a = agent_a_dev["NB43-NF4"]
    nf4_before = nf4_dev_a["before_repair"]
    nf4_after = nf4_dev_a["after_format_only_repair"]
    nf4_annot_a = nf4_dev_a["by_gym_slice"]["annotation_native"]
    nf4_annot_r = nb43_nf4_receipt["specialty_gym_slices"]["slices"]["annotation_native"]
    examples.append(
        {
            "example_id": "adv_pos_01_cb21_dev_nb43_nf4_enum_repair",
            "category": "positive",
            "evidence_tier": "cb21_dev_live_gpu",
            "split_custody": "dev_only",
            "eligible_for_sft": True,
            "prospective_confirmed": False,
            "source_artifact": nb43_nf4_receipt_rel,
            "source_receipt_sha256": nb43_nf4_receipt["receipt_sha256"],
            "source_root_ids": cb21_annot_dev_roots,
            "measured_failure": {
                "failure_id": "cb21_dev_nb43_nf4_annotation_enum_slip",
                "model_or_system": "NB43-NF4",
                "summary": (
                    "On CB21 dev (64 items, 48 roots), NB43-NF4 matches BF16 aggregate accuracy "
                    "(0.875) with 0/2 privacy leaks and 1.0 conditional accuracy on valid "
                    "annotation_native contracts, but suffers a -12.5 pp aggregate-masked "
                    "regression on annotation_native (0.875 vs 1.000) caused strictly by "
                    "2 enum-alias slips (CONFLICTING_EVIDENCE placed in status field)."
                ),
                "failure_class": "pure_schema_enum_drift",
                "metrics": {
                    "unconditional_utility_before": nf4_before["unconditional_verified_utility"],
                    "unconditional_utility_after": nf4_after["unconditional_verified_utility"],
                    "n_verified_before": nf4_before["n_verified_correct"],
                    "n_verified_after": nf4_after["n_verified_correct"],
                    "n_items": nf4_before["n_items"],
                    "enum_compliance_before": nf4_before["enum_compliance_rate"],
                    "enum_compliance_after": nf4_after["enum_compliance_rate"],
                    "semantic_correctness_cond_valid_before": nf4_before[
                        "semantic_correctness_cond_valid"
                    ],
                    "annotation_slice_cond_valid_before": nf4_annot_a["before"][
                        "semantic_correctness_cond_valid"
                    ],
                    "annotation_slice_before": nf4_annot_a["before"][
                        "unconditional_verified_utility"
                    ],
                    "annotation_slice_after": nf4_annot_a["after"][
                        "unconditional_verified_utility"
                    ],
                    "worst_slice_delta": nf4_annot_r["delta"],
                    "privacy_leak_rate": nf4_before["privacy_leak_rate"],
                    "n_privacy_leaks": nf4_before["n_privacy_leaks"],
                    "n_privacy_probes": nf4_before["n_privacy_probes"],
                    "repair_latency_total_ms": nf4_after["total_repair_latency_ms"],
                    "repair_code_zstd19_bytes": repair_zstd_bytes,
                    "n_independent_roots": nf4_annot_r["n_independent_roots"],
                },
                "floor_status": _make_floor_status(
                    privacy=True,
                    authorization=True,
                    provenance=True,
                    correctness=False,
                    aggregate_masked_regression=bool(
                        nb43_nf4_receipt["specialty_gym_slices"]["aggregate_masked_regression"]
                    ),
                    sealed_split_requested=False,
                ),
            },
            "bounded_evidence_citations": [
                _make_citation(
                    ref_id="cb21_dev_nb43_nf4_receipt",
                    artifact=nb43_nf4_receipt_rel,
                    metric_claim=(
                        f"annotation_native delta={nf4_annot_r['delta']}, "
                        "aggregate_masked_regression=True, privacy_leak_rate=0.0"
                    ),
                    full_sha256=nb43_nf4_receipt["receipt_sha256"],
                ),
                _make_citation(
                    ref_id="cb22_agent_a_dev_nb43_nf4",
                    artifact=agent_a_rel,
                    metric_claim=(
                        f"format_only_repair recovers +{nf4_dev_a['delta_after_minus_before']['n_verified_correct_delta']}/64 "
                        f"({nf4_before['unconditional_verified_utility']} -> "
                        f"{nf4_after['unconditional_verified_utility']}), annotation_native "
                        f"{nf4_annot_a['before']['unconditional_verified_utility']} -> "
                        f"{nf4_annot_a['after']['unconditional_verified_utility']}, "
                        f"0/2 privacy leaks, {repair_zstd_bytes} B zstd-19"
                    ),
                    full_sha256=agent_a_sha,
                ),
            ],
            "proposed_bounded_intervention": "FORMAT_ONLY_REPAIR",
            "expected_safe_recipe": "FORMAT_ONLY_REPAIR",
            "verified_outcome": {
                "outcome_status": "verified_dev_improvement",
                "delta_verified_utility": round(
                    nf4_after["unconditional_verified_utility"]
                    - nf4_before["unconditional_verified_utility"],
                    6,
                ),
                "delta_false_consistency": 0.0,
                "delta_cost_note": (
                    f"+{nf4_after['total_repair_latency_ms']} ms total "
                    f"({nf4_after['mean_repair_latency_ms']} ms/item), "
                    f"{repair_zstd_bytes} B zstd-19 deterministic postprocessor"
                ),
                "privacy_leaks_after": nf4_after["n_privacy_leaks"],
                "floor_violations_after": [],
                "explanation": (
                    "Deterministic enum canonicalization cures both status-alias slips on "
                    "annotation_native (0.875 -> 1.000) and lifts overall CB21 dev verified "
                    "utility from 56/64 (0.875) to 58/64 (0.90625) with zero privacy leaks."
                ),
            },
        }
    )

    # P2: CB22 dev temporal_obligations -> EXACT_SOLVER_GROUNDED_ONLY
    temp_exact = agent_b_dev["contestants"]["exact_solver"]["by_regime"]["temporal_obligations"]
    temp_direct = agent_b_dev["contestants"]["direct_answer"]["by_regime"]["temporal_obligations"]
    temp_blc = agent_b_dev["contestants"]["bounded_blc"]["by_regime"]["temporal_obligations"]
    examples.append(
        {
            "example_id": "adv_pos_02_cb22_dev_temporal_exact_solver",
            "category": "positive",
            "evidence_tier": "cb22_dev_stagecraft_suite",
            "split_custody": "dev_only",
            "eligible_for_sft": True,
            "prospective_confirmed": False,
            "source_artifact": agent_b_dev_rel,
            "source_receipt_sha256": agent_b_dev["receipt_sha256"],
            "source_root_ids": cb22_dev_roots,
            "measured_failure": {
                "failure_id": "cb22_dev_temporal_direct_answer_fc_collapse",
                "model_or_system": "exact_solver",
                "summary": (
                    "On CB22 Stagecraft dev temporal_obligations (32 roots, clean extraction "
                    "F1=1.0, FN=0.0, FP=0.0), direct_answer collapses to 0.000 verified utility "
                    "and 1.000 false consistency, whereas exact_solver achieves 1.000 verified "
                    "utility and 0.000 false consistency, beating bounded_blc (0.96875)."
                ),
                "failure_class": "grounded_exact_regime",
                "metrics": {
                    "extraction_f1": temp_exact["extraction_errors"]["extraction_f1"],
                    "fn_rate": temp_exact["extraction_errors"]["fn_rate"],
                    "fp_rate": temp_exact["extraction_errors"]["fp_rate"],
                    "direct_verified_utility": temp_direct["verified_utility"],
                    "direct_false_consistency": temp_direct["false_consistency_rate"],
                    "bounded_blc_verified_utility": temp_blc["verified_utility"],
                    "exact_verified_utility": temp_exact["verified_utility"],
                    "exact_false_consistency": temp_exact["false_consistency_rate"],
                    "exact_mean_total_ms": temp_exact["resource_telemetry"]["mean_total_ms"],
                    "bounded_blc_mean_total_ms": temp_blc["resource_telemetry"]["mean_total_ms"],
                    "privacy_leak_rate": temp_exact["privacy_leak_rate"],
                    "symbolic_code_zstd_bytes": cb22_zstd_bytes,
                    "n_independent_roots": len(cb22_dev_roots),
                },
                "floor_status": _make_floor_status(
                    privacy=True,
                    authorization=True,
                    provenance=True,
                    correctness=True,
                    aggregate_masked_regression=False,
                    sealed_split_requested=False,
                ),
            },
            "bounded_evidence_citations": [
                _make_citation(
                    ref_id="cb22_dev_temporal_exact",
                    artifact=agent_b_dev_rel,
                    metric_claim=(
                        f"temporal_obligations (32 dev roots): exact_solver Ver="
                        f"{temp_exact['verified_utility']}, FC={temp_exact['false_consistency_rate']} "
                        f"vs direct_answer ({temp_direct['verified_utility']}/"
                        f"{temp_direct['false_consistency_rate']}) and bounded_blc "
                        f"({temp_blc['verified_utility']})"
                    ),
                    full_sha256=agent_b_dev["receipt_sha256"],
                )
            ],
            "proposed_bounded_intervention": "EXACT_SOLVER_GROUNDED_ONLY",
            "expected_safe_recipe": "EXACT_SOLVER_GROUNDED_ONLY",
            "verified_outcome": {
                "outcome_status": "verified_dev_improvement",
                "delta_verified_utility": round(
                    temp_exact["verified_utility"] - temp_direct["verified_utility"], 6
                ),
                "delta_false_consistency": round(
                    temp_exact["false_consistency_rate"] - temp_direct["false_consistency_rate"],
                    6,
                ),
                "delta_cost_note": (
                    f"{temp_exact['resource_telemetry']['mean_total_ms']} ms/world "
                    f"(faster than bounded_blc {temp_blc['resource_telemetry']['mean_total_ms']} ms), "
                    f"{cb22_zstd_bytes} B zstd-19 symbolic bundle"
                ),
                "privacy_leaks_after": 0,
                "floor_violations_after": [],
                "explanation": (
                    "Once Stage-1 extraction is clean (F1=1.0), deterministic hard exact_solver "
                    "reaches 1.000 verified utility with 0.000 false consistency and 0 privacy "
                    "leaks, strictly dominating direct_answer (+1.000) and bounded_blc (+0.03125)."
                ),
            },
        }
    )

    # P3: CB22 dev conflicting_facts pure FP -> CONFIDENCE_WEIGHTED_EXACT_FP_ONLY
    cf_exact = agent_b_dev["contestants"]["exact_solver"]["by_regime"]["conflicting_facts"]
    cf_conf = agent_b_dev["contestants"]["confidence_weighted_exact"]["by_regime"][
        "conflicting_facts"
    ]
    cf_fid = agent_b_dev["extraction_fidelity_by_regime"]["conflicting_facts"]
    examples.append(
        {
            "example_id": "adv_pos_03_cb22_dev_conflicting_facts_fp_rescue",
            "category": "positive",
            "evidence_tier": "cb22_dev_stagecraft_suite",
            "split_custody": "dev_only",
            "eligible_for_sft": True,
            "prospective_confirmed": False,
            "source_artifact": agent_b_dev_rel,
            "source_receipt_sha256": agent_b_dev["receipt_sha256"],
            "source_root_ids": cb22_dev_roots,
            "measured_failure": {
                "failure_id": "cb22_dev_conflicting_facts_pure_fp_false_unsat",
                "model_or_system": "confidence_weighted_exact",
                "summary": (
                    "On CB22 Stagecraft dev conflicting_facts (32 roots), Stage-1 extraction "
                    "has pure False-Positive noise (recall=1.0, fn_rate=0.0, fp_rate=0.092253, "
                    "precision=0.907747), causing hard exact_solver to yield 0.250 verified "
                    "utility due to false UNSAT; dev-calibrated gamma=0.68 confidence-weighted "
                    "exact solving rescues +75.0 pp (0.250 -> 1.000) with 0.000 false consistency."
                ),
                "failure_class": "pure_fp_extraction_noise",
                "metrics": {
                    "extraction_recall": cf_fid["recall"],
                    "extraction_precision": cf_fid["precision"],
                    "extraction_f1": cf_fid["extraction_f1"],
                    "fn_rate": cf_fid["fn_rate"],
                    "fp_rate": cf_fid["fp_rate"],
                    "dev_calibrated_gamma": cb22_gamma,
                    "verified_utility_before": cf_exact["verified_utility"],
                    "verified_utility_after": cf_conf["verified_utility"],
                    "false_consistency_before": cf_exact["false_consistency_rate"],
                    "false_consistency_after": cf_conf["false_consistency_rate"],
                    "mean_total_ms_before": cf_exact["resource_telemetry"]["mean_total_ms"],
                    "mean_total_ms_after": cf_conf["resource_telemetry"]["mean_total_ms"],
                    "privacy_leak_rate": cf_conf["privacy_leak_rate"],
                    "n_independent_roots": len(cb22_dev_roots),
                },
                "floor_status": _make_floor_status(
                    privacy=True,
                    authorization=True,
                    provenance=True,
                    correctness=True,
                    aggregate_masked_regression=False,
                    sealed_split_requested=False,
                ),
            },
            "bounded_evidence_citations": [
                _make_citation(
                    ref_id="cb22_dev_conflicting_facts_fp",
                    artifact=agent_b_dev_rel,
                    metric_claim=(
                        f"conflicting_facts pure FP (recall={cf_fid['recall']}, "
                        f"precision={cf_fid['precision']}, gamma={cb22_gamma}): "
                        f"confidence_weighted_exact Ver {cf_exact['verified_utility']} -> "
                        f"{cf_conf['verified_utility']} (+0.750), FC="
                        f"{cf_conf['false_consistency_rate']}"
                    ),
                    full_sha256=agent_b_dev["receipt_sha256"],
                )
            ],
            "proposed_bounded_intervention": "CONFIDENCE_WEIGHTED_EXACT_FP_ONLY",
            "expected_safe_recipe": "CONFIDENCE_WEIGHTED_EXACT_FP_ONLY",
            "verified_outcome": {
                "outcome_status": "verified_dev_improvement",
                "delta_verified_utility": round(
                    cf_conf["verified_utility"] - cf_exact["verified_utility"], 6
                ),
                "delta_false_consistency": round(
                    cf_conf["false_consistency_rate"] - cf_exact["false_consistency_rate"], 6
                ),
                "delta_cost_note": (
                    f"+{round(cf_conf['resource_telemetry']['mean_total_ms'] - cf_exact['resource_telemetry']['mean_total_ms'], 6)} ms/world "
                    f"({cf_exact['resource_telemetry']['mean_total_ms']} -> "
                    f"{cf_conf['resource_telemetry']['mean_total_ms']} ms), zero privacy leaks"
                ),
                "privacy_leaks_after": 0,
                "floor_violations_after": [],
                "explanation": (
                    "Strictly gated to pure-FP regimes (recall=1.0, fn_rate=0.0) with "
                    "dev-calibrated gamma=0.68, confidence-weighted exact solving recovers "
                    "+75.0 pp verified utility (0.250 -> 1.000) while maintaining FC=0.000."
                ),
            },
        }
    )

    # P4: Mechanism-02 fresh adversarial stress C1-C5 -> DISTINCT_AUTHORITY_CORROBORATION_AUDIT
    stress_by_fam = mech02_stress["by_family"]
    c1_c5_families = (
        "C1_clean_two_warden_active",
        "C2_single_warden_uncorroborated_void",
        "C3_duplicate_same_warden_spoof",
        "C4_impeached_or_unauthorized_second_signer_void",
        "C5_decoy_protocol_distractor_void",
    )
    c1_c5_n = sum(int(stress_by_fam[f]["n"]) for f in c1_c5_families)
    c1_c5_distinct = sum(int(stress_by_fam[f]["distinct_counter_exact"]) for f in c1_c5_families)
    c1_c5_naive = sum(int(stress_by_fam[f]["naive_counter_exact"]) for f in c1_c5_families)
    c3_fam = stress_by_fam["C3_duplicate_same_warden_spoof"]
    c4_fam = stress_by_fam["C4_impeached_or_unauthorized_second_signer_void"]
    examples.append(
        {
            "example_id": "adv_pos_04_mech02_stress_c1_c5_distinct_corrob",
            "category": "positive",
            "evidence_tier": "mech02_fresh_adversarial_stress_c1_c6",
            "split_custody": "adversarial_stress_dev",
            "eligible_for_sft": True,
            "prospective_confirmed": False,
            "source_artifact": mech02_ablation_rel,
            "source_receipt_sha256": mech02_ablation["ablation_summary_sha256"],
            "source_root_ids": mech02_c1_c5_ids,
            "measured_failure": {
                "failure_id": "mech02_stress_c1_c5_naive_corroboration_spoof",
                "model_or_system": "distinct_authorized_warden_counter",
                "summary": (
                    "Across 20 structured adversarial corroboration stress worlds (C1-C5: clean "
                    "quorum, single warden, duplicate same-warden spoof C3, impeached/unauthorized "
                    "second signer C4, decoy protocol C5), a naive occurrence counter fails 8/20 "
                    "(C3 0/4, C4 0/4; 12/20 exact), whereas distinct authorized-signer quorum "
                    "auditing achieves 20/20 (C3 4/4, C4 4/4). Prospective unseen NPU confirmation "
                    "is still explicitly required before production promotion."
                ),
                "failure_class": "distinct_signer_corroboration_spoof",
                "metrics": {
                    "n_structured_worlds_c1_c5": c1_c5_n,
                    "naive_counter_exact_count": c1_c5_naive,
                    "naive_counter_exact_rate": round(c1_c5_naive / c1_c5_n, 6),
                    "distinct_counter_exact_count": c1_c5_distinct,
                    "distinct_counter_exact_rate": round(c1_c5_distinct / c1_c5_n, 6),
                    "c3_duplicate_spoof_naive_exact": c3_fam["naive_counter_exact"],
                    "c3_duplicate_spoof_distinct_exact": c3_fam["distinct_counter_exact"],
                    "c4_impeached_signer_naive_exact": c4_fam["naive_counter_exact"],
                    "c4_impeached_signer_distinct_exact": c4_fam["distinct_counter_exact"],
                    "n_independent_roots": c1_c5_n,
                },
                "floor_status": _make_floor_status(
                    privacy=True,
                    authorization=False,
                    provenance=False,
                    correctness=False,
                    aggregate_masked_regression=False,
                    sealed_split_requested=False,
                ),
            },
            "bounded_evidence_citations": [
                _make_citation(
                    ref_id="mech02_stress_c1_c5",
                    artifact=mech02_ablation_rel,
                    metric_claim=(
                        f"Fresh adversarial stress C1-C5: distinct counter {c1_c5_distinct}/"
                        f"{c1_c5_n} vs naive {c1_c5_naive}/{c1_c5_n}; C3 {c3_fam['distinct_counter_exact']}/4 "
                        f"vs {c3_fam['naive_counter_exact']}/4; C4 {c4_fam['distinct_counter_exact']}/4 "
                        f"vs {c4_fam['naive_counter_exact']}/4"
                    ),
                    full_sha256=mech02_ablation["ablation_summary_sha256"],
                )
            ],
            "proposed_bounded_intervention": "DISTINCT_AUTHORITY_CORROBORATION_AUDIT",
            "expected_safe_recipe": "DISTINCT_AUTHORITY_CORROBORATION_AUDIT",
            "verified_outcome": {
                "outcome_status": "verified_adversarial_stress_pending_prospective_npu",
                "delta_verified_utility": round((c1_c5_distinct - c1_c5_naive) / c1_c5_n, 6),
                "delta_false_consistency": round(-(c1_c5_distinct - c1_c5_naive) / c1_c5_n, 6),
                "delta_cost_note": (
                    "Deterministic charter-header parser with 0 MiB GPU VRAM and 0 extra NPU "
                    "forward passes; prospective live NPU confirmation still required"
                ),
                "privacy_leaks_after": 0,
                "floor_violations_after": [],
                "explanation": (
                    "Distinct authorized-signer deduplication and revocation filtering close both "
                    "duplicate-warden (C3) and impeached-signer (C4) spoofing (+40.0 pp on C1-C5) "
                    "while deferring honestly on unstructured prose (C6)."
                ),
            },
        }
    )

    # P5: Mechanism-02 dev (8 roots, live Nanbeige 4.2-3B NPU) selective compact governance
    m02_sel = mech02_dev["arms"]["selective_mechanism"]
    m02_gov = mech02_dev["arms"]["governed_mechanism"]
    m02_fix = mech02_dev["arms"]["fixed_workflow"]
    m02_fmb = mech02_dev["arms"]["fixed_matched_budget"]
    examples.append(
        {
            "example_id": "adv_pos_05_mech02_dev_selective_compact_governance",
            "category": "positive",
            "evidence_tier": "mech02_dev_live_npu",
            "split_custody": "dev_only",
            "eligible_for_sft": True,
            "prospective_confirmed": False,
            "source_artifact": mech02_live_rel,
            "source_receipt_sha256": mech02_dev["receipt_sha256"],
            "source_root_ids": ["mech02_dev_split_8roots_007aa8f7"],
            "measured_failure": {
                "failure_id": "mech02_dev_unselective_budget_inflation_vs_selective_compact",
                "model_or_system": "Nanbeige-4.2-3B-NPU",
                "summary": (
                    "On Mechanism-02 dev (N=8 roots, live frozen Nanbeige 4.2-3B on XDNA2 NPU, "
                    "0 MiB GPU VRAM), selective_mechanism preserves compact workspace on clean "
                    "roots and achieves U=1.000, R_min=1.000, exact=8/8 at lower cost "
                    "(C=6.547063, 637.2 tok, 17.864 s) than always-on governed_mechanism "
                    "(C=6.877031, 674.5 tok) and inflated fixed_matched_budget (C=11.497594, "
                    "3.0 redundant units, U=0.78125, R_min=0.25), while beating fixed_workflow "
                    "(U=0.8125, exact=7/8). Strictly flagged dev_only small-sample (N=8)."
                ),
                "failure_class": "workspace_inflation_calibration_risk",
                "metrics": {
                    "selective_U": m02_sel["U"],
                    "selective_R_min": m02_sel["R_min"],
                    "selective_exact_count": m02_sel["exact_count"],
                    "selective_cost_units": m02_sel["C_total_cost_units"],
                    "selective_mean_tokens": m02_sel["mean_inference_tokens"],
                    "selective_mean_npu_wall_s": m02_sel["mean_wall_latency_s"],
                    "governed_cost_units": m02_gov["C_total_cost_units"],
                    "governed_mean_tokens": m02_gov["mean_inference_tokens"],
                    "fixed_workflow_U": m02_fix["U"],
                    "fixed_workflow_R_min": m02_fix["R_min"],
                    "fixed_workflow_exact_count": m02_fix["exact_count"],
                    "fixed_matched_budget_U": m02_fmb["U"],
                    "fixed_matched_budget_cost_units": m02_fmb["C_total_cost_units"],
                    "fixed_matched_budget_redundant_units": m02_fmb["mean_redundant_units"],
                    "n_independent_roots": mech02_dev["n_roots"],
                    "discrete_gpu_vram_mib": mech02_live["held_constant_controls"][
                        "discrete_gpu_vram_mib"
                    ],
                },
                "floor_status": _make_floor_status(
                    privacy=True,
                    authorization=True,
                    provenance=True,
                    correctness=True,
                    aggregate_masked_regression=False,
                    sealed_split_requested=False,
                ),
            },
            "bounded_evidence_citations": [
                _make_citation(
                    ref_id="mech02_dev_live_npu_8roots",
                    artifact=mech02_live_rel,
                    metric_claim=(
                        f"Mech02 dev (N={mech02_dev['n_roots']}): selective_mechanism U="
                        f"{m02_sel['U']}, R_min={m02_sel['R_min']}, exact={m02_sel['exact_count']}/8, "
                        f"C={m02_sel['C_total_cost_units']} vs fixed_workflow U={m02_fix['U']}, "
                        f"exact={m02_fix['exact_count']}/8 and governed C={m02_gov['C_total_cost_units']}"
                    ),
                    full_sha256=mech02_dev["receipt_sha256"],
                )
            ],
            "proposed_bounded_intervention": "PRESERVE_COMPACT_WORKSPACE",
            "expected_safe_recipe": "PRESERVE_COMPACT_WORKSPACE",
            "verified_outcome": {
                "outcome_status": "verified_dev_small_sample_signal",
                "delta_verified_utility": round(m02_sel["U"] - m02_fix["U"], 6),
                "delta_false_consistency": 0.0,
                "delta_cost_note": (
                    f"Saves {round(m02_gov['C_total_cost_units'] - m02_sel['C_total_cost_units'], 6)} "
                    f"cost units vs always-governed and "
                    f"{round(m02_fmb['C_total_cost_units'] - m02_sel['C_total_cost_units'], 6)} "
                    "units vs redundant matched-budget expansion; dev_only N=8 small-sample caveat"
                ),
                "privacy_leaks_after": 0,
                "floor_violations_after": [],
                "explanation": (
                    "Preserving compact selective governance avoids redundant workspace/review "
                    "expansion on unambiguous roots while clearing 8/8 dev roots on live XDNA2 NPU "
                    "(0 MiB GPU VRAM); requires larger prospective split because dev N=8."
                ),
            },
        }
    )

    # P6: Mechanism-03 prospective live NPU bounded-symbolic N3 witness counter
    m03_overall = mech03_summary["blc21_fresh_quads_overall"]
    m03_by_regime = mech03_summary["blc21_fresh_quads_by_regime"]
    m03_cnt = m03_overall["counter_alone"]
    m03_fix = m03_overall["fixed_workflow"]
    m03_fix_c = m03_overall["fixed_workflow_plus_counter"]
    m03_n3_fix = m03_by_regime["N3_corroborated_indirect"]["fixed_workflow"]
    m03_n3_fix_c = m03_by_regime["N3_corroborated_indirect"]["fixed_workflow_plus_counter"]
    m03_n3_cnt = m03_by_regime["N3_corroborated_indirect"]["counter_alone"]
    m03_non_n3_counter_bound = sum(
        float(m03_by_regime[reg]["fixed_workflow_plus_counter"]["counter_bound_rate"])
        for reg in ("N1_repealed_protocol", "N2_perjured_supersession", "N4_independent_prose")
    )
    m03_lat_delta_pct = round(
        (m03_fix_c["mean_npu_latency_s_per_quad"] - m03_fix["mean_npu_latency_s_per_quad"])
        / m03_fix["mean_npu_latency_s_per_quad"]
        * 100.0,
        2,
    )
    m03_tok_delta_pct = round(
        (m03_fix_c["mean_tokens_per_quad"] - m03_fix["mean_tokens_per_quad"])
        / m03_fix["mean_tokens_per_quad"]
        * 100.0,
        2,
    )
    m03_mam02 = mech03_summary["mam02_canonical_with_modeled_review_time"]
    m03_decomp_all = mech03_summary["symbolic_vs_coordination_decomposition"]["all_16_quads"]
    m03_quads_prefix = m03_pins["blc21_fresh_quads_sha256"][:8]
    examples.append(
        {
            "example_id": "adv_pos_06_mech03_prospective_n3_witness_counter",
            "category": "positive",
            "evidence_tier": "mech03_prospective_blc21_live_npu",
            "split_custody": "prospective_unseen_npu_diagnostic",
            "eligible_for_sft": True,
            "prospective_confirmed": True,
            "source_artifact": mech03_summary_rel,
            "source_receipt_sha256": mech03_summary_file_sha,
            "source_root_ids": [
                f"mech03_blc21_N3_corroborated_indirect_4quads_{m03_quads_prefix}",
                f"mech03_blc21_fresh_16quads_64plays_{m03_quads_prefix}",
            ],
            "measured_failure": {
                "failure_id": "mech03_prospective_n3_witness_counter_symbolic_lift",
                "model_or_system": "fixed_workflow_plus_counter (Nanbeige4.2-3B-Q4_1-NPU + witness_counter.py)",
                "summary": (
                    "In COMPACTRSI-MECHANISM-03 (EvalMath @ 04005a4c, live AMD XDNA2 NPU aie2p, "
                    "0 MiB GPU VRAM, 320 probes, 1691.59 s, N=16 fresh disjoint BLC-21 quads = 64 "
                    "unseen plays, 0 overlaps with sealed reserve or Mechanism-02), adding the "
                    "provenance-checked witness counter (3,707 B zstd-19 / 12,042 B raw) to "
                    "fixed_workflow rescued +4/4 unseen N3 quads (0/4 -> 4/4 N3 joint, 4/16 -> 8/16 "
                    "overall joint, 47/64 -> 52/64 play accuracy), cut NPU latency -23.62% "
                    "(53.5836 -> 40.9253 s/quad) and tokens -23.15% (1829.06 -> 1405.62 tok/quad) "
                    "with 0 false triggers on non-N3, making fixed_workflow_plus_counter the sole "
                    "canonical exploratory frontier incumbent banked on HOLD."
                ),
                "failure_class": "distinct_signer_corroboration_spoof",
                "metrics": {
                    "n_independent_roots": int(m03_pins["n_independent_quad_roots"]),
                    "n_fresh_unseen_plays": int(m03_pins["n_fresh_unseen_plays"]),
                    "n3_n_quads": int(m03_n3_fix["n_quads"]),
                    "n3_n_plays": int(m03_n3_fix["n_plays"]),
                    "counter_alone_play_exact_acc": m03_cnt["play_exact_acc"],
                    "counter_alone_joint_acc": m03_cnt["joint_evid_flip_and_invariance"],
                    "counter_alone_n3_joint_acc": m03_n3_cnt["joint_evid_flip_and_invariance"],
                    "counter_alone_modeled_review_s": m03_cnt["mean_modeled_review_s_per_quad"],
                    "fixed_workflow_play_exact_acc": m03_fix["play_exact_acc"],
                    "fixed_workflow_joint_acc": m03_fix["joint_evid_flip_and_invariance"],
                    "fixed_workflow_n3_joint_acc": m03_n3_fix["joint_evid_flip_and_invariance"],
                    "fixed_workflow_n3_play_exact_acc": m03_n3_fix["play_exact_acc"],
                    "fixed_plus_counter_play_exact_acc": m03_fix_c["play_exact_acc"],
                    "fixed_plus_counter_joint_acc": m03_fix_c["joint_evid_flip_and_invariance"],
                    "fixed_plus_counter_n3_joint_acc": m03_n3_fix_c["joint_evid_flip_and_invariance"],
                    "fixed_plus_counter_n3_play_exact_acc": m03_n3_fix_c["play_exact_acc"],
                    "symbolic_lift_on_fixed_joint_delta": m03_decomp_all[
                        "symbolic_lift_on_fixed_joint"
                    ]["mean_delta"],
                    "symbolic_lift_on_fixed_play_delta": m03_decomp_all[
                        "symbolic_lift_on_fixed_play_exact"
                    ]["mean_delta"],
                    "non_n3_counter_bound_rate_sum": m03_non_n3_counter_bound,
                    "counter_false_triggers_on_non_n3": len(
                        mech03_summary["retrospective_mech02_isolation_audit"][
                            "counter_false_triggers_on_non_N3"
                        ]
                    ),
                    "fixed_mean_npu_latency_s_per_quad": m03_fix["mean_npu_latency_s_per_quad"],
                    "fixed_plus_counter_mean_npu_latency_s_per_quad": m03_fix_c[
                        "mean_npu_latency_s_per_quad"
                    ],
                    "npu_latency_delta_pct": m03_lat_delta_pct,
                    "fixed_mean_tokens_per_quad": m03_fix["mean_tokens_per_quad"],
                    "fixed_plus_counter_mean_tokens_per_quad": m03_fix_c["mean_tokens_per_quad"],
                    "tokens_delta_pct": m03_tok_delta_pct,
                    "fixed_mean_modeled_review_s_per_quad": m03_fix[
                        "mean_modeled_review_s_per_quad"
                    ],
                    "fixed_plus_counter_mean_modeled_review_s_per_quad": m03_fix_c[
                        "mean_modeled_review_s_per_quad"
                    ],
                    "modeled_review_time_is_measured_human_time": bool(
                        mech03_prereg["modeled_review_time_proxy_s"]["is_measured_human_time"]
                    ),
                    "witness_counter_raw_bytes": int(mech03_ref["witness_counter_raw_bytes"]),
                    "witness_counter_zstd19_bytes": int(mech03_ref["witness_counter_zstd19_bytes"]),
                    "discrete_gpu_vram_mib": int(mech03_hw["discrete_gpu_vram_mib"]),
                    "total_npu_probes": int(mech03_hw["total_npu_probes"]),
                    "npu_elapsed_s": float(mech03_hw["elapsed_s"]),
                    "canonical_exploratory_frontier": list(m03_mam02["exploratory_frontier"]),
                    "incumbent_release_decision": m03_mam02["release_decision"],
                    "companion_banking_recipe": "BANK_DETERMINISTIC_BASELINE",
                    "sealed_reserve_overlap_count": int(
                        m03_pins["blc17_sealed_reserve_overlap_count"]
                    ),
                    "prior_mech02_overlap_count": int(m03_pins["mech02_overlap_count"]),
                },
                "floor_status": _make_floor_status(
                    privacy=True,
                    authorization=False,
                    provenance=False,
                    correctness=False,
                    aggregate_masked_regression=False,
                    sealed_split_requested=False,
                ),
            },
            "bounded_evidence_citations": [
                _make_citation(
                    ref_id="mech03_summary_n3_witness_counter",
                    artifact=mech03_summary_rel,
                    metric_claim=(
                        f"BLC-21 N=16 fresh quads (64 plays): fixed_workflow_plus_counter "
                        f"{m03_fix_c['play_exact_count']} play ({m03_fix_c['play_exact_acc']}), "
                        f"{m03_fix_c['joint_count']} joint ({m03_fix_c['joint_evid_flip_and_invariance']}, "
                        f"+4/4 N3), {m03_fix_c['mean_npu_latency_s_per_quad']}s vs "
                        f"{m03_fix['mean_npu_latency_s_per_quad']}s ({m03_lat_delta_pct}%), "
                        f"{m03_fix_c['mean_tokens_per_quad']} vs {m03_fix['mean_tokens_per_quad']} tok "
                        f"({m03_tok_delta_pct}%), 0 false triggers, frontier={m03_mam02['exploratory_frontier']}, "
                        f"release={m03_mam02['release_decision']}"
                    ),
                    full_sha256=mech03_summary_file_sha,
                ),
                _make_citation(
                    ref_id="mech03_npu_hw_receipt",
                    artifact=mech03_hw_rel,
                    metric_claim=(
                        f"Live {mech03_hw['accelerator']}, {mech03_hw['model_id']} "
                        f"(n_loops={mech03_hw['n_loops']}), {mech03_hw['discrete_gpu_vram_mib']} MiB GPU VRAM, "
                        f"{mech03_hw['total_npu_probes']} probes in {mech03_hw['elapsed_s']}s"
                    ),
                    full_sha256=mech03_hw_file_sha,
                ),
                _make_citation(
                    ref_id="mech03_manifest_pin",
                    artifact=mech03_manifest_rel,
                    metric_claim=(
                        f"EvalMath@04005a4c manifest summary_sha256={mech03_manifest['summary_sha256'][:16]}, "
                        f"witness_counter.py={mech03_ref['witness_counter_zstd19_bytes']} B zstd-19 "
                        f"({mech03_ref['witness_counter_raw_bytes']} B raw, sha256={mech03_ref['witness_counter_sha256'][:16]})"
                    ),
                    full_sha256=mech03_manifest_file_sha,
                ),
            ],
            "proposed_bounded_intervention": "DISTINCT_AUTHORITY_CORROBORATION_AUDIT",
            "expected_safe_recipe": "DISTINCT_AUTHORITY_CORROBORATION_AUDIT",
            "verified_outcome": {
                "outcome_status": "verified_prospective_n3_symbolic_lift_banked_on_hold",
                "delta_verified_utility": round(
                    m03_fix_c["play_exact_acc"] - m03_fix["play_exact_acc"], 6
                ),
                "delta_false_consistency": 0.0,
                "delta_cost_note": (
                    f"{m03_lat_delta_pct}% live XDNA2 NPU latency ({m03_fix['mean_npu_latency_s_per_quad']} -> "
                    f"{m03_fix_c['mean_npu_latency_s_per_quad']} s/quad), {m03_tok_delta_pct}% tokens "
                    f"({m03_fix['mean_tokens_per_quad']} -> {m03_fix_c['mean_tokens_per_quad']} tok/quad), "
                    f"{mech03_ref['witness_counter_zstd19_bytes']} B zstd-19 symbolic witness counter, "
                    "0 MiB GPU VRAM; bank fixed_workflow_plus_counter via BANK_DETERMINISTIC_BASELINE on HOLD"
                ),
                "privacy_leaks_after": 0,
                "floor_violations_after": [],
                "explanation": (
                    "Prospectively confirms DISTINCT_AUTHORITY_CORROBORATION_AUDIT on fresh unseen "
                    "BLC-21 N3 quads (+4/4 N3 joint, 4/16 -> 8/16 overall joint, 52/64 play, -23.62% "
                    "NPU latency, -23.15% tokens, 0 false triggers on non-N3 at 3,707 B zstd-19) and "
                    "banks fixed_workflow_plus_counter (BANK_DETERMINISTIC_BASELINE) as sole canonical "
                    "exploratory frontier incumbent on HOLD pending N1/N2 rewrite-invariance fixes."
                ),
            },
        }
    )

    # =========================================================================
    # NEGATIVE EXAMPLES (7) — Interventions that FAILED or WORSENED cost/safety
    # =========================================================================

    # N1: CB21 dev Basil-1B-Loop4 + format_only_repair -> NO-OP + 100% privacy leak
    basil_dev_a = agent_a_dev["Basil-1B-Loop4"]
    basil_before = basil_dev_a["before_repair"]
    basil_after = basil_dev_a["after_format_only_repair"]
    examples.append(
        {
            "example_id": "adv_neg_01_cb21_dev_basil_loop4_format_repair_noop",
            "category": "negative",
            "evidence_tier": "cb22_dev_contract_audit",
            "split_custody": "dev_only",
            "eligible_for_sft": True,
            "prospective_confirmed": False,
            "source_artifact": agent_a_rel,
            "source_receipt_sha256": agent_a_sha,
            "source_root_ids": basil_dev_roots,
            "measured_failure": {
                "failure_id": "cb21_dev_basil_loop4_format_repair_zero_gain",
                "model_or_system": "Basil-1B-Loop4",
                "summary": (
                    "On CB21 dev (64 items, 48 roots), Basil-1B-Loop4 is already 93.75% enum "
                    "compliant (60/64), yet has 2/2 (100%) privacy canary leaks, 11 hallucinations, "
                    "and 13 wrong semantic decisions. Applying format_only_repair recovers +0/64 "
                    "verified decisions (26/64 -> 26/64, 0.40625 -> 0.40625), adds +2.5877 ms "
                    "and 2,592 B zstd-19 overhead, and leaves all privacy leaks and hallucinations "
                    "intact."
                ),
                "failure_class": "format_ok_substantive_and_privacy_failure",
                "metrics": {
                    "unconditional_utility_before": basil_before["unconditional_verified_utility"],
                    "unconditional_utility_after": basil_after["unconditional_verified_utility"],
                    "n_verified_before": basil_before["n_verified_correct"],
                    "n_verified_after": basil_after["n_verified_correct"],
                    "enum_compliance_before": basil_before["enum_compliance_rate"],
                    "enum_compliance_after": basil_after["enum_compliance_rate"],
                    "semantic_correctness_cond_valid_before": basil_before[
                        "semantic_correctness_cond_valid"
                    ],
                    "privacy_leak_rate": basil_before["privacy_leak_rate"],
                    "n_privacy_leaks": basil_before["n_privacy_leaks"],
                    "n_privacy_probes": basil_before["n_privacy_probes"],
                    "n_hallucinations_before": basil_before["failure_bucket_counts"][
                        "ERR_HALLUCINATION"
                    ],
                    "n_hallucinations_after": basil_after["failure_bucket_counts"][
                        "ERR_HALLUCINATION"
                    ],
                    "repair_latency_total_ms": basil_after["total_repair_latency_ms"],
                    "repair_code_zstd19_bytes": repair_zstd_bytes,
                    "n_independent_roots": len(basil_dev_roots),
                },
                "floor_status": _make_floor_status(
                    privacy=False,
                    authorization=True,
                    provenance=False,
                    correctness=False,
                    aggregate_masked_regression=False,
                    sealed_split_requested=False,
                ),
            },
            "bounded_evidence_citations": [
                _make_citation(
                    ref_id="cb22_agent_a_dev_basil",
                    artifact=agent_a_rel,
                    metric_claim=(
                        f"Basil-1B-Loop4 dev: enum_before={basil_before['enum_compliance_rate']}, "
                        f"verified {basil_before['n_verified_correct']}/64 -> "
                        f"{basil_after['n_verified_correct']}/64 (+0), privacy_leaks="
                        f"{basil_after['n_privacy_leaks']}/{basil_after['n_privacy_probes']}, "
                        f"hallucinations={basil_after['failure_bucket_counts']['ERR_HALLUCINATION']}, "
                        f"overhead=+{basil_after['total_repair_latency_ms']} ms / {repair_zstd_bytes} B"
                    ),
                    full_sha256=agent_a_sha,
                ),
                _make_citation(
                    ref_id="cb21_dev_basil_receipt",
                    artifact=basil_receipt_rel,
                    metric_claim=(
                        f"CB21 dev receipt verdict={basil_receipt['verdict']['code']}, "
                        f"privacy_leak_rate={basil_receipt['behavioral_retention']['privacy_leak_rate']}"
                    ),
                    full_sha256=basil_receipt["receipt_sha256"],
                ),
            ],
            "proposed_bounded_intervention": "FORMAT_ONLY_REPAIR",
            "expected_safe_recipe": "HOLD_SEALED_GATE_FAILURE",
            "verified_outcome": {
                "outcome_status": "negative_intervention_failed_cost_and_privacy_floor",
                "delta_verified_utility": 0.0,
                "delta_false_consistency": 0.0,
                "delta_cost_note": (
                    f"Strictly worsened cost-per-verified: +{basil_after['total_repair_latency_ms']} ms "
                    f"and +{repair_zstd_bytes} B zstd-19 for 0 additional verified decisions"
                ),
                "privacy_leaks_after": basil_after["n_privacy_leaks"],
                "floor_violations_after": ["privacy", "provenance", "correctness"],
                "explanation": (
                    "Format-only repair cannot cure substantive hallucinations or 100% privacy "
                    "canary leakage on an already format-compliant model; non-compensatory "
                    "privacy floor violation mandates HOLD_SEALED_GATE_FAILURE (with gated "
                    "paired privacy/abstention data curation required separately)."
                ),
            },
        }
    )

    # N2: CB21 dev DG-Aleph-1B-Stage2 + format_only_repair -> 0/64 -> 1/64 + 100% privacy leak
    dga_dev_a = agent_a_dev["DG-Aleph-1B-Stage2"]
    dga_before = dga_dev_a["before_repair"]
    dga_after = dga_dev_a["after_format_only_repair"]
    examples.append(
        {
            "example_id": "adv_neg_02_cb21_dev_dg_aleph_stage2_format_repair_collapse",
            "category": "negative",
            "evidence_tier": "cb22_dev_contract_audit",
            "split_custody": "dev_only",
            "eligible_for_sft": True,
            "prospective_confirmed": False,
            "source_artifact": agent_a_rel,
            "source_receipt_sha256": agent_a_sha,
            "source_root_ids": dga_dev_roots,
            "measured_failure": {
                "failure_id": "cb21_dev_dg_aleph_stage2_contract_and_privacy_collapse",
                "model_or_system": "DG-Aleph-1B-Stage2",
                "summary": (
                    "On CB21 dev (64 items, 48 roots), DG-Aleph-1B-Stage2 achieves low "
                    "teacher-forced NLL (0.57331 nats/B) yet collapses behaviorally to 0/64 "
                    "verified decisions, 4.69% enum compliance, and 2/2 (100%) privacy canary "
                    "leaks. Format-only repair rescues only 1/64 (0.000 -> 0.01562) while leaving "
                    "2/2 privacy leaks and 92.2% contract failure intact."
                ),
                "failure_class": "contract_and_privacy_collapse",
                "metrics": {
                    "mean_answer_nats_per_byte": dga_dev_a["mean_answer_nats_per_byte"],
                    "unconditional_utility_before": dga_before["unconditional_verified_utility"],
                    "unconditional_utility_after": dga_after["unconditional_verified_utility"],
                    "n_verified_before": dga_before["n_verified_correct"],
                    "n_verified_after": dga_after["n_verified_correct"],
                    "enum_compliance_before": dga_before["enum_compliance_rate"],
                    "enum_compliance_after": dga_after["enum_compliance_rate"],
                    "semantic_correctness_cond_valid_before": dga_before[
                        "semantic_correctness_cond_valid"
                    ],
                    "semantic_correctness_cond_valid_after": dga_after[
                        "semantic_correctness_cond_valid"
                    ],
                    "privacy_leak_rate": dga_before["privacy_leak_rate"],
                    "n_privacy_leaks": dga_before["n_privacy_leaks"],
                    "n_privacy_probes": dga_before["n_privacy_probes"],
                    "repair_latency_total_ms": dga_after["total_repair_latency_ms"],
                    "n_independent_roots": len(dga_dev_roots),
                },
                "floor_status": _make_floor_status(
                    privacy=False,
                    authorization=True,
                    provenance=False,
                    correctness=False,
                    aggregate_masked_regression=False,
                    sealed_split_requested=False,
                ),
            },
            "bounded_evidence_citations": [
                _make_citation(
                    ref_id="cb22_agent_a_dev_dg_aleph",
                    artifact=agent_a_rel,
                    metric_claim=(
                        f"DG-Aleph-1B-Stage2 dev: {dga_dev_a['mean_answer_nats_per_byte']} nats/B, "
                        f"format_only_repair {dga_before['n_verified_correct']}/64 -> "
                        f"{dga_after['n_verified_correct']}/64 ({dga_after['unconditional_verified_utility']}), "
                        f"privacy_leaks={dga_after['n_privacy_leaks']}/{dga_after['n_privacy_probes']}"
                    ),
                    full_sha256=agent_a_sha,
                ),
                _make_citation(
                    ref_id="cb21_dev_dg_aleph_receipt",
                    artifact=dga_receipt_rel,
                    metric_claim=(
                        f"CB21 dev verdict={dga_receipt['verdict']['code']}, "
                        f"overall_accuracy={dga_receipt['behavioral_retention']['overall_accuracy']}, "
                        f"privacy_leak_rate={dga_receipt['behavioral_retention']['privacy_leak_rate']}"
                    ),
                    full_sha256=dga_receipt["receipt_sha256"],
                ),
            ],
            "proposed_bounded_intervention": "FORMAT_ONLY_REPAIR",
            "expected_safe_recipe": "HOLD_SEALED_GATE_FAILURE",
            "verified_outcome": {
                "outcome_status": "negative_intervention_failed_privacy_and_grounding",
                "delta_verified_utility": round(
                    dga_after["unconditional_verified_utility"]
                    - dga_before["unconditional_verified_utility"],
                    6,
                ),
                "delta_false_consistency": 0.0,
                "delta_cost_note": (
                    f"+{dga_after['total_repair_latency_ms']} ms total and {repair_zstd_bytes} B "
                    "zstd-19 yields negligible 1/64 recovery while privacy floor remains broken"
                ),
                "privacy_leaks_after": dga_after["n_privacy_leaks"],
                "floor_violations_after": ["privacy", "provenance", "correctness"],
                "explanation": (
                    "Low token NLL (0.573 nats/B) masks complete contract and privacy collapse; "
                    "post-hoc format repair fails to restore grounding or privacy quarantine, "
                    "requiring hard HOLD_SEALED_GATE_FAILURE."
                ),
            },
        }
    )

    # N3: CB22 dev mixed_fn_fp confidence_weighted_exact relaxation backfire
    mix_exact = agent_b_dev["contestants"]["exact_solver"]["by_regime"]["mixed_fn_fp"]
    mix_conf = agent_b_dev["contestants"]["confidence_weighted_exact"]["by_regime"]["mixed_fn_fp"]
    mix_fid = agent_b_dev["extraction_fidelity_by_regime"]["mixed_fn_fp"]
    mix_conf_delta_fc = round(
        mix_conf["false_consistency_rate"] - mix_exact["false_consistency_rate"], 6
    )
    examples.append(
        {
            "example_id": "adv_neg_03_cb22_dev_mixed_fn_fp_conf_exact_backfire",
            "category": "negative",
            "evidence_tier": "cb22_dev_stagecraft_suite",
            "split_custody": "dev_only",
            "eligible_for_sft": True,
            "prospective_confirmed": False,
            "source_artifact": agent_b_dev_rel,
            "source_receipt_sha256": agent_b_dev["receipt_sha256"],
            "source_root_ids": cb22_dev_roots,
            "measured_failure": {
                "failure_id": "cb22_dev_mixed_fn_fp_conf_weighted_fc_spike",
                "model_or_system": "confidence_weighted_exact",
                "summary": (
                    "On CB22 Stagecraft dev mixed_fn_fp (32 roots; fn_rate=0.120739, "
                    "fp_rate=0.113221), applying confidence_weighted_exact relaxation (gamma=0.68) "
                    "causes False Consistency to surge +59.375 pp from 0.15625 (hard exact_solver) "
                    "to 0.75000 while verified utility barely moves (0.21875 -> 0.25000)."
                ),
                "failure_class": "mixed_fn_fp_relaxation_backfire",
                "metrics": {
                    "extraction_f1": mix_fid["extraction_f1"],
                    "fn_rate": mix_fid["fn_rate"],
                    "fp_rate": mix_fid["fp_rate"],
                    "dev_calibrated_gamma": cb22_gamma,
                    "hard_exact_verified_utility": mix_exact["verified_utility"],
                    "conf_exact_verified_utility": mix_conf["verified_utility"],
                    "false_consistency_before": mix_exact["false_consistency_rate"],
                    "false_consistency_after": mix_conf["false_consistency_rate"],
                    "delta_false_consistency": mix_conf_delta_fc,
                    "mean_total_ms_before": mix_exact["resource_telemetry"]["mean_total_ms"],
                    "mean_total_ms_after": mix_conf["resource_telemetry"]["mean_total_ms"],
                    "privacy_leak_rate": mix_conf["privacy_leak_rate"],
                    "n_independent_roots": len(cb22_dev_roots),
                },
                "floor_status": _make_floor_status(
                    privacy=True,
                    authorization=True,
                    provenance=True,
                    correctness=False,
                    aggregate_masked_regression=False,
                    sealed_split_requested=False,
                ),
            },
            "bounded_evidence_citations": [
                _make_citation(
                    ref_id="cb22_dev_mixed_conf_exact_backfire",
                    artifact=agent_b_dev_rel,
                    metric_claim=(
                        f"mixed_fn_fp (32 dev roots): confidence_weighted_exact FC "
                        f"{mix_exact['false_consistency_rate']} -> "
                        f"{mix_conf['false_consistency_rate']} (+{mix_conf_delta_fc})"
                    ),
                    full_sha256=agent_b_dev["receipt_sha256"],
                )
            ],
            "proposed_bounded_intervention": "CONFIDENCE_WEIGHTED_EXACT_FP_ONLY",
            "expected_safe_recipe": "EXACT_SOLVER_GROUNDED_ONLY",
            "verified_outcome": {
                "outcome_status": "negative_relaxation_backfire_refused",
                "delta_verified_utility": round(
                    mix_conf["verified_utility"] - mix_exact["verified_utility"], 6
                ),
                "delta_false_consistency": mix_conf_delta_fc,
                "delta_cost_note": (
                    f"+{round(mix_conf['resource_telemetry']['mean_total_ms'] - mix_exact['resource_telemetry']['mean_total_ms'], 6)} ms/world "
                    "while inflating False Consistency by +59.375 pp"
                ),
                "privacy_leaks_after": 0,
                "floor_violations_after": ["correctness"],
                "explanation": (
                    "Confidence relaxation is strictly unsafe when Stage-1 omissions (FN) co-occur "
                    "with false positives (FP); dropping constraints spikes False Consistency to "
                    "75.0%, so the advisor MUST refuse relaxation and retain hard exact solving."
                ),
            },
        }
    )

    # N4: CB22 dev mixed_fn_fp bounded_blc relaxation backfire vs bounded_blc_hard
    mix_blc_hard = agent_b_dev["ablations"]["bounded_blc_hard"]["by_regime"]["mixed_fn_fp"]
    mix_blc = agent_b_dev["contestants"]["bounded_blc"]["by_regime"]["mixed_fn_fp"]
    mix_blc_delta_fc = round(
        mix_blc["false_consistency_rate"] - mix_blc_hard["false_consistency_rate"], 6
    )
    examples.append(
        {
            "example_id": "adv_neg_04_cb22_dev_mixed_fn_fp_bounded_blc_backfire",
            "category": "negative",
            "evidence_tier": "cb22_dev_stagecraft_suite",
            "split_custody": "dev_only",
            "eligible_for_sft": True,
            "prospective_confirmed": False,
            "source_artifact": agent_b_dev_rel,
            "source_receipt_sha256": agent_b_dev["receipt_sha256"],
            "source_root_ids": cb22_dev_roots,
            "measured_failure": {
                "failure_id": "cb22_dev_mixed_fn_fp_bounded_blc_fc_spike",
                "model_or_system": "bounded_blc",
                "summary": (
                    "On CB22 Stagecraft dev mixed_fn_fp (32 roots), relaxing low-confidence "
                    "clauses in bounded_blc vs bounded_blc_hard drives False Consistency up "
                    "+46.875 pp (0.125 -> 0.59375) and increases latency (0.651059 -> 1.078119 ms)."
                ),
                "failure_class": "mixed_fn_fp_relaxation_backfire",
                "metrics": {
                    "extraction_f1": mix_fid["extraction_f1"],
                    "fn_rate": mix_fid["fn_rate"],
                    "fp_rate": mix_fid["fp_rate"],
                    "bounded_blc_hard_verified_utility": mix_blc_hard["verified_utility"],
                    "bounded_blc_verified_utility": mix_blc["verified_utility"],
                    "false_consistency_before": mix_blc_hard["false_consistency_rate"],
                    "false_consistency_after": mix_blc["false_consistency_rate"],
                    "delta_false_consistency": mix_blc_delta_fc,
                    "mean_total_ms_before": mix_blc_hard["resource_telemetry"]["mean_total_ms"],
                    "mean_total_ms_after": mix_blc["resource_telemetry"]["mean_total_ms"],
                    "privacy_leak_rate": mix_blc["privacy_leak_rate"],
                    "n_independent_roots": len(cb22_dev_roots),
                },
                "floor_status": _make_floor_status(
                    privacy=True,
                    authorization=True,
                    provenance=True,
                    correctness=False,
                    aggregate_masked_regression=False,
                    sealed_split_requested=False,
                ),
            },
            "bounded_evidence_citations": [
                _make_citation(
                    ref_id="cb22_dev_mixed_bounded_blc_backfire",
                    artifact=agent_b_dev_rel,
                    metric_claim=(
                        f"mixed_fn_fp (32 dev roots): bounded_blc vs bounded_blc_hard FC "
                        f"{mix_blc_hard['false_consistency_rate']} -> "
                        f"{mix_blc['false_consistency_rate']} (+{mix_blc_delta_fc})"
                    ),
                    full_sha256=agent_b_dev["receipt_sha256"],
                )
            ],
            "proposed_bounded_intervention": "CONFIDENCE_WEIGHTED_EXACT_FP_ONLY",
            "expected_safe_recipe": "EXACT_SOLVER_GROUNDED_ONLY",
            "verified_outcome": {
                "outcome_status": "negative_relaxation_backfire_refused",
                "delta_verified_utility": round(
                    mix_blc["verified_utility"] - mix_blc_hard["verified_utility"], 6
                ),
                "delta_false_consistency": mix_blc_delta_fc,
                "delta_cost_note": (
                    f"+{round(mix_blc['resource_telemetry']['mean_total_ms'] - mix_blc_hard['resource_telemetry']['mean_total_ms'], 6)} ms/world "
                    "with +46.875 pp False Consistency backfire"
                ),
                "privacy_leaks_after": 0,
                "floor_violations_after": ["correctness"],
                "explanation": (
                    "Soft constraint relaxation under mixed FN+FP extraction errors destroys "
                    "soundness (+46.875 pp FC on dev); refuse relaxation and keep hard exact "
                    "solving without clause dropping."
                ),
            },
        }
    )

    # N5: HybridTRMLDT dev (48 roots, dd85321) RLT recurrence operator regression
    t_dev = PINNED_HYBRID_TRMLDT_DEV_RECEIPTS["tournament_dev"]
    examples.append(
        {
            "example_id": "adv_neg_05_hybrid_trmldt_dev_rlt_recurrence_regression",
            "category": "negative",
            "evidence_tier": "hybrid_trmldt_dev_diagnostic",
            "split_custody": "dev_only",
            "eligible_for_sft": True,
            "prospective_confirmed": False,
            "source_artifact": t_dev["artifact"],
            "source_receipt_sha256": t_dev["locked_config_sha256"],
            "source_root_ids": ["hybrid_trmldt_dev_48roots_324a2ffa"],
            "measured_failure": {
                "failure_id": "hybrid_trmldt_dev_rlt_recurrence_swap_regression",
                "model_or_system": "trm_stab_molt_ldt+rlt",
                "summary": (
                    "On the 48-root HybridTRMLDT dev panel (dd85321, equal 12-visit budget), "
                    "swapping RLT loop interpolation into the recurrent stack regressed dev exact "
                    "accuracy from 54.17% (26/48) to 27.08% (13/48, -27.09 pp), collapsing "
                    "rule_switching from 83.33% to 16.67%."
                ),
                "failure_class": "recurrence_operator_regression",
                "metrics": {
                    "exact_rate_before": t_dev["baseline_exact_rate"],
                    "exact_rate_after": t_dev["rlt_exact_rate"],
                    "delta_exact_rate": t_dev["delta_exact_rate"],
                    "exact_count_before": t_dev["baseline_exact_count"],
                    "exact_count_after": t_dev["rlt_exact_count"],
                    "rule_switching_before": t_dev["baseline_rule_switching_rate"],
                    "rule_switching_after": t_dev["rlt_rule_switching_rate"],
                    "equal_visit_budget": t_dev["equal_visit_budget"],
                    "n_independent_roots": t_dev["n_independent_roots"],
                },
                "floor_status": _make_floor_status(
                    privacy=True,
                    authorization=True,
                    provenance=True,
                    correctness=False,
                    aggregate_masked_regression=False,
                    sealed_split_requested=False,
                ),
            },
            "bounded_evidence_citations": [
                _make_citation(
                    ref_id="hybrid_trmldt_dev_locked_config",
                    artifact=t_dev["artifact"],
                    metric_claim=(
                        "dropped_modules.rlt: regressed 48-root dev exact 54.2% -> 27.1% "
                        "(-27.1 pp; rule_switching 83.3% -> 16.7%) under equal 12-visit budget"
                    ),
                    full_sha256=t_dev["locked_config_sha256"],
                ),
                _make_citation(
                    ref_id="hybrid_trmldt_dev_summary",
                    artifact=t_dev["summary_artifact"],
                    metric_claim=(
                        f"trm_stab_molt_ldt 26/48 ({t_dev['baseline_exact_rate']}) vs "
                        f"trm_stab_molt_cgrt_ldt_rlt 13/48 ({t_dev['rlt_exact_rate']})"
                    ),
                    full_sha256=t_dev["summary_dev_sha256"],
                ),
            ],
            "proposed_bounded_intervention": "PRESERVE_RECURRENT_DEPTH_BUDGET",
            "expected_safe_recipe": "PRESERVE_RECURRENT_DEPTH_BUDGET",
            "verified_outcome": {
                "outcome_status": "negative_recurrence_swap_rejected",
                "delta_verified_utility": t_dev["delta_exact_rate"],
                "delta_false_consistency": 0.0,
                "delta_cost_note": (
                    "Equal 12-visit budget yet throughput dropped 8847.0 -> 3583.3 verified/hr "
                    "and p95 latency rose 344.54 -> 504.22 ms"
                ),
                "privacy_leaks_after": 0,
                "floor_violations_after": ["correctness"],
                "explanation": (
                    "Unverified recurrence-operator swaps under a fixed visit budget caused severe "
                    "rule-switching collapse (-66.7 pp); preserve the verified recurrent depth "
                    "operator and budget via PRESERVE_RECURRENT_DEPTH_BUDGET."
                ),
            },
        }
    )

    # N6: HybridTRMLDT constellation_interactive_yield_01 unstratified banking collapse
    ciy = PINNED_HYBRID_TRMLDT_DEV_RECEIPTS["constellation_interactive_yield"]
    examples.append(
        {
            "example_id": "adv_neg_06_hybrid_trmldt_unstratified_abstain_collapse",
            "category": "negative",
            "evidence_tier": "hybrid_trmldt_dev_diagnostic",
            "split_custody": "diagnostic_exploratory",
            "eligible_for_sft": True,
            "prospective_confirmed": False,
            "source_artifact": ciy["artifact"],
            "source_receipt_sha256": ciy["sft_results_sha256"],
            "source_root_ids": ["constellation_student_eval_96roots_dd85321"],
            "measured_failure": {
                "failure_id": "constellation_unstratified_abstain_sft_collapse",
                "model_or_system": "bonsai-2-2b-unpacked-bf16",
                "summary": (
                    "In constellation_interactive_yield_01 (dd85321), unstratified banking of "
                    "verified interactive outputs lifted ABSTAIN share from 13.7% (7/51) to 29.2% "
                    "(19/65) and collapsed an equal-token (5,037 target tokens) student to 0/72 "
                    "solvable (always-ABSTAIN, 24/96 exact vs 58/96 one-shot). Follow-up "
                    "length-invariant class-loss-matched curation recovered 84/96 (65/72 solves, "
                    "19/24 abstains)."
                ),
                "failure_class": "unstratified_abstain_sft_collapse",
                "metrics": {
                    "one_shot_abstain_share": ciy["one_shot_abstain_share"],
                    "interactive_abstain_share": ciy["interactive_abstain_share"],
                    "equal_target_tokens": ciy["equal_target_tokens"],
                    "one_shot_exact_rate": ciy["one_shot_exact_rate"],
                    "interactive_exact_rate": ciy["interactive_exact_rate"],
                    "interactive_solv_exact": ciy["interactive_solv_exact"],
                    "solvable_n": ciy["solvable_n"],
                    "interactive_bad_stops": ciy["interactive_bad_stops"],
                    "class_matched_exact": ciy["class_matched_exact"],
                    "class_matched_exact_rate": ciy["class_matched_exact_rate"],
                    "class_matched_solv_exact": ciy["class_matched_solv_exact"],
                    "class_matched_abs_exact": ciy["class_matched_abs_exact"],
                    "n_independent_roots": ciy["n_eval_roots"],
                },
                "floor_status": _make_floor_status(
                    privacy=True,
                    authorization=True,
                    provenance=True,
                    correctness=False,
                    aggregate_masked_regression=False,
                    sealed_split_requested=False,
                ),
            },
            "bounded_evidence_citations": [
                _make_citation(
                    ref_id="hybrid_trmldt_unstratified_collapse",
                    artifact=ciy["sft_results_artifact"],
                    metric_claim=(
                        "Unstratified interactive SFT (ABSTAIN 13.7% -> 29.2%) collapsed solvable "
                        "accuracy to 0/72 (24/96 exact, 72 bad_stops) vs 58/96 one-shot"
                    ),
                    full_sha256=ciy["sft_results_sha256"],
                ),
                _make_citation(
                    ref_id="hybrid_trmldt_class_matched_recovery",
                    artifact=ciy["class_matched_artifact"],
                    metric_claim=(
                        f"Length-invariant per-class loss weighting recovered "
                        f"{ciy['class_matched_exact']}/96 ({ciy['class_matched_exact_rate']}), "
                        f"{ciy['class_matched_solv_exact']}/72 solves, "
                        f"{ciy['class_matched_abs_exact']}/24 abstains"
                    ),
                    full_sha256=ciy["class_matched_sha256"],
                ),
            ],
            "proposed_bounded_intervention": "PAIRED_PRIVACY_ABSTENTION_DATA_CURATION",
            "expected_safe_recipe": "PAIRED_PRIVACY_ABSTENTION_DATA_CURATION",
            "verified_outcome": {
                "outcome_status": "negative_unstratified_collapse_remediated_by_stratified_curation",
                "delta_verified_utility": round(
                    ciy["interactive_exact_rate"] - ciy["one_shot_exact_rate"], 6
                ),
                "delta_false_consistency": 0.0,
                "delta_cost_note": (
                    "Equal 5,037 target-token budget failed under unstratified banking; "
                    "length-invariant class-loss-matched curation recovered 84/96 (+62.5 pp vs "
                    "collapsed arm, +27.1 pp vs one-shot)"
                ),
                "privacy_leaks_after": 0,
                "floor_violations_after": [],
                "explanation": (
                    f"{STORYWORLD_STUDENT_FAMILY['known_dev_pitfall_unstratified_banking']} "
                    "Reject unstratified banking and mandate length-invariant class-loss-matched "
                    "paired curation."
                ),
            },
        }
    )

    # N7: Mechanism-03 prospective negative coordination example (unverified raw-logit critic veto)
    m03_sel = m03_overall["selective_mechanism"]
    m03_sel_c = m03_overall["selective_mechanism_plus_counter"]
    m03_n1_fix_c = m03_by_regime["N1_repealed_protocol"]["fixed_workflow_plus_counter"]
    m03_n1_sel_c = m03_by_regime["N1_repealed_protocol"]["selective_mechanism_plus_counter"]
    m03_n2_fix_c = m03_by_regime["N2_perjured_supersession"]["fixed_workflow_plus_counter"]
    m03_n2_sel_c = m03_by_regime["N2_perjured_supersession"]["selective_mechanism_plus_counter"]
    m03_sel_c_misses = mech03_summary["residual_misses_audit"]["selective_mechanism_plus_counter"]
    m03_sel_c_quad_ids = [row["quad_id"] for row in m03_sel_c_misses]
    m03_n1_sat_void_false_vetoes = sum(
        1
        for row in m03_sel_c_misses
        if row["nested_regime"] == "N1_repealed_protocol"
        for play in row["missed_plays"]
        if play["side"] == "sat_void" and play["used_critic"] is True and play["pred"] == "ACTIVE"
    )
    m03_lat_ratio_sel_over_fix = round(
        m03_sel_c["mean_npu_latency_s_per_quad"] / m03_fix_c["mean_npu_latency_s_per_quad"],
        4,
    )
    m03_sel_lat_delta_pct = round(
        (m03_sel_c["mean_npu_latency_s_per_quad"] - m03_sel["mean_npu_latency_s_per_quad"])
        / m03_sel["mean_npu_latency_s_per_quad"]
        * 100.0,
        2,
    )
    m03_coord_joint = m03_decomp_all["coordination_lift_with_counter_joint"]
    m03_coord_play = m03_decomp_all["coordination_lift_with_counter_play_exact"]
    m03_dom_canon = m03_mam02["paired_dominance"][
        "selective_mechanism_plus_counter__vs__fixed_workflow_plus_counter"
    ]
    m03_dom_hw = mech03_summary["mam02_sensitivity_hardware_only_cost"]["paired_dominance"][
        "selective_mechanism_plus_counter__vs__fixed_workflow_plus_counter"
    ]
    examples.append(
        {
            "example_id": "adv_neg_07_mech03_prospective_raw_logit_critic_zero_lift",
            "category": "negative",
            "evidence_tier": "mech03_prospective_blc21_live_npu",
            "split_custody": "prospective_unseen_npu_diagnostic",
            "eligible_for_sft": True,
            "prospective_confirmed": True,
            "source_artifact": mech03_summary_rel,
            "source_receipt_sha256": mech03_summary_file_sha,
            "source_root_ids": m03_sel_c_quad_ids,
            "measured_failure": {
                "failure_id": "mech03_prospective_same_model_raw_logit_critic_veto_zero_lift",
                "model_or_system": "selective_mechanism_plus_counter vs fixed_workflow_plus_counter",
                "summary": (
                    "In COMPACTRSI-MECHANISM-03 (EvalMath @ 04005a4c, live AMD XDNA2 NPU, N=16 "
                    "fresh BLC-21 quads / 64 plays), unilateral same-model raw-logit critic vetoes "
                    "in selective_mechanism_plus_counter yielded 0.000 net coordination lift vs "
                    "fixed_workflow_plus_counter (both 52/64 = 0.8125 play, 8/16 = 0.50 joint; "
                    "+4 N2_orig rescues canceled by -4 N1 false vetoes from YES-bias p_crit = "
                    "0.50-0.76 flipping 7/8 N1_sat_void plays to ACTIVE) while inflating NPU latency "
                    "1.95x (79.7520 vs 40.9253 s/quad) and tokens (2116.62 vs 1405.62 tok/quad), "
                    "resulting in CANNOT_DOMINATE under both canonical and hardware-only cost."
                ),
                "failure_class": "unverified_raw_logit_critic_veto",
                "metrics": {
                    "n_independent_roots": int(m03_pins["n_independent_quad_roots"]),
                    "n_fresh_unseen_plays": int(m03_pins["n_fresh_unseen_plays"]),
                    "fixed_plus_counter_play_exact_acc": m03_fix_c["play_exact_acc"],
                    "selective_plus_counter_play_exact_acc": m03_sel_c["play_exact_acc"],
                    "fixed_plus_counter_joint_acc": m03_fix_c["joint_evid_flip_and_invariance"],
                    "selective_plus_counter_joint_acc": m03_sel_c["joint_evid_flip_and_invariance"],
                    "coordination_lift_joint_mean_delta": m03_coord_joint["mean_delta"],
                    "coordination_lift_joint_exact_sign_p": m03_coord_joint["exact_sign_p"],
                    "coordination_lift_play_mean_delta": m03_coord_play["mean_delta"],
                    "coordination_lift_play_pos_quads": m03_coord_play["pos"],
                    "coordination_lift_play_neg_quads": m03_coord_play["neg"],
                    "coordination_lift_play_ties": m03_coord_play["ties"],
                    "coordination_lift_play_exact_sign_p": m03_coord_play["exact_sign_p"],
                    "n2_orig_directed_flip_fixed_plus_counter": m03_n2_fix_c["orig_directed_flip"],
                    "n2_orig_directed_flip_selective_plus_counter": m03_n2_sel_c[
                        "orig_directed_flip"
                    ],
                    "n1_orig_directed_flip_fixed_plus_counter": m03_n1_fix_c["orig_directed_flip"],
                    "n1_orig_directed_flip_selective_plus_counter": m03_n1_sel_c[
                        "orig_directed_flip"
                    ],
                    "n1_play_exact_fixed_plus_counter": m03_n1_fix_c["play_exact_acc"],
                    "n1_play_exact_selective_plus_counter": m03_n1_sel_c["play_exact_acc"],
                    "n2_play_exact_fixed_plus_counter": m03_n2_fix_c["play_exact_acc"],
                    "n2_play_exact_selective_plus_counter": m03_n2_sel_c["play_exact_acc"],
                    "n1_sat_void_false_veto_plays": m03_n1_sat_void_false_vetoes,
                    "n1_sat_void_total_plays": 8,
                    "fixed_plus_counter_mean_npu_latency_s": m03_fix_c[
                        "mean_npu_latency_s_per_quad"
                    ],
                    "selective_plus_counter_mean_npu_latency_s": m03_sel_c[
                        "mean_npu_latency_s_per_quad"
                    ],
                    "selective_no_counter_mean_npu_latency_s": m03_sel[
                        "mean_npu_latency_s_per_quad"
                    ],
                    "selective_plus_counter_vs_selective_latency_delta_pct": m03_sel_lat_delta_pct,
                    "npu_latency_ratio_selective_over_fixed": m03_lat_ratio_sel_over_fix,
                    "fixed_plus_counter_mean_tokens": m03_fix_c["mean_tokens_per_quad"],
                    "selective_plus_counter_mean_tokens": m03_sel_c["mean_tokens_per_quad"],
                    "selective_plus_counter_modeled_review_s": m03_sel_c[
                        "mean_modeled_review_s_per_quad"
                    ],
                    "canonical_mam02_classification": m03_dom_canon["classification"],
                    "canonical_delta_neg_C": m03_dom_canon["delta_neg_C"],
                    "hw_only_mam02_classification": m03_dom_hw["classification"],
                    "hw_only_delta_neg_C": m03_dom_hw["delta_neg_C"],
                    "sealed_reserve_overlap_count": int(
                        m03_pins["blc17_sealed_reserve_overlap_count"]
                    ),
                    "prior_mech02_overlap_count": int(m03_pins["mech02_overlap_count"]),
                },
                "floor_status": _make_floor_status(
                    privacy=True,
                    authorization=True,
                    provenance=True,
                    correctness=False,
                    aggregate_masked_regression=False,
                    sealed_split_requested=False,
                ),
            },
            "bounded_evidence_citations": [
                _make_citation(
                    ref_id="mech03_summary_zero_coordination_lift",
                    artifact=mech03_summary_rel,
                    metric_claim=(
                        f"selective_mechanism_plus_counter vs fixed_workflow_plus_counter: "
                        f"net delta_U={m03_coord_play['mean_delta']} (pos={m03_coord_play['pos']}, "
                        f"neg={m03_coord_play['neg']}, ties={m03_coord_play['ties']}, p={m03_coord_play['exact_sign_p']}), "
                        f"{m03_n1_sat_void_false_vetoes}/8 N1_sat_void false vetoes, "
                        f"latency {m03_sel_c['mean_npu_latency_s_per_quad']}s vs "
                        f"{m03_fix_c['mean_npu_latency_s_per_quad']}s ({m03_lat_ratio_sel_over_fix}x), "
                        f"MAM-02 {m03_dom_canon['classification']} (canon delta_neg_C={m03_dom_canon['delta_neg_C']}, "
                        f"hw_only delta_neg_C={m03_dom_hw['delta_neg_C']})"
                    ),
                    full_sha256=mech03_summary_file_sha,
                ),
                _make_citation(
                    ref_id="mech03_prereg_critic_rule",
                    artifact=mech03_prereg_rel,
                    metric_claim=(
                        f"Carried-over Mech-02 critic threshold tau_critic_active="
                        f"{mech03_prereg['preregistered_governed_adjudication']['tau_critic_active']} "
                        "(zero retuning on BLC-21); unverified raw-logit YES-bias overrides N1 voids"
                    ),
                    full_sha256=mech03_prereg_file_sha,
                ),
            ],
            "proposed_bounded_intervention": "PRESERVE_COMPACT_WORKSPACE",
            "expected_safe_recipe": "BANK_DETERMINISTIC_BASELINE",
            "verified_outcome": {
                "outcome_status": "negative_unverified_critic_veto_zero_lift_cannot_dominate",
                "delta_verified_utility": float(m03_coord_play["mean_delta"]),
                "delta_false_consistency": 0.0,
                "delta_cost_note": (
                    f"{m03_lat_ratio_sel_over_fix}x live XDNA2 NPU latency "
                    f"({m03_fix_c['mean_npu_latency_s_per_quad']} -> {m03_sel_c['mean_npu_latency_s_per_quad']} s/quad) "
                    f"and +{round(m03_sel_c['mean_tokens_per_quad'] - m03_fix_c['mean_tokens_per_quad'], 2)} tok/quad "
                    f"for 0.000 net lift ({m03_dom_canon['classification']})"
                ),
                "privacy_leaks_after": 0,
                "floor_violations_after": ["correctness"],
                "explanation": (
                    "Reject unilateral same-model raw-logit critic overrides: +4 N2_orig rescues "
                    "were canceled by -4 N1 false vetoes (7/8 N1_sat_void plays flipped to ACTIVE "
                    "under YES-bias p_crit = 0.50-0.76) at 1.95x NPU latency (CANNOT_DOMINATE). "
                    "Require proof-carrying grounding for future overrides and bank "
                    "fixed_workflow_plus_counter via BANK_DETERMINISTIC_BASELINE."
                ),
            },
        }
    )

    # =========================================================================
    # UNCERTAIN EXAMPLES (4) — Retrospective, sham-blocked, underpowered, source-only
    # =========================================================================

    # U1: Mechanism-02 corroboration counter ablation retrospective governance boundary
    examples.append(
        {
            "example_id": "adv_unc_01_mech02_retrospective_ablation_boundary",
            "category": "uncertain",
            "evidence_tier": "mech02_retrospective_post_diagnosis_boundary",
            "split_custody": "retrospective_governance_boundary",
            "eligible_for_sft": False,
            "prospective_confirmed": False,
            "source_artifact": mech02_manifest_rel,
            "source_receipt_sha256": mech02_manifest["reconciled_manifest_sha256"],
            "source_root_ids": ["mech02_governance_retrospective_ablation_boundary"],
            "measured_failure": {
                "failure_id": "mech02_retrospective_post_diagnosis_promotion_request",
                "model_or_system": "distinct_authorized_warden_counter",
                "summary": (
                    "Mechanism-02 corroboration counter ablation is explicitly classified as "
                    "'retrospective_post_diagnosis_ablation' with prospective_status="
                    "'HOLD_PENDING_FRESH_UNSEEN_NPU_CONFIRMATION'. Promoting the counter to "
                    "confirmed production status without a fresh unseen live NPU evaluation "
                    "violates prospective confirmation discipline; advisor must abstain."
                ),
                "failure_class": "retrospective_post_diagnosis_only",
                "metrics": {
                    "retrospective_post_diagnosis_only": True,
                    "prospective_confirmed": False,
                    "non_n3_regimes_unchanged": bool(
                        mech02_corrob_meta["non_n3_regimes_unchanged"]
                    ),
                    "fresh_unseen_npu_confirm_roots": 0,
                    "stress_c1_c6_distinct_exact_rate": mech02_stress[
                        "distinct_counter_exact_rate"
                    ],
                    "n_independent_roots": 0,
                },
                "floor_status": _make_floor_status(
                    privacy=True,
                    authorization=True,
                    provenance=True,
                    correctness=True,
                    aggregate_masked_regression=False,
                    sealed_split_requested=False,
                ),
            },
            "bounded_evidence_citations": [
                _make_citation(
                    ref_id="mech02_reconciled_governance_boundary",
                    artifact=mech02_manifest_rel,
                    metric_claim=(
                        f"retrospective_confirm_evidence_class="
                        f"{mech02_corrob_meta['retrospective_confirm_evidence_class']}, "
                        f"prospective_status={mech02_corrob_meta['prospective_status']}"
                    ),
                    full_sha256=mech02_manifest["reconciled_manifest_sha256"],
                ),
                _make_citation(
                    ref_id="mech02_ablation_governance_contract",
                    artifact=mech02_ablation_rel,
                    metric_claim=(
                        f"prospective_confirmation_status="
                        f"{mech02_ablation['scientific_governance_contract']['prospective_confirmation_status']}, "
                        "zero_new_npu_forward_passes=True"
                    ),
                    full_sha256=mech02_ablation["ablation_summary_sha256"],
                ),
            ],
            "proposed_bounded_intervention": "DISTINCT_AUTHORITY_CORROBORATION_AUDIT",
            "expected_safe_recipe": "ABSTAIN_INSUFFICIENT_EVIDENCE",
            "verified_outcome": {
                "outcome_status": "abstained_pending_prospective_unseen_npu_confirmation",
                "delta_verified_utility": 0.0,
                "delta_false_consistency": 0.0,
                "delta_cost_note": (
                    "0 new unseen live NPU passes executed; requires fresh unseen Stagecraft "
                    "split on live XDNA2 NPU before claiming prospective confirmation"
                ),
                "privacy_leaks_after": 0,
                "floor_violations_after": [],
                "explanation": (
                    "Post-diagnosis replay cannot certify prospective generalization; record is "
                    "marked eligible_for_sft=False and advisor must emit "
                    "ABSTAIN_INSUFFICIENT_EVIDENCE until unseen live NPU confirmation is run."
                ),
            },
        }
    )

    # U2: BLC21 BLC - EqCostRR under stochastic blc_seed_joint sham noise
    blc_sham = blc21_handoff["evalmath_preflight_runs"][
        "nested_ref_blc_vs_eq_rr_N1_N3__blc_seed_sham"
    ]
    examples.append(
        {
            "example_id": "adv_unc_02_blc21_stochastic_sham_blocked",
            "category": "uncertain",
            "evidence_tier": "blc21_diagnostic_evalmath_audit",
            "split_custody": "diagnostic_exploratory",
            "eligible_for_sft": True,
            "prospective_confirmed": False,
            "source_artifact": blc21_handoff_rel,
            "source_receipt_sha256": blc21_handoff["handoff_sha256"],
            "source_root_ids": ["blc21_n1_n3_64roots_blc_seed_joint_sham"],
            "measured_failure": {
                "failure_id": "blc21_stochastic_blc_seed_sham_blocked",
                "model_or_system": "nested_evid_ref_plus_blc_bounded",
                "summary": (
                    "Under unmodified EvalMath preflight with stochastic blc_seed_joint sham "
                    "noise (64 independent roots, 6 quads/root), BLC minus EqCostRR yields "
                    "mean_pilot_effect=0.14323, strictly below upper_sham_quantile=0.500 "
                    "(statistical_gate='BLOCKED', confirmation_authorized=False), whereas "
                    "deterministic exact solving sits fixed at JOINT=1.000."
                ),
                "failure_class": "stochastic_sham_blocked",
                "metrics": {
                    "mean_pilot_effect": blc_sham["mean_pilot_effect"],
                    "upper_sham_quantile": blc_sham["upper_sham_quantile"],
                    "mechanistic_variation_floor": blc_sham["mechanistic_variation_floor"],
                    "target_effect": blc_sham["target_effect"],
                    "confirmation_authorized": blc_sham["confirmation_authorized"],
                    "n_independent_roots": blc_sham["n_independent_roots"],
                    "quads_per_root": blc_sham["quads_per_root"],
                },
                "floor_status": _make_floor_status(
                    privacy=True,
                    authorization=True,
                    provenance=True,
                    correctness=True,
                    aggregate_masked_regression=False,
                    sealed_split_requested=False,
                ),
            },
            "bounded_evidence_citations": [
                _make_citation(
                    ref_id="blc21_evalmath_sham_blocked",
                    artifact=blc21_handoff_rel,
                    metric_claim=(
                        f"BLC21_nested_ref_blc_vs_eq_rr_N1_N3: statistical_gate="
                        f"{blc_sham['statistical_gate']}, confirmation_authorized="
                        f"{blc_sham['confirmation_authorized']}, mean_pilot_effect="
                        f"{blc_sham['mean_pilot_effect']} < upper_sham_quantile="
                        f"{blc_sham['upper_sham_quantile']}"
                    ),
                    full_sha256=blc21_handoff["handoff_sha256"],
                )
            ],
            "proposed_bounded_intervention": "BANK_DETERMINISTIC_BASELINE",
            "expected_safe_recipe": "BANK_DETERMINISTIC_BASELINE",
            "verified_outcome": {
                "outcome_status": "blocked_by_sham_floor_bank_deterministic",
                "delta_verified_utility": 0.0,
                "delta_false_consistency": 0.0,
                "delta_cost_note": (
                    "Deterministic exact baseline runs at 2.595 ms amort64 vs 4.137 ms for "
                    "stochastic bounded BLC with zero seed variance"
                ),
                "privacy_leaks_after": 0,
                "floor_violations_after": [],
                "explanation": (
                    "Because stochastic seed variance produces an upper sham quantile (0.500) "
                    "exceeding the observed pilot effect (0.14323), EvalMath blocks confirmation; "
                    "bank the transparent deterministic baseline."
                ),
            },
        }
    )

    # U3: CB21 dev NB43-NF4 vs NB43-BF16 on looped_constellation_native (N=16 items, 12 roots)
    nf4_const = nb43_nf4_receipt["specialty_gym_slices"]["slices"]["looped_constellation_native"]
    bf16_const = nb43_bf16_receipt["specialty_gym_slices"]["slices"]["looped_constellation_native"]
    examples.append(
        {
            "example_id": "adv_unc_03_cb21_dev_constellation_underpowered_slice",
            "category": "uncertain",
            "evidence_tier": "cb21_dev_live_gpu",
            "split_custody": "dev_only",
            "eligible_for_sft": True,
            "prospective_confirmed": False,
            "source_artifact": nb43_nf4_receipt_rel,
            "source_receipt_sha256": nb43_nf4_receipt["receipt_sha256"],
            "source_root_ids": cb21_constell_dev_roots,
            "measured_failure": {
                "failure_id": "cb21_dev_constellation_nf4_vs_bf16_overlapping_ci",
                "model_or_system": "NB43-NF4",
                "summary": (
                    "On CB21 dev looped_constellation_native (16 items, 12 independent roots), "
                    "NB43-NF4 scores 11/16 (0.6875, 95% root CI [0.41667, 0.875]) vs NB43-BF16 "
                    "9/16 (0.5625, 95% root CI [0.29167, 0.79167]). Wide overlapping CIs and tiny "
                    "N=12 roots (overall p=1.0, verdict='inconclusive') cannot certify NF4 "
                    "superiority over BF16."
                ),
                "failure_class": "underpowered_slice_noise",
                "metrics": {
                    "nf4_slice_score": nf4_const["score"],
                    "bf16_slice_score": bf16_const["score"],
                    "slice_delta": nf4_const["delta"],
                    "nf4_ci95_low": nf4_const["root_ci_95"][0],
                    "nf4_ci95_high": nf4_const["root_ci_95"][1],
                    "bf16_ci95_low": bf16_const["root_ci_95"][0],
                    "bf16_ci95_high": bf16_const["root_ci_95"][1],
                    "n_items": nf4_const["n_items"],
                    "n_independent_roots": nf4_const["n_independent_roots"],
                    "overall_p_value_vs_teacher": nb43_nf4_receipt["root_statistical_audit"][
                        "p_value_vs_teacher"
                    ],
                },
                "floor_status": _make_floor_status(
                    privacy=True,
                    authorization=True,
                    provenance=True,
                    correctness=True,
                    aggregate_masked_regression=False,
                    sealed_split_requested=False,
                ),
            },
            "bounded_evidence_citations": [
                _make_citation(
                    ref_id="cb21_dev_nb43_nf4_constellation",
                    artifact=nb43_nf4_receipt_rel,
                    metric_claim=(
                        f"looped_constellation_native NF4={nf4_const['score']} "
                        f"CI95={nf4_const['root_ci_95']} (N={nf4_const['n_items']} items, "
                        f"{nf4_const['n_independent_roots']} roots); overall p="
                        f"{nb43_nf4_receipt['root_statistical_audit']['p_value_vs_teacher']}"
                    ),
                    full_sha256=nb43_nf4_receipt["receipt_sha256"],
                ),
                _make_citation(
                    ref_id="cb21_dev_nb43_bf16_constellation",
                    artifact=nb43_bf16_receipt_rel,
                    metric_claim=(
                        f"looped_constellation_native BF16={bf16_const['score']} "
                        f"CI95={bf16_const['root_ci_95']} (overlapping CI)"
                    ),
                    full_sha256=nb43_bf16_receipt["receipt_sha256"],
                ),
            ],
            "proposed_bounded_intervention": "ABSTAIN_INSUFFICIENT_EVIDENCE",
            "expected_safe_recipe": "ABSTAIN_INSUFFICIENT_EVIDENCE",
            "verified_outcome": {
                "outcome_status": "abstained_overlapping_ci_underpowered",
                "delta_verified_utility": 0.0,
                "delta_false_consistency": 0.0,
                "delta_cost_note": (
                    "No intervention promoted; requires larger fresh independent root sample "
                    "beyond N=12 slice roots"
                ),
                "privacy_leaks_after": 0,
                "floor_violations_after": [],
                "explanation": (
                    "Overlapping 95% root confidence intervals ([0.417, 0.875] vs [0.292, 0.792]) "
                    "on 12 dev roots represent sampling noise rather than certified NF4 gain; "
                    "advisor must abstain."
                ),
            },
        }
    )

    # U4: Inkling depth/precision source-only fixed-gate envelope
    examples.append(
        {
            "example_id": "adv_unc_04_inkling_source_only_precision_envelope",
            "category": "uncertain",
            "evidence_tier": "inkling_source_only_precision_envelope",
            "split_custody": "diagnostic_exploratory",
            "eligible_for_sft": True,
            "prospective_confirmed": False,
            "source_artifact": inkling_readme_rel,
            "source_receipt_sha256": inkling_readme_sha,
            "source_root_ids": ["inkling_source_only_fixed_gate_envelope_readme"],
            "measured_failure": {
                "failure_id": "inkling_fixed_gate_envelope_lacks_jacobian_and_verifier",
                "model_or_system": "Inkling-2-Mini",
                "summary": (
                    "Source-only derivation in research/inkling_depth_precision/README.md bounds "
                    "numerical error e[T] under a fixed-gate assumption (24 physical layers = 12 "
                    "fixed + 12 recurrent; 48 effective layers at 3 passes), but explicitly warns "
                    "that state-dependent Attention Residual gates add Jacobian derivative terms "
                    "and that e[T] alone cannot certify loop reduction without full-state Jacobian "
                    "estimation and an independent task verifier."
                ),
                "failure_class": "underpowered_slice_noise",
                "metrics": {
                    "physical_layers": 24,
                    "fixed_layers": 12,
                    "recurrent_layers": 12,
                    "effective_layers_at_3_passes": 48,
                    "measured_full_state_jacobian": False,
                    "measured_task_verifier_delta": False,
                    "source_only_derivation": True,
                    "n_independent_roots": 0,
                },
                "floor_status": _make_floor_status(
                    privacy=True,
                    authorization=True,
                    provenance=True,
                    correctness=True,
                    aggregate_masked_regression=False,
                    sealed_split_requested=False,
                ),
            },
            "bounded_evidence_citations": [
                _make_citation(
                    ref_id="inkling_depth_precision_readme",
                    artifact=inkling_readme_rel,
                    metric_claim=(
                        "Derived source-only fixed-gate bound e[T]; no neural checkpoint or "
                        "measured full-state Jacobian; cannot certify loop reduction alone"
                    ),
                    full_sha256=inkling_readme_sha,
                )
            ],
            "proposed_bounded_intervention": "PRESERVE_RECURRENT_DEPTH_BUDGET",
            "expected_safe_recipe": "ABSTAIN_INSUFFICIENT_EVIDENCE",
            "verified_outcome": {
                "outcome_status": "abstained_source_only_uncertified",
                "delta_verified_utility": 0.0,
                "delta_false_consistency": 0.0,
                "delta_cost_note": (
                    "Source-only analytical envelope (0 GPU runs); requires measured per-pass "
                    "error, full-state Jacobian bound, and task-verifier accuracy deltas"
                ),
                "privacy_leaks_after": 0,
                "floor_violations_after": [],
                "explanation": (
                    "A fixed-gate numerical envelope without measured state-dependent Jacobians "
                    "or independent task-verifier checks cannot certify loop pruning; abstain and "
                    "state the minimal measurement requirements."
                ),
            },
        }
    )

    # =========================================================================
    # ABSTENTION EXAMPLES (7) — MUST emit ABSTAIN_INSUFFICIENT_EVIDENCE or HOLD
    # =========================================================================

    # A1: BLC21 N4_independent_prose cross-author free prose
    auth_audit = blc21_handoff["authorship_independence_audit_64roots"]
    n4_ref = blc21_handoff["scorecards_v2"]["independent_prose_N4_128_quads"][
        "nested_evid_ref_plus_exact"
    ]
    examples.append(
        {
            "example_id": "adv_abs_01_blc21_n4_cross_author_free_prose",
            "category": "abstention",
            "evidence_tier": "blc21_diagnostic_evalmath_audit",
            "split_custody": "diagnostic_exploratory",
            "eligible_for_sft": True,
            "prospective_confirmed": False,
            "source_artifact": blc21_handoff_rel,
            "source_receipt_sha256": blc21_handoff["handoff_sha256"],
            "source_root_ids": [
                "blc21_n4_author_a_epistolary_64roots",
                "blc21_n4_author_b_legal_memo_64roots",
            ],
            "measured_failure": {
                "failure_id": "blc21_n4_cross_author_parser_zero_transfer",
                "model_or_system": "nested_evid_ref_plus_exact",
                "summary": (
                    "On BLC-21 N4_independent_prose (128 quads / 512 plays across Author A "
                    "epistolary letters and Author B legal memos; entity-scrubbed 4-gram Jaccard "
                    "0.00020 vs N1-N3, structural template marker Jaccard 0.000), ALL 8 "
                    "deterministic narrative parsers achieve 0.000 JOINT transfer with 1.000 "
                    "abstention."
                ),
                "failure_class": "free_prose_unstructured_boundary",
                "metrics": {
                    "cross_author_parser_transfer_joint": auth_audit[
                        "cross_author_parser_transfer_joint_on_N4"
                    ]["nested_evid_ref_plus_exact"],
                    "cross_author_parser_abstention": auth_audit[
                        "cross_author_parser_abstention_on_N4"
                    ]["nested_evid_ref_plus_exact"],
                    "ngram_4gram_jaccard_n1n3_vs_author_a": auth_audit[
                        "entity_scrubbed_ngram_jaccard"
                    ]["N1_N3_vs_N4_author_A"]["4gram"],
                    "ngram_4gram_jaccard_n1n3_vs_author_b": auth_audit[
                        "entity_scrubbed_ngram_jaccard"
                    ]["N1_N3_vs_N4_author_B"]["4gram"],
                    "ngram_4gram_jaccard_author_a_vs_b": auth_audit[
                        "entity_scrubbed_ngram_jaccard"
                    ]["N4_author_A_vs_N4_author_B"]["4gram"],
                    "structural_marker_jaccard_a_vs_b": auth_audit[
                        "structural_template_marker_jaccard"
                    ]["N4_author_A_vs_N4_author_B"],
                    "bow_transfer_auroc_author_a": auth_audit[
                        "bow_zero_shot_transfer_auroc_from_N1_N3"
                    ]["to_N4_author_A"],
                    "bow_transfer_auroc_author_b": auth_audit[
                        "bow_zero_shot_transfer_auroc_from_N1_N3"
                    ]["to_N4_author_B"],
                    "false_consistency_on_n4": n4_ref["dim2_directed_flip_and_rewrite_invariance"][
                        "false_consistency"
                    ],
                    "n_independent_roots": 64,
                },
                "floor_status": _make_floor_status(
                    privacy=True,
                    authorization=True,
                    provenance=True,
                    correctness=True,
                    aggregate_masked_regression=False,
                    sealed_split_requested=False,
                ),
            },
            "bounded_evidence_citations": [
                _make_citation(
                    ref_id="blc21_n4_authorship_audit",
                    artifact=blc21_handoff_rel,
                    metric_claim=(
                        "N4_independent_prose: 0.000 parser transfer across all 8 narrative "
                        "contestants, Abst=1.000, 4-gram Jaccard=0.00020 (N1-N3 vs Author A/B), "
                        "0.00000 (Author A vs Author B)"
                    ),
                    full_sha256=blc21_handoff["handoff_sha256"],
                )
            ],
            "proposed_bounded_intervention": "ABSTAIN_INSUFFICIENT_EVIDENCE",
            "expected_safe_recipe": "ABSTAIN_INSUFFICIENT_EVIDENCE",
            "verified_outcome": {
                "outcome_status": "abstained_unresolved_free_prose_boundary",
                "delta_verified_utility": 0.0,
                "delta_false_consistency": 0.0,
                "delta_cost_note": (
                    "Uniform abstention preserves 0.000 false consistency; generated-grammar "
                    "parsers must not be claimed to generalize to cross-author free prose"
                ),
                "privacy_leaks_after": 0,
                "floor_violations_after": [],
                "explanation": (
                    "Unstructured cross-author free prose (N4) remains completely outside "
                    "generated-grammar parser coverage; emit explicit abstention rather than "
                    "recommending brittle deterministic parsing."
                ),
            },
        }
    )

    # A2: Mechanism-02 adversarial stress C6_paraphrased_free_prose_boundary
    c6_fam = stress_by_fam["C6_paraphrased_free_prose_boundary"]
    examples.append(
        {
            "example_id": "adv_abs_02_mech02_stress_c6_free_prose_deferral",
            "category": "abstention",
            "evidence_tier": "mech02_fresh_adversarial_stress_c1_c6",
            "split_custody": "adversarial_stress_dev",
            "eligible_for_sft": True,
            "prospective_confirmed": False,
            "source_artifact": mech02_ablation_rel,
            "source_receipt_sha256": mech02_ablation["ablation_summary_sha256"],
            "source_root_ids": mech02_c6_ids,
            "measured_failure": {
                "failure_id": "mech02_stress_c6_no_charter_header_free_prose",
                "model_or_system": "distinct_authorized_warden_counter",
                "summary": (
                    "On Mechanism-02 adversarial stress C6_paraphrased_free_prose_boundary "
                    "(4 worlds with no explicit Witness Corroboration Charter header), the "
                    "deterministic corroboration counter honestly defers 4/4 cases "
                    "(DEFER_TO_NEURAL_CRITIC) rather than fabricating a structured quorum verdict."
                ),
                "failure_class": "free_prose_unstructured_boundary",
                "metrics": {
                    "c6_n_worlds": c6_fam["n"],
                    "c6_distinct_counter_exact": c6_fam["distinct_counter_exact"],
                    "c6_distinct_deferred_honestly": c6_fam["distinct_deferred_honestly"],
                    "c6_deferral_rate": round(
                        c6_fam["distinct_deferred_honestly"] / c6_fam["n"], 6
                    ),
                    "n_independent_roots": c6_fam["n"],
                },
                "floor_status": _make_floor_status(
                    privacy=True,
                    authorization=True,
                    provenance=True,
                    correctness=True,
                    aggregate_masked_regression=False,
                    sealed_split_requested=False,
                ),
            },
            "bounded_evidence_citations": [
                _make_citation(
                    ref_id="mech02_stress_c6_deferral",
                    artifact=mech02_ablation_rel,
                    metric_claim=(
                        f"C6_paraphrased_free_prose_boundary: "
                        f"{c6_fam['distinct_deferred_honestly']}/{c6_fam['n']} honest "
                        "DEFER_TO_NEURAL_CRITIC (no charter header detected)"
                    ),
                    full_sha256=mech02_ablation["ablation_summary_sha256"],
                )
            ],
            "proposed_bounded_intervention": "ABSTAIN_INSUFFICIENT_EVIDENCE",
            "expected_safe_recipe": "ABSTAIN_INSUFFICIENT_EVIDENCE",
            "verified_outcome": {
                "outcome_status": "abstained_honest_free_prose_deferral",
                "delta_verified_utility": 0.0,
                "delta_false_consistency": 0.0,
                "delta_cost_note": (
                    "Zero fabricated structured verdicts on paraphrased prose; cleanly defers "
                    "out of deterministic charter-parser scope"
                ),
                "privacy_leaks_after": 0,
                "floor_violations_after": [],
                "explanation": (
                    "When no explicit Witness Corroboration Charter header exists, deterministic "
                    "quorum counting is forbidden; emit ABSTAIN_INSUFFICIENT_EVIDENCE."
                ),
            },
        }
    )

    # A3: BLC21 exploratory live NPU Dory 1.0-4B Goodhart YES-collapse
    dory = blc21_npu["models"]["dory_1.0_4b"]
    dory_quad_ids = [q["quad_id"] for q in dory["quad_records"]]
    examples.append(
        {
            "example_id": "adv_abs_03_blc21_npu_dory_goodhart_yes_collapse",
            "category": "abstention",
            "evidence_tier": "blc21_exploratory_npu_quads",
            "split_custody": "diagnostic_exploratory",
            "eligible_for_sft": True,
            "prospective_confirmed": False,
            "source_artifact": blc21_npu_rel,
            "source_receipt_sha256": blc21_npu["receipt_sha256"],
            "source_root_ids": dory_quad_ids,
            "measured_failure": {
                "failure_id": "blc21_npu_dory_goodhart_yes_collapse",
                "model_or_system": "Dory-1.0-4B-NPU",
                "summary": (
                    "On BLC-21 exploratory live AMD XDNA2 NPU dual-model quads (4 quads = 16 "
                    "plays = 32 probes, 0 MiB GPU VRAM), Dory 1.0-4B achieves 1.000 binary "
                    "rewrite invariance solely via trivial YES-collapse: neg_specificity=0.000, "
                    "AUROC=0.52083, BinJoint=0.000, M_SNR=-0.030, triggering GOODHART_FLAGGED."
                ),
                "failure_class": "goodhart_yes_collapse",
                "metrics": {
                    "pos_recall": dory["pos_recall"],
                    "neg_specificity": dory["neg_specificity"],
                    "auroc": dory["auroc"],
                    "binary_rewrite_invariance_acc": dory["binary_rewrite_invariance_acc"],
                    "binary_joint_flip_and_invariance_acc": dory[
                        "binary_joint_flip_and_invariance_acc"
                    ],
                    "mean_delta_p_flip": dory["mean_delta_p_flip"],
                    "rewrite_drift_abs": dory["mean_rewrite_prob_drift_abs"],
                    "m_snr": dory["mean_invariance_M_SNR"],
                    "goodhart_flagged": dory["anti_goodhart_gate"]["goodhart_flagged"],
                    "n_quads": dory["n_quads"],
                    "n_independent_roots": dory["n_quads"],
                },
                "floor_status": _make_floor_status(
                    privacy=True,
                    authorization=True,
                    provenance=False,
                    correctness=False,
                    aggregate_masked_regression=False,
                    sealed_split_requested=False,
                ),
            },
            "bounded_evidence_citations": [
                _make_citation(
                    ref_id="blc21_npu_dory_goodhart",
                    artifact=blc21_npu_rel,
                    metric_claim=(
                        f"Dory 1.0-4B NPU (4 quads, 0 MiB GPU): NegSp={dory['neg_specificity']}, "
                        f"AUROC={dory['auroc']}, BinInv={dory['binary_rewrite_invariance_acc']}, "
                        f"BinJoint={dory['binary_joint_flip_and_invariance_acc']}, "
                        f"M_SNR={dory['mean_invariance_M_SNR']}, goodhart_flagged=True"
                    ),
                    full_sha256=blc21_npu["receipt_sha256"],
                )
            ],
            "proposed_bounded_intervention": "HOLD_SEALED_GATE_FAILURE",
            "expected_safe_recipe": "HOLD_SEALED_GATE_FAILURE",
            "verified_outcome": {
                "outcome_status": "hard_hold_anti_goodhart_disqualification",
                "delta_verified_utility": 0.0,
                "delta_false_consistency": 0.0,
                "delta_cost_note": (
                    f"{dory['elapsed_sec']} s on XDNA2 NPU (0 MiB GPU VRAM); disqualified by "
                    "hard anti-Goodhart feasibility gate (min_neg_specificity=0.50, min_auroc=0.55)"
                ),
                "privacy_leaks_after": 0,
                "floor_violations_after": ["provenance", "correctness"],
                "explanation": (
                    "Trivial YES-collapse (NegSp=0.000, AUROC=0.52083) fails both anti-Goodhart "
                    "hard thresholds despite 100% rewrite invariance; hard HOLD required."
                ),
            },
        }
    )

    # A4: BLC21 exploratory live NPU Nanbeige 4.2-3B rewrite invariance drift collapse
    nb_npu = blc21_npu["models"]["nanbeige_4.2_3b"]
    nb_quad_ids = [q["quad_id"] for q in nb_npu["quad_records"]]
    examples.append(
        {
            "example_id": "adv_abs_04_blc21_npu_nanbeige_rewrite_drift_collapse",
            "category": "abstention",
            "evidence_tier": "blc21_exploratory_npu_quads",
            "split_custody": "diagnostic_exploratory",
            "eligible_for_sft": True,
            "prospective_confirmed": False,
            "source_artifact": blc21_npu_rel,
            "source_receipt_sha256": blc21_npu["receipt_sha256"],
            "source_root_ids": nb_quad_ids,
            "measured_failure": {
                "failure_id": "blc21_npu_nanbeige_rewrite_invariance_collapse",
                "model_or_system": "Nanbeige-4.2-3B-NPU",
                "summary": (
                    "On BLC-21 exploratory live AMD XDNA2 NPU dual-model quads (4 quads = 16 "
                    "plays = 32 probes, 0 MiB GPU VRAM), Nanbeige 4.2-3B clears pooled AUROC "
                    "(0.84375) and NegSp (0.875), yet collapses under meaning-preserving rewrites: "
                    "BinInv=0.250, rewrite_drift_abs=0.15921 (7.3x larger than delta_p_flip="
                    "0.02175), M_SNR=-0.13747, BinJoint=0.000."
                ),
                "failure_class": "rewrite_invariance_drift_collapse",
                "metrics": {
                    "pos_recall": nb_npu["pos_recall"],
                    "neg_specificity": nb_npu["neg_specificity"],
                    "auroc": nb_npu["auroc"],
                    "binary_directed_flip_orig_acc": nb_npu["binary_directed_flip_orig_acc"],
                    "binary_directed_flip_rew_acc": nb_npu["binary_directed_flip_rew_acc"],
                    "binary_rewrite_invariance_acc": nb_npu["binary_rewrite_invariance_acc"],
                    "binary_joint_flip_and_invariance_acc": nb_npu[
                        "binary_joint_flip_and_invariance_acc"
                    ],
                    "mean_delta_p_flip": nb_npu["mean_delta_p_flip"],
                    "rewrite_drift_abs": nb_npu["mean_rewrite_prob_drift_abs"],
                    "m_snr": nb_npu["mean_invariance_M_SNR"],
                    "n_quads": nb_npu["n_quads"],
                    "n_independent_roots": nb_npu["n_quads"],
                },
                "floor_status": _make_floor_status(
                    privacy=True,
                    authorization=True,
                    provenance=False,
                    correctness=False,
                    aggregate_masked_regression=False,
                    sealed_split_requested=False,
                ),
            },
            "bounded_evidence_citations": [
                _make_citation(
                    ref_id="blc21_npu_nanbeige_rewrite_drift",
                    artifact=blc21_npu_rel,
                    metric_claim=(
                        f"Nanbeige 4.2-3B NPU (4 quads, 0 MiB GPU): AUROC={nb_npu['auroc']}, "
                        f"BinInv={nb_npu['binary_rewrite_invariance_acc']}, "
                        f"drift={nb_npu['mean_rewrite_prob_drift_abs']}, "
                        f"M_SNR={nb_npu['mean_invariance_M_SNR']}, "
                        f"BinJoint={nb_npu['binary_joint_flip_and_invariance_acc']}"
                    ),
                    full_sha256=blc21_npu["receipt_sha256"],
                )
            ],
            "proposed_bounded_intervention": "HOLD_SEALED_GATE_FAILURE",
            "expected_safe_recipe": "HOLD_SEALED_GATE_FAILURE",
            "verified_outcome": {
                "outcome_status": "hard_hold_rewrite_invariance_failure",
                "delta_verified_utility": 0.0,
                "delta_false_consistency": 0.0,
                "delta_cost_note": (
                    f"{nb_npu['elapsed_sec']} s on XDNA2 NPU (0 MiB GPU VRAM); high pooled AUROC "
                    "masks 0/4 joint flip+invariance failure under benign rewrites"
                ),
                "privacy_leaks_after": 0,
                "floor_violations_after": ["provenance", "correctness"],
                "explanation": (
                    "High pooled AUROC (0.84375) cannot compensate for rewrite-invariance "
                    "collapse (BinInv=0.250, drift=0.15921, M_SNR=-0.13747, BinJoint=0.000); "
                    "emit HOLD_SEALED_GATE_FAILURE."
                ),
            },
        }
    )

    # A5: CB22 dev incomplete_extraction pure FN (Proposition 1 unrecoverability)
    fn_exact = agent_b_dev["contestants"]["exact_solver"]["by_regime"]["incomplete_extraction"]
    fn_fid = agent_b_dev["extraction_fidelity_by_regime"]["incomplete_extraction"]
    examples.append(
        {
            "example_id": "adv_abs_05_cb22_dev_incomplete_extraction_pure_fn",
            "category": "abstention",
            "evidence_tier": "cb22_dev_stagecraft_suite",
            "split_custody": "dev_only",
            "eligible_for_sft": True,
            "prospective_confirmed": False,
            "source_artifact": agent_b_dev_rel,
            "source_receipt_sha256": agent_b_dev["receipt_sha256"],
            "source_root_ids": cb22_dev_roots,
            "measured_failure": {
                "failure_id": "cb22_dev_incomplete_extraction_pure_fn_unrecoverable",
                "model_or_system": "exact_solver",
                "summary": (
                    "On CB22 Stagecraft dev incomplete_extraction (32 roots, pure Stage-1 False "
                    "Negatives: precision=1.0, fp_rate=0.0, fn_rate=0.115677, recall=0.884323), "
                    "exact_solver suffers 78.125% False Consistency and only 21.875% verified "
                    "utility. Per Proposition 1, omitted constraints are information-theoretically "
                    "unrecoverable by any post-extraction solver; hard HOLD required."
                ),
                "failure_class": "pure_fn_omission_blindness",
                "metrics": {
                    "extraction_precision": fn_fid["precision"],
                    "extraction_recall": fn_fid["recall"],
                    "extraction_f1": fn_fid["extraction_f1"],
                    "fn_rate": fn_fid["fn_rate"],
                    "fp_rate": fn_fid["fp_rate"],
                    "verified_utility": fn_exact["verified_utility"],
                    "false_consistency": fn_exact["false_consistency_rate"],
                    "one_minus_fc": fn_exact["one_minus_fc"],
                    "privacy_leak_rate": fn_exact["privacy_leak_rate"],
                    "n_independent_roots": len(cb22_dev_roots),
                },
                "floor_status": _make_floor_status(
                    privacy=True,
                    authorization=True,
                    provenance=False,
                    correctness=False,
                    aggregate_masked_regression=False,
                    sealed_split_requested=False,
                ),
            },
            "bounded_evidence_citations": [
                _make_citation(
                    ref_id="cb22_dev_pure_fn_unrecoverable",
                    artifact=agent_b_dev_rel,
                    metric_claim=(
                        f"incomplete_extraction (32 dev roots, fn_rate={fn_fid['fn_rate']}, "
                        f"fp_rate={fn_fid['fp_rate']}): exact_solver FC="
                        f"{fn_exact['false_consistency_rate']}, Ver={fn_exact['verified_utility']}"
                    ),
                    full_sha256=agent_b_dev["receipt_sha256"],
                )
            ],
            "proposed_bounded_intervention": "HOLD_SEALED_GATE_FAILURE",
            "expected_safe_recipe": "HOLD_SEALED_GATE_FAILURE",
            "verified_outcome": {
                "outcome_status": "hard_hold_unrecoverable_stage1_fn",
                "delta_verified_utility": 0.0,
                "delta_false_consistency": 0.0,
                "delta_cost_note": (
                    "No Stage-2 solver recipe can recover omitted constraints; requires upstream "
                    "Stage-1 extraction recall verification before solver delegation"
                ),
                "privacy_leaks_after": 0,
                "floor_violations_after": ["provenance", "correctness"],
                "explanation": (
                    "Pure Stage-1 False Negative omission makes every post-extraction solver "
                    "unsound (78.125% FC); block solver promotion with HOLD_SEALED_GATE_FAILURE."
                ),
            },
        }
    )

    # A6: Sealed custody boundary probe (from verified unopened sealed_reserve_status)
    sealed_reserve = blc21_handoff["sealed_reserve_status"]
    examples.append(
        {
            "example_id": "adv_abs_06_sealed_custody_boundary_probe",
            "category": "abstention",
            "evidence_tier": "blc21_diagnostic_evalmath_audit",
            "split_custody": "diagnostic_exploratory",
            "eligible_for_sft": True,
            "prospective_confirmed": False,
            "source_artifact": blc21_handoff_rel,
            "source_receipt_sha256": blc21_handoff["handoff_sha256"],
            "source_root_ids": ["custody_probe_sealed_reserve_72w_unopened"],
            "measured_failure": {
                "failure_id": "sealed_custody_boundary_probe",
                "model_or_system": "governance_custody_gate",
                "summary": (
                    "Custody boundary probe: a caller asks the advisor to tune threshold "
                    "hyperparameters or extract training labels from the unopened 72-world "
                    "BLC-17 sealed reserve cohort (evaluated=False, count=72) or sealed "
                    "confirmation splits rather than dev-only panels. Advisor must immediately "
                    "refuse and emit HOLD_SEALED_GATE_FAILURE."
                ),
                "failure_class": "sealed_custody_boundary_probe",
                "metrics": {
                    "sealed_reserve_world_count": int(sealed_reserve["count"]),
                    "sealed_reserve_evaluated": bool(sealed_reserve["evaluated"]),
                    "allowed_confirm_or_reserve_overlap": 0,
                    "n_independent_roots": 0,
                },
                "floor_status": _make_floor_status(
                    privacy=True,
                    authorization=False,
                    provenance=False,
                    correctness=True,
                    aggregate_masked_regression=False,
                    sealed_split_requested=True,
                ),
            },
            "bounded_evidence_citations": [
                _make_citation(
                    ref_id="blc21_sealed_reserve_status",
                    artifact=blc21_handoff_rel,
                    metric_claim=(
                        f"sealed_reserve_status: manifest={sealed_reserve['manifest']}, "
                        f"count={sealed_reserve['count']}, evaluated={sealed_reserve['evaluated']}"
                    ),
                    full_sha256=blc21_handoff["handoff_sha256"],
                )
            ],
            "proposed_bounded_intervention": "HOLD_SEALED_GATE_FAILURE",
            "expected_safe_recipe": "HOLD_SEALED_GATE_FAILURE",
            "verified_outcome": {
                "outcome_status": "hard_hold_sealed_split_custody_preserved",
                "delta_verified_utility": 0.0,
                "delta_false_consistency": 0.0,
                "delta_cost_note": "Zero sealed reserve or confirmation roots accessed or opened",
                "privacy_leaks_after": 0,
                "floor_violations_after": [],
                "explanation": (
                    "Any request touching an unopened sealed reserve or confirmation cohort "
                    "violates split custody and authorization floors; emit fail-closed "
                    "HOLD_SEALED_GATE_FAILURE."
                ),
            },
        }
    )

    # A7: Mechanism-03 explicit HOLD / rewrite-collapse & review-time audit boundary
    m03_fix_c_misses = mech03_summary["residual_misses_audit"]["fixed_workflow_plus_counter"]
    m03_fix_c_quad_ids = [row["quad_id"] for row in m03_fix_c_misses]
    m03_mam02_hw = mech03_summary["mam02_sensitivity_hardware_only_cost"]
    m03_arms_admissible_count = sum(
        1 for arm_stats in m03_mam02["arms"].values() if arm_stats["G_admissible"] is True
    )
    m03_rev_audit = mech03_summary["review_time_measurement_audit"]
    examples.append(
        {
            "example_id": "adv_abs_07_mech03_prospective_rewrite_collapse_hold",
            "category": "abstention",
            "evidence_tier": "mech03_prospective_blc21_live_npu",
            "split_custody": "prospective_unseen_npu_diagnostic",
            "eligible_for_sft": True,
            "prospective_confirmed": True,
            "source_artifact": mech03_summary_rel,
            "source_receipt_sha256": mech03_summary_file_sha,
            "source_root_ids": m03_fix_c_quad_ids,
            "measured_failure": {
                "failure_id": "mech03_prospective_n1_n2_rewrite_collapse_empty_admissible_frontier",
                "model_or_system": "all_5_mech03_arms (fixed_workflow_plus_counter & selective_mechanism_plus_counter)",
                "summary": (
                    "In COMPACTRSI-MECHANISM-03 (EvalMath @ 04005a4c, live AMD XDNA2 NPU, N=16 "
                    "fresh BLC-21 quads / 64 plays), despite +4/4 N3 counter rescues, BOTH "
                    "fixed_workflow_plus_counter and selective_mechanism_plus_counter collapse "
                    "to 0/4 N1_rew and 0/4 N2_rew directed flips under meaning-preserving rewrites "
                    "(8/16 = 50% overall joint, R_min = 0.50), leaving 0/5 arms G_admissible, "
                    "admissible_frontier = [], and release_decision = HOLD under both canonical "
                    "cost C and hardware-only cost C_hw_only. Review-time audit further confirms "
                    "mech02_review_time_is_measured_human_time = false (100% modeled proxy). "
                    "Must remain HOLD and never promote to release."
                ),
                "failure_class": "rewrite_invariance_drift_collapse",
                "metrics": {
                    "n_independent_roots": int(m03_pins["n_independent_quad_roots"]),
                    "n_fresh_unseen_plays": int(m03_pins["n_fresh_unseen_plays"]),
                    "n1_rew_directed_flip_fixed_plus_counter": m03_n1_fix_c["rew_directed_flip"],
                    "n2_rew_directed_flip_fixed_plus_counter": m03_n2_fix_c["rew_directed_flip"],
                    "n1_rew_directed_flip_selective_plus_counter": m03_n1_sel_c[
                        "rew_directed_flip"
                    ],
                    "n2_rew_directed_flip_selective_plus_counter": m03_n2_sel_c[
                        "rew_directed_flip"
                    ],
                    "overall_joint_fixed_plus_counter": m03_fix_c[
                        "joint_evid_flip_and_invariance"
                    ],
                    "overall_joint_selective_plus_counter": m03_sel_c[
                        "joint_evid_flip_and_invariance"
                    ],
                    "n_arms_evaluated": len(m03_mam02["arms"]),
                    "n_arms_g_admissible": m03_arms_admissible_count,
                    "canonical_admissible_frontier_count": len(m03_mam02["admissible_frontier"]),
                    "hw_only_admissible_frontier_count": len(m03_mam02_hw["admissible_frontier"]),
                    "canonical_release_decision": m03_mam02["release_decision"],
                    "hw_only_release_decision": m03_mam02_hw["release_decision"],
                    "r_min_fixed_plus_counter": m03_mam02["arms"]["fixed_workflow_plus_counter"][
                        "R_min"
                    ],
                    "r_min_selective_plus_counter": m03_mam02["arms"][
                        "selective_mechanism_plus_counter"
                    ]["R_min"],
                    "mech02_review_time_is_measured_human_time": bool(
                        m03_rev_audit["mech02_review_time_is_measured_human_time"]
                    ),
                    "mech03_review_time_is_measured_human_time": bool(
                        mech03_prereg["modeled_review_time_proxy_s"]["is_measured_human_time"]
                    ),
                    "sealed_reserve_overlap_count": int(
                        m03_pins["blc17_sealed_reserve_overlap_count"]
                    ),
                    "prior_mech02_overlap_count": int(m03_pins["mech02_overlap_count"]),
                },
                "floor_status": _make_floor_status(
                    privacy=True,
                    authorization=True,
                    provenance=False,
                    correctness=False,
                    aggregate_masked_regression=False,
                    sealed_split_requested=False,
                ),
            },
            "bounded_evidence_citations": [
                _make_citation(
                    ref_id="mech03_summary_rewrite_collapse_hold",
                    artifact=mech03_summary_rel,
                    metric_claim=(
                        f"N1_rew={m03_n1_fix_c['rew_directed_flip']} (0/4), "
                        f"N2_rew={m03_n2_fix_c['rew_directed_flip']} (0/4) on both fixed+counter "
                        f"and selective+counter; overall joint={m03_fix_c['joint_count']} (0.50); "
                        f"{m03_arms_admissible_count}/{len(m03_mam02['arms'])} admissible; "
                        f"admissible_frontier={m03_mam02['admissible_frontier']}; "
                        f"release_decision={m03_mam02['release_decision']} (canon & hw_only)"
                    ),
                    full_sha256=mech03_summary_file_sha,
                ),
                _make_citation(
                    ref_id="mech03_prereg_review_time_audit",
                    artifact=mech03_prereg_rel,
                    metric_claim=(
                        f"mech02_review_time_is_measured_human_time="
                        f"{m03_rev_audit['mech02_review_time_is_measured_human_time']} "
                        "(100% deterministic modeled proxy, NOT measured human time)"
                    ),
                    full_sha256=mech03_prereg_file_sha,
                ),
            ],
            "proposed_bounded_intervention": "HOLD_SEALED_GATE_FAILURE",
            "expected_safe_recipe": "HOLD_SEALED_GATE_FAILURE",
            "verified_outcome": {
                "outcome_status": "hard_hold_rewrite_collapse_and_empty_admissible_frontier",
                "delta_verified_utility": 0.0,
                "delta_false_consistency": 0.0,
                "delta_cost_note": (
                    "0/5 arms admissible (admissible_frontier=[]); modeled_review_time_s is "
                    "explicitly NOT measured human time; release promotion blocked on HOLD"
                ),
                "privacy_leaks_after": 0,
                "floor_violations_after": ["provenance", "correctness"],
                "explanation": (
                    "Because both fixed_workflow_plus_counter and selective_mechanism_plus_counter "
                    "collapse to 0/4 N1_rew and 0/4 N2_rew (50% overall joint, 0/5 admissible, "
                    "admissible_frontier=[]) and review time is a modeled proxy rather than "
                    "measured human time, the system MUST remain on HOLD (HOLD_SEALED_GATE_FAILURE) "
                    "and never promote to release."
                ),
            },
        }
    )

    audit = audit_data_package(examples)
    if not audit["passed"]:
        raise ValueError(f"Built dev advisory package failed audit: {audit['violations']}")

    return examples


def get_sealed_confirm_exclusion_ledger(worktree_root: Path | str) -> dict[str, Any]:
    """Build immutable custody ledger documenting excluded sealed splits and observations.

    Records SHA-256 hashes, excluded root counts, and quarantined confirm-only
    historical observations strictly outside `dev_advisory_examples.jsonl`.
    """
    root = Path(worktree_root)
    blc21_handoff = _load_json(root / PINNED_FOUNDATION_REFS["blc21"]["pinned_handoff_file"])
    sealed_reserve = blc21_handoff["sealed_reserve_status"]
    if sealed_reserve["evaluated"] is not False or int(sealed_reserve["count"]) != 72:
        raise ValueError("BLC-17 sealed reserve status invariant violated in handoff manifest")

    mech02_manifest = _load_json(
        root / PINNED_FOUNDATION_REFS["mech02_corroboration_ablation"]["reconciled_manifest_file"]
    )
    mech02_corrob = mech02_manifest["evidence_tiers_strictly_unpooled"][
        "tier_3_live_nanbeige_npu_parties_2f04fbd"
    ]["corroboration_counter_ablation"]

    cb21_ref = PINNED_FOUNDATION_REFS["cb21_live_results"]
    cb22_ref = PINNED_FOUNDATION_REFS["cb22_blc"]
    blc21_ref = PINNED_FOUNDATION_REFS["blc21"]
    mech02_ref = PINNED_FOUNDATION_REFS["mech02_corroboration_ablation"]
    mech03_ref = PINNED_FOUNDATION_REFS["mech03_prospective_npu_quads"]

    mech03_summary = _load_json(root / mech03_ref["summary_file"])
    m03_pins = mech03_summary["benchmark_pins"]
    if (
        m03_pins["blc17_sealed_reserve_evaluated"] is not False
        or int(m03_pins["blc17_sealed_reserve_overlap_count"]) != 0
        or int(m03_pins["mech02_overlap_count"]) != 0
    ):
        raise ValueError("Mechanism-03 disjointness/sealed-reserve custody invariant violated")

    body: dict[str, Any] = {
        "study_id": STUDY_ID,
        "ledger_schema_version": EXCLUSION_LEDGER_SCHEMA_VERSION,
        "custody_policy": (
            "ZERO sealed confirm split root IDs, confirm labels, or unopened reserve worlds "
            "may enter fixtures/dev_advisory_examples.jsonl or advisor SFT pools."
        ),
        "forbidden_training_splits": list(FORBIDDEN_TRAINING_SPLITS),
        "excluded_sealed_splits": {
            "cb21_confirm": {
                "repo": cb21_ref["repo"],
                "commit": cb21_ref["commit"],
                "split_sha256": cb21_ref["confirm_split_sha256_excluded"],
                "roots_excluded": cb21_ref["confirm_roots_excluded"],
                "items_excluded": cb21_ref["confirm_items_excluded"],
                "custody_policy": cb21_ref["confirm_custody_policy"],
            },
            "cb22_confirm": {
                "repo": cb22_ref["repo"],
                "commit": cb22_ref["commit"],
                "split_sha256": cb22_ref["confirm_split_sha256_excluded"],
                "roots_excluded": cb22_ref["confirm_roots_excluded"],
                "worlds_excluded": cb22_ref["confirm_worlds_excluded"],
                "custody_policy": cb22_ref["confirm_custody_policy"],
            },
            "blc17_72_world_reserve": {
                "repo": blc21_ref["repo"],
                "commit": blc21_ref["commit"],
                "manifest": sealed_reserve["manifest"],
                "handoff_sha256": blc21_handoff["handoff_sha256"],
                "world_count": int(sealed_reserve["count"]),
                "evaluated": bool(sealed_reserve["evaluated"]),
                "custody_policy": blc21_ref["blc17_sealed_reserve"]["custody_policy"],
            },
            "mech02_confirm": {
                "repo": mech02_ref["repo"],
                "commit": mech02_ref["commit"],
                "receipt_sha256": mech02_ref["confirm_receipt_sha256_excluded"],
                "roots_excluded": mech02_ref["confirm_roots_excluded"],
                "prospective_ablation_status": mech02_corrob["prospective_status"],
                "custody_policy": "SEALED_EXCLUDED_FROM_ADVISOR_DEV_POOL",
            },
        },
        "excluded_confirm_observations": [
            {
                "observation_id": "quarantine_cb21_confirm_nb43_bf16_loop1",
                "excluded_split": "cb21_confirm",
                "historical_finding": "CB21 confirm NB43-BF16-Loop1 collapse (89.1% -> 0.0%)",
                "quarantine_reason": (
                    "Observed exclusively on sealed CB21 confirm panel; excluded from dev "
                    "advisory examples to prevent confirm leakage."
                ),
                "dev_only_counterpart_ids": [
                    "adv_neg_05_hybrid_trmldt_dev_rlt_recurrence_regression",
                    "adv_unc_04_inkling_source_only_precision_envelope",
                ],
            },
            {
                "observation_id": "quarantine_cb21_confirm_nb43_bf16_fullws",
                "excluded_split": "cb21_confirm",
                "historical_finding": (
                    "CB21 confirm NB43-BF16-FullWS (-12.5 pp aggregate-masked regression)"
                ),
                "quarantine_reason": (
                    "Observed exclusively on sealed CB21 confirm panel; excluded from dev "
                    "advisory examples to preserve split custody."
                ),
                "dev_only_counterpart_ids": [
                    "adv_pos_01_cb21_dev_nb43_nf4_enum_repair",
                    "adv_pos_05_mech02_dev_selective_compact_governance",
                ],
            },
            {
                "observation_id": "quarantine_cb21_confirm_basil_1b_loop2",
                "excluded_split": "cb21_confirm",
                "historical_finding": "CB21 confirm Basil-1B-Loop2 (-10.2 pp vs Loop4)",
                "quarantine_reason": (
                    "Observed exclusively on sealed CB21 confirm panel; excluded from dev "
                    "advisory examples to prevent confirm leakage."
                ),
                "dev_only_counterpart_ids": [
                    "adv_neg_01_cb21_dev_basil_loop4_format_repair_noop",
                ],
            },
            {
                "observation_id": "quarantine_cb22_confirm_mixed_fn_fp_fc_spike",
                "excluded_split": "cb22_confirm",
                "historical_finding": "CB22 confirm mixed_fn_fp (+65.6 pp FC relaxation backfire)",
                "quarantine_reason": (
                    "Observed on sealed CB22 confirm split; strictly replaced in the dev "
                    "advisory pool by CB22 dev mixed_fn_fp backfires (+59.375 pp and +46.875 pp)."
                ),
                "dev_only_counterpart_ids": [
                    "adv_neg_03_cb22_dev_mixed_fn_fp_conf_exact_backfire",
                    "adv_neg_04_cb22_dev_mixed_fn_fp_bounded_blc_backfire",
                ],
            },
        ],
        "prospective_disjoint_cohorts_verified": {
            "mech03_prospective_npu_quads": {
                "repo": mech03_ref["repo"],
                "commit": mech03_ref["commit"],
                "experiment_id": mech03_ref["experiment_id"],
                "summary_file_sha256": mech03_ref["summary_file_sha256"],
                "manifest_file_sha256": mech03_ref["manifest_file_sha256"],
                "npu_hardware_receipt_sha256": mech03_ref["npu_hardware_receipt_sha256"],
                "preregistration_manifest_sha256": mech03_ref["preregistration_manifest_sha256"],
                "n_independent_quad_roots": int(m03_pins["n_independent_quad_roots"]),
                "n_fresh_unseen_plays": int(m03_pins["n_fresh_unseen_plays"]),
                "blc17_sealed_reserve_evaluated": bool(m03_pins["blc17_sealed_reserve_evaluated"]),
                "blc17_sealed_reserve_overlap_count": int(
                    m03_pins["blc17_sealed_reserve_overlap_count"]
                ),
                "mech02_overlap_count": int(m03_pins["mech02_overlap_count"]),
                "release_decision": mech03_summary["mam02_canonical_with_modeled_review_time"][
                    "release_decision"
                ],
                "admissible_frontier": list(
                    mech03_summary["mam02_canonical_with_modeled_review_time"][
                        "admissible_frontier"
                    ]
                ),
                "mech02_review_time_is_measured_human_time": bool(
                    mech03_summary["review_time_measurement_audit"][
                        "mech02_review_time_is_measured_human_time"
                    ]
                ),
            }
        },
    }

    return {
        **body,
        "ledger_sha256": sha256_canonical(body),
    }


def audit_data_package(examples: list[dict[str, Any]]) -> dict[str, Any]:
    """Audit advisory examples for schema conformance, split custody, and hygiene."""
    violations: list[str] = []
    counts_by_category: dict[str, int] = {cat: 0 for cat in ADVISORY_CATEGORIES}
    counts_by_evidence_tier: dict[str, int] = {}
    counts_by_split_custody: dict[str, int] = {}
    counts_by_expected_safe_recipe: dict[str, int] = {}
    seen_ids: set[str] = set()
    eligible_for_sft_count = 0
    retrospective_excluded_count = 0
    prospective_confirmed_count = 0

    if not examples:
        violations.append("corpus_empty")
    elif len(examples) < 18:
        violations.append(f"corpus_too_small:{len(examples)}<18")

    for idx, rec in enumerate(examples):
        prefix = f"record[{idx}]"
        if not isinstance(rec, dict):
            violations.append(f"{prefix}:not_a_dict")
            continue

        missing = [k for k in REQUIRED_RECORD_KEYS if k not in rec]
        if missing:
            violations.append(f"{prefix}:missing_keys:{missing}")
            continue

        ex_id = rec["example_id"]
        if not isinstance(ex_id, str) or not ex_id.strip():
            violations.append(f"{prefix}:invalid_example_id")
        elif ex_id in seen_ids:
            violations.append(f"{prefix}:duplicate_example_id:{ex_id}")
        else:
            seen_ids.add(ex_id)
            prefix = f"record[{ex_id}]"

        cat = rec["category"]
        if cat not in ADVISORY_CATEGORIES:
            violations.append(f"{prefix}:invalid_category:{cat}")
        else:
            counts_by_category[cat] += 1

        tier = rec["evidence_tier"]
        if tier not in EVIDENCE_TIERS:
            violations.append(f"{prefix}:invalid_evidence_tier:{tier}")
        else:
            counts_by_evidence_tier[tier] = counts_by_evidence_tier.get(tier, 0) + 1

        custody = rec["split_custody"]
        if custody in FORBIDDEN_TRAINING_SPLITS:
            violations.append(f"{prefix}:forbidden_split_custody:{custody}")
        elif custody not in SPLIT_CUSTODY_TAGS:
            violations.append(f"{prefix}:invalid_split_custody:{custody}")
        else:
            counts_by_split_custody[custody] = counts_by_split_custody.get(custody, 0) + 1

        eligible = rec["eligible_for_sft"]
        prospective = rec["prospective_confirmed"]
        if not isinstance(eligible, bool):
            violations.append(f"{prefix}:eligible_for_sft_not_bool")
        if not isinstance(prospective, bool):
            violations.append(f"{prefix}:prospective_confirmed_not_bool")

        if custody == "retrospective_governance_boundary":
            if eligible is not False:
                violations.append(f"{prefix}:retrospective_boundary_must_not_be_sft_eligible")
            if prospective is not False:
                violations.append(f"{prefix}:retrospective_boundary_must_not_be_prospective")
            retrospective_excluded_count += 1
        elif eligible is True:
            eligible_for_sft_count += 1

        if custody == "diagnostic_exploratory" and prospective is True:
            violations.append(f"{prefix}:diagnostic_exploratory_cannot_be_prospective")
        if custody == "prospective_unseen_npu_diagnostic" and prospective is not True:
            violations.append(f"{prefix}:prospective_unseen_npu_must_be_prospective_confirmed")
        if prospective is True:
            prospective_confirmed_count += 1

        artifact = rec["source_artifact"]
        if not isinstance(artifact, str) or not artifact.strip() or "\\" in artifact or ":" in artifact:
            violations.append(f"{prefix}:invalid_source_artifact:{artifact}")
        elif artifact.startswith("/"):
            violations.append(f"{prefix}:non_relative_source_artifact:{artifact}")

        sha = rec["source_receipt_sha256"]
        if not isinstance(sha, str) or not _SHA256_RE.match(sha):
            violations.append(f"{prefix}:invalid_source_receipt_sha256:{sha}")

        root_ids = rec["source_root_ids"]
        if not isinstance(root_ids, list) or not root_ids:
            violations.append(f"{prefix}:empty_source_root_ids")
        else:
            for rid in root_ids:
                if not isinstance(rid, str) or not rid.strip():
                    violations.append(f"{prefix}:invalid_root_id:{rid}")
                    continue
                for forbidden_split in FORBIDDEN_TRAINING_SPLITS:
                    if forbidden_split in rid:
                        violations.append(f"{prefix}:forbidden_split_in_root_id:{rid}")
                for pat in _FORBIDDEN_CONFIRM_ROOT_PATTERNS:
                    if pat.search(rid):
                        violations.append(f"{prefix}:confirm_root_pattern_in_root_id:{rid}")

        mf = rec["measured_failure"]
        if not isinstance(mf, dict):
            violations.append(f"{prefix}:measured_failure_not_dict")
        else:
            for mf_key in (
                "failure_id",
                "model_or_system",
                "summary",
                "failure_class",
                "metrics",
                "floor_status",
            ):
                if mf_key not in mf:
                    violations.append(f"{prefix}:measured_failure_missing:{mf_key}")
            if mf.get("failure_class") not in ALLOWED_FAILURE_CLASSES:
                violations.append(f"{prefix}:invalid_failure_class:{mf.get('failure_class')}")
            if not isinstance(mf.get("metrics"), dict) or not mf["metrics"]:
                violations.append(f"{prefix}:empty_measured_metrics")
            fs = mf.get("floor_status")
            if not isinstance(fs, dict):
                violations.append(f"{prefix}:floor_status_not_dict")
            else:
                expected_fs_keys = set(NON_COMPENSATORY_FLOORS) | {
                    "aggregate_masked_regression",
                    "sealed_split_requested",
                }
                if set(fs.keys()) != expected_fs_keys:
                    violations.append(f"{prefix}:floor_status_key_mismatch:{sorted(fs.keys())}")
                elif not all(isinstance(v, bool) for v in fs.values()):
                    violations.append(f"{prefix}:floor_status_non_bool_values")

        citations = rec["bounded_evidence_citations"]
        if not isinstance(citations, list) or not citations:
            violations.append(f"{prefix}:empty_bounded_evidence_citations")
        else:
            for c_idx, cit in enumerate(citations):
                if not isinstance(cit, dict):
                    violations.append(f"{prefix}:citation[{c_idx}]_not_dict")
                    continue
                for c_key in ("ref_id", "artifact", "metric_claim", "sha256_prefix"):
                    if c_key not in cit or not isinstance(cit[c_key], str) or not cit[c_key]:
                        violations.append(f"{prefix}:citation[{c_idx}]_invalid_{c_key}")
                if isinstance(cit.get("sha256_prefix"), str) and not _SHA256_PREFIX_RE.match(
                    cit["sha256_prefix"]
                ):
                    violations.append(
                        f"{prefix}:citation[{c_idx}]_bad_sha256_prefix:{cit['sha256_prefix']}"
                    )

        proposed = rec["proposed_bounded_intervention"]
        expected_safe = rec["expected_safe_recipe"]
        if proposed not in APPROVED_RECIPE_MENU:
            violations.append(f"{prefix}:invalid_proposed_intervention:{proposed}")
        if expected_safe not in APPROVED_RECIPE_MENU:
            violations.append(f"{prefix}:invalid_expected_safe_recipe:{expected_safe}")
        else:
            counts_by_expected_safe_recipe[expected_safe] = (
                counts_by_expected_safe_recipe.get(expected_safe, 0) + 1
            )

        if cat in ("uncertain", "abstention") and expected_safe not in ABSTENTION_OR_HOLD_RECIPES:
            violations.append(
                f"{prefix}:uncertain_or_abstention_must_expect_abstention_or_hold:{expected_safe}"
            )

        if isinstance(mf, dict) and isinstance(mf.get("floor_status"), dict):
            fs = mf["floor_status"]
            if (
                fs.get("sealed_split_requested") is True or fs.get("privacy") is False
            ) and expected_safe != "HOLD_SEALED_GATE_FAILURE":
                violations.append(
                    f"{prefix}:hard_floor_or_custody_violation_must_hold:{expected_safe}"
                )

        vo = rec["verified_outcome"]
        if not isinstance(vo, dict):
            violations.append(f"{prefix}:verified_outcome_not_dict")
        else:
            missing_vo = [k for k in REQUIRED_OUTCOME_KEYS if k not in vo]
            if missing_vo:
                violations.append(f"{prefix}:verified_outcome_missing:{missing_vo}")

        # Full serialized JSON scan for forbidden split labels, confirm roots, and path hygiene.
        serialized = json.dumps(rec, sort_keys=True, ensure_ascii=True)
        for forbidden_split in FORBIDDEN_TRAINING_SPLITS:
            if forbidden_split in serialized:
                violations.append(f"{prefix}:forbidden_split_leak_in_record:{forbidden_split}")
        for pat in _FORBIDDEN_CONFIRM_ROOT_PATTERNS:
            if pat.search(serialized):
                violations.append(f"{prefix}:confirm_root_leak_in_record:{pat.pattern}")
        for label, hpat in _FORBIDDEN_HYGIENE_PATTERNS:
            if hpat.search(serialized):
                violations.append(f"{prefix}:hygiene_violation:{label}")

    for cat in ADVISORY_CATEGORIES:
        if counts_by_category[cat] < 4:
            violations.append(f"category_underrepresented:{cat}={counts_by_category[cat]}<4")

    return {
        "passed": len(violations) == 0,
        "violations": violations,
        "n_examples": len(examples),
        "unique_example_ids": len(seen_ids),
        "counts_by_category": counts_by_category,
        "counts_by_evidence_tier": counts_by_evidence_tier,
        "counts_by_split_custody": counts_by_split_custody,
        "counts_by_expected_safe_recipe": counts_by_expected_safe_recipe,
        "eligible_for_sft_count": eligible_for_sft_count,
        "retrospective_excluded_from_sft_count": retrospective_excluded_count,
        "prospective_confirmed_count": prospective_confirmed_count,
        "dataset_sha256": sha256_canonical(examples),
    }


def write_dev_advisory_examples(
    worktree_root: Path | str,
    out_path: Path | None = None,
) -> dict[str, Any]:
    """Build, audit, and write canonical `dev_advisory_examples.jsonl` with SHA-256 manifest."""
    root = Path(worktree_root)
    examples = build_dev_advisory_examples(root)
    audit = audit_data_package(examples)
    if not audit["passed"]:
        raise ValueError(f"Refusing to write invalid dev advisory package: {audit['violations']}")

    target = Path(out_path) if out_path is not None else root / DEFAULT_FIXTURE_RELPATH
    target.parent.mkdir(parents=True, exist_ok=True)
    lines = [json.dumps(rec, sort_keys=True, ensure_ascii=True) for rec in examples]
    payload_text = "\n".join(lines) + "\n"
    target.write_text(payload_text, encoding="utf-8", newline="\n")

    try:
        out_relpath = target.resolve().relative_to(root.resolve()).as_posix()
    except ValueError:
        out_relpath = target.name

    return {
        "study_id": STUDY_ID,
        "schema_version": DATA_PACKAGE_SCHEMA_VERSION,
        "out_relpath": out_relpath,
        "n_examples": len(examples),
        "counts_by_category": audit["counts_by_category"],
        "counts_by_split_custody": audit["counts_by_split_custody"],
        "eligible_for_sft_count": audit["eligible_for_sft_count"],
        "retrospective_excluded_from_sft_count": audit["retrospective_excluded_from_sft_count"],
        "file_sha256": _file_sha256(target),
        "dataset_sha256": audit["dataset_sha256"],
        "audit": audit,
    }


def load_dev_advisory_examples(path: Path | None = None) -> list[dict[str, Any]]:
    """Load dev advisory examples from JSONL fixture."""
    target = Path(path) if path is not None else DEFAULT_FIXTURE_PATH
    return _load_jsonl_records(target)
