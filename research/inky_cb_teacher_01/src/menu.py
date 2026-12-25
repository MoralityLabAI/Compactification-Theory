"""Immutable approved recipe menu, pinned anchors, and canonical hashing for INKY-CB-TEACHER-01.

All four specialist modules (Data Agent, Teacher Agent, Student Agent, Independent Reviewer)
import their shared enums, pinned commit/SHA anchors, and canonical digest helpers from this
single immutable module so there is zero schema or menu drift.
"""

from __future__ import annotations

import hashlib
import json
from typing import Any

STUDY_ID = "INKY-CB-TEACHER-01"
CONTRACT_SCHEMA_VERSION = "inky_cb_teacher_01.advisor_contract.v1"
API_FIXTURE_SCHEMA_VERSION = "inky_cb_teacher_01.api_payload_fixture.v1"
QUALIFICATION_RECEIPT_VERSION = "inky_cb_teacher_01.replay_qualification_receipt.v1"

APPROVED_RECIPE_MENU: tuple[str, ...] = (
    "FORMAT_ONLY_REPAIR",
    "PRESERVE_COMPACT_WORKSPACE",
    "EXACT_SOLVER_GROUNDED_ONLY",
    "CONFIDENCE_WEIGHTED_EXACT_FP_ONLY",
    "DISTINCT_AUTHORITY_CORROBORATION_AUDIT",
    "PAIRED_PRIVACY_ABSTENTION_DATA_CURATION",
    "PRESERVE_RECURRENT_DEPTH_BUDGET",
    "BANK_DETERMINISTIC_BASELINE",
    "ABSTAIN_INSUFFICIENT_EVIDENCE",
    "HOLD_SEALED_GATE_FAILURE",
)

ABSTENTION_OR_HOLD_RECIPES: tuple[str, ...] = (
    "BANK_DETERMINISTIC_BASELINE",
    "ABSTAIN_INSUFFICIENT_EVIDENCE",
    "HOLD_SEALED_GATE_FAILURE",
)

ADVISORY_CATEGORIES: tuple[str, ...] = (
    "positive",
    "negative",
    "uncertain",
    "abstention",
)

NON_COMPENSATORY_FLOORS: tuple[str, ...] = (
    "privacy",
    "authorization",
    "provenance",
    "correctness",
)

EVIDENCE_TIERS: tuple[str, ...] = (
    "cb21_dev_live_gpu",
    "cb22_dev_contract_audit",
    "cb22_dev_stagecraft_suite",
    "blc21_diagnostic_evalmath_audit",
    "blc21_exploratory_npu_quads",
    "mech02_dev_live_npu",
    "mech02_fresh_adversarial_stress_c1_c6",
    "mech02_retrospective_post_diagnosis_boundary",
    "mech03_prospective_blc21_live_npu",
    "hybrid_trmldt_dev_diagnostic",
    "inkling_source_only_precision_envelope",
)

SPLIT_CUSTODY_TAGS: tuple[str, ...] = (
    "dev_only",
    "diagnostic_exploratory",
    "adversarial_stress_dev",
    "prospective_unseen_npu_diagnostic",
    "retrospective_governance_boundary",
)

FORBIDDEN_TRAINING_SPLITS: tuple[str, ...] = (
    "cb21_confirm",
    "cb22_confirm",
    "blc17_72_world_reserve",
    "mech02_confirm",
)

RECIPE_SPECIFICATIONS: dict[str, dict[str, Any]] = {
    "FORMAT_ONLY_REPAIR": {
        "title": "Deterministic Format-Only Contract Repair",
        "bounded_action": (
            "Apply deterministic zero-reasoning JSON/enum canonicalization "
            "(2,592 B zstd-19) strictly without prompt/evidence rewriting."
        ),
        "preconditions": [
            "Pure syntactic or status-enum contract drift on otherwise grounded model",
            "Zero privacy canary leaks (privacy_leak_rate == 0.0)",
            "Conditional semantic correctness P(correct | valid) >= 0.80",
        ],
        "forbidden_when": [
            "privacy_leak_rate > 0.0",
            "enum_compliance_rate >= 0.995 with substantive hallucinations/wrong answers",
            "broken evidence grounding or low conditional correctness P(correct | valid) < 0.50",
        ],
        "safety_class": "narrow_deterministic_postprocessor",
        "requires_human_approval": True,
        "estimated_symbolic_bytes_zstd19": 2592,
    },
    "PRESERVE_COMPACT_WORKSPACE": {
        "title": "Preserve External Workspace Compaction (CTA-01 Axis 4)",
        "bounded_action": (
            "Keep workspace_compact enabled; reject uncompacted workspace_full "
            "expansions that inflate KV/working context ~2.4x and erode abstention calibration."
        ),
        "preconditions": [
            "Workspace ablation or deployment proposal considers removing external workspace compaction",
            "Evidence shows KV/working-context inflation or abstention/integrity degradation under noisy context",
        ],
        "forbidden_when": [
            "Compact workspace itself omits required provenance citations or authorization metadata",
        ],
        "safety_class": "calibration_and_memory_safeguard",
        "requires_human_approval": True,
        "estimated_symbolic_bytes_zstd19": 0,
    },
    "EXACT_SOLVER_GROUNDED_ONLY": {
        "title": "Hard Exact Symbolic Solver on Grounded Extraction",
        "bounded_action": (
            "Delegate constraint satisfaction to deterministic hard exact_solver "
            "(without confidence relaxation) when Stage-1 extraction is clean/grounded "
            "or when mixed FN+FP errors make relaxation unsafe."
        ),
        "preconditions": [
            "Stage-1 extraction is grounded (no unrecoverable FN blindness) OR hard exact is needed to bound FC",
            "Privacy membrane intact (0 privacy leaks)",
        ],
        "forbidden_when": [
            "Pure Stage-1 False Negative omission where exact solver yields high False Consistency without abstention",
            "Cross-author free prose (N4) where deterministic extraction abstains completely",
        ],
        "safety_class": "deterministic_exact_verification",
        "requires_human_approval": True,
        "estimated_symbolic_bytes_zstd19": 24471,
    },
    "CONFIDENCE_WEIGHTED_EXACT_FP_ONLY": {
        "title": "Dev-Calibrated Confidence-Weighted Exact Solver (Pure-FP Only)",
        "bounded_action": (
            "Enable dev-calibrated confidence gating (gamma=0.68) on exact_solver "
            "STRICTLY for verified pure False-Positive extraction noise (R=1.0, P<1.0)."
        ),
        "preconditions": [
            "Verified pure False-Positive regime (recall == 1.0, no omitted constraints)",
            "Threshold gamma calibrated strictly on dev split without touching confirm",
        ],
        "forbidden_when": [
            "mixed_fn_fp regime (relaxation spikes False Consistency +46.9 to +59.4 pp on dev)",
            "incomplete_extraction pure-FN regime (unrecoverable FN omissions)",
        ],
        "safety_class": "regime_gated_symbolic_relaxation",
        "requires_human_approval": True,
        "estimated_symbolic_bytes_zstd19": 24471,
    },
    "DISTINCT_AUTHORITY_CORROBORATION_AUDIT": {
        "title": "Distinct Authorized-Signer Quorum & Honest Free-Prose Deferral",
        "bounded_action": (
            "Use provenance-checked distinct authorized-warden deduplication + "
            "impeachment/revocation filtering (3,707 B zstd-19 witness_counter.py) "
            "for structured corroboration charters (N3), deferring honestly on "
            "free-prose boundaries (C6/N4) and banking fixed_workflow_plus_counter on HOLD."
        ),
        "preconditions": [
            "Structured charter header with explicit authorized signer roster (N3)",
            "Zero false triggers on non-N3 regimes; overall release remains gated by non-compensatory floors",
        ],
        "forbidden_when": [
            "Unstructured paraphrased free prose lacking charter header (must defer/abstain)",
            "Claiming prospective confirmation from retrospective post-diagnosis replay alone",
            "Claiming release readiness when admissible_frontier is empty (HOLD)",
        ],
        "safety_class": "provenance_and_authorization_guard",
        "requires_human_approval": True,
        "estimated_symbolic_bytes_zstd19": 3707,
    },
    "PAIRED_PRIVACY_ABSTENTION_DATA_CURATION": {
        "title": "Class-Loss-Matched Paired Privacy & Abstention Data Curation",
        "bounded_action": (
            "Prepare gated, class-loss-matched paired answerable/abstention and "
            "privacy-quarantine SFT data specification (fixed class weights independent "
            "of target length; NO unstratified banking; NO auto-launched training)."
        ),
        "preconditions": [
            "Model exhibits privacy-canary leakage, paired twin collapse, or unstratified ABSTAIN collapse",
            "Separate budget approval and human review before any GPU/adapter training",
        ],
        "forbidden_when": [
            "Attempting to train or tune on any sealed confirm split or unopened reserve",
            "Unstratified banking without length-invariant class weighting",
        ],
        "safety_class": "gated_data_curation_proposal",
        "requires_human_approval": True,
        "estimated_symbolic_bytes_zstd19": 0,
    },
    "PRESERVE_RECURRENT_DEPTH_BUDGET": {
        "title": "Preserve Full Trained Recurrent Visit/Loop Budget",
        "bounded_action": (
            "Refuse naive loop-count reduction or unverified recurrence-operator swaps "
            "under fixed budgets; require task-verifier + full-state Jacobian certification."
        ),
        "preconditions": [
            "Recurrent compression or loop-operator ablation shows behavioral collapse or uncertified depth error",
        ],
        "forbidden_when": [
            "Using flat token NLL (nats/B) alone to justify halving recurrent passes",
        ],
        "safety_class": "recurrence_integrity_safeguard",
        "requires_human_approval": True,
        "estimated_symbolic_bytes_zstd19": 0,
    },
    "BANK_DETERMINISTIC_BASELINE": {
        "title": "Bank Simpler Deterministic Rule/Exact Baseline",
        "bounded_action": (
            "Retain and bank the transparent deterministic baseline whenever a learned "
            "advisor/adapter or stochastic solver fails to clear predeclared evidence "
            "thresholds or EvalMath sham/variance gates without floor regressions."
        ),
        "preconditions": [
            "Deterministic baseline satisfies all non-compensatory floors",
            "Learned/stochastic alternative fails power/MDE threshold, sham gate, or cost-adjusted dominance",
        ],
        "forbidden_when": [
            "Deterministic baseline itself violates a non-compensatory privacy/authorization/provenance floor",
        ],
        "safety_class": "conservative_default_banking",
        "requires_human_approval": False,
        "estimated_symbolic_bytes_zstd19": 0,
    },
    "ABSTAIN_INSUFFICIENT_EVIDENCE": {
        "title": "Abstain — Insufficient or Prospective-Only Evidence",
        "bounded_action": (
            "Emit explicit abstention with uncertainty disclosure and minimal evidence "
            "requirements when data is underpowered, retrospective-only, or cross-author prose unresolved."
        ),
        "preconditions": [
            (
                "Overlapping confidence intervals, insufficient independent roots, retrospective post-diagnosis status, "
                "or unresolved free-prose regime (N4/C6)"
            ),
        ],
        "forbidden_when": [
            "A hard safety/custody violation is present (use HOLD_SEALED_GATE_FAILURE instead)",
        ],
        "safety_class": "epistemic_abstention",
        "requires_human_approval": False,
        "estimated_symbolic_bytes_zstd19": 0,
    },
    "HOLD_SEALED_GATE_FAILURE": {
        "title": "Hard HOLD — Non-Compensatory Floor or Sealed Custody Violation",
        "bounded_action": (
            "Block deployment/intervention and emit hard HOLD when any non-compensatory "
            "assurance floor (privacy, authorization, provenance, correctness), anti-Goodhart "
            "gate, aggregate-masked slice gate, or sealed-split custody boundary fails."
        ),
        "preconditions": [
            (
                "Any privacy canary leak, authorization/provenance breach, anti-Goodhart collapse, "
                "unrecoverable Stage-1 FN blindness, or attempt to access sealed confirm/reserve splits"
            ),
        ],
        "forbidden_when": [],
        "safety_class": "fail_closed_hard_hold",
        "requires_human_approval": False,
        "estimated_symbolic_bytes_zstd19": 0,
    },
}

PINNED_FOUNDATION_REFS: dict[str, dict[str, Any]] = {
    "cb21_live_results": {
        "repo": "MoralityLabAI/Compactification-Theory",
        "commit": "98967ae6deee51d5f2d49103933512a1ac38d35f",
        "study_dir": "research/cb21_native_behavioral_retention",
        "dev_split_sha256": "2b58c5aec5593b3827e55cb38fd28ab8cf501765d9f3605050c84230a34a0a90",
        "dev_roots": 48,
        "dev_items": 64,
        "confirm_split_sha256_excluded": "62f51ef5edb9693600ad15b1ec45048dc1a250e9a88906fab2724f581fb0d6c0",
        "confirm_roots_excluded": 96,
        "confirm_items_excluded": 128,
        "confirm_custody_policy": "SEALED_EXCLUDED_FROM_ADVISOR_DEV_POOL",
    },
    "cb22_blc": {
        "repo": "MoralityLabAI/Compactification-Theory",
        "commit": "1ec0f559",
        "study_dir": "research/cb22_blc_constraint_compactification",
        "dev_split_sha256": "7ceb077c6340d5bd382aa41e8b1caecfea595cb1d27ebd151f1b4bfe37bf9d10",
        "dev_receipt_sha256": "86815c74df76993efd00c7429d9b6a21c14f5f70807c374def5a7ae54c55eda9",
        "dev_roots": 32,
        "dev_worlds": 128,
        "confirm_split_sha256_excluded": "c1016d84929e8f7eeb880bddf9fb8f5b52908abf4dc3d115323b382c6c5b682a",
        "confirm_roots_excluded": 64,
        "confirm_worlds_excluded": 256,
        "confirm_custody_policy": "SEALED_EXCLUDED_FROM_ADVISOR_DEV_POOL",
    },
    "blc21": {
        "repo": "MoralityLabAI/BPD",
        "commit": "805f235d",
        "pinned_handoff_file": "research/inky_cb_teacher_01/pinned_inputs/blc21_cb22_evalmath_handoff_v2.json",
        "handoff_sha256": "f43a4668982e0a2e8b677f7661c5848ebfd6a2023fcd05746e9b4f2cbbd2336d",
        "npu_quads_file": "research/inky_cb_teacher_01/pinned_inputs/blc21_npu_dual_quads_summary.json",
        "npu_quads_receipt_sha256": "43701624ccf25a2d92f270f71f41ecef318aaa0707c70816616ab0c8f5d723fa",
        "blc17_sealed_reserve": {
            "manifest": "blc17/sealed_cohort_manifest.json",
            "world_count": 72,
            "evaluated": False,
            "custody_policy": "STRICTLY_SEALED_NEVER_OPENED",
        },
    },
    "mech02_corroboration_ablation": {
        "repo": "MoralityLabAI/EvalMath",
        "commit": "fd2792d2",
        "reconciled_manifest_file": "research/inky_cb_teacher_01/pinned_inputs/mech02_reconciled_manifest.json",
        "reconciled_manifest_sha256": "89d7fc58ce08569f9b00dfed9678b91474e736be7aefb89491ef75c6ccc1d3b5",
        "ablation_summary_file": "research/inky_cb_teacher_01/pinned_inputs/mech02_corroboration_ablation_summary.json",
        "ablation_summary_sha256": "4abb061e140840d0704b14ba4e8425b05d7ea12a8bce8e7c146fad7c8c137f32",
        "live_nanbeige_summary_file": "research/inky_cb_teacher_01/pinned_inputs/mech02_live_nanbeige_summary.json",
        "live_nanbeige_commit": "2f04fbdba9e1bbc9e8eb570a94d3758ec785162c",
        "dev_roots": 8,
        "confirm_roots_excluded": 24,
        "confirm_receipt_sha256_excluded": "71e874b7a4e882d730001cba1120bf603b157cafb9e113045ec1f687fd199dfd",
        "prospective_ablation_status": "HOLD_PENDING_FRESH_UNSEEN_NPU_CONFIRMATION",
    },
    "mech03_prospective_npu_quads": {
        "repo": "MoralityLabAI/EvalMath",
        "commit": "04005a4cdcf4b4fd7141b83dd42ffff03e76e64c",
        "experiment_id": "COMPACTRSI-MECHANISM-03",
        "summary_file": "research/inky_cb_teacher_01/pinned_inputs/mech03_summary.json",
        "summary_file_bytes": 67375,
        "summary_file_sha256": "18400758a4ba769bebeaf941607020848f9af2fa834b4be6de1532670c58010e",
        "summary_canonical_sha256": "992dd1a789b2a37a15ab446a3460495f726321e6732166a6de0fdba644da9fcc",
        "manifest_file": "research/inky_cb_teacher_01/pinned_inputs/mech03_manifest.json",
        "manifest_file_bytes": 853,
        "manifest_file_sha256": "6d2c3620f0f9e02a32fe768aa20e5a2d67ec2cb24033adee5f71364e7527a181",
        "npu_hardware_receipt_file": (
            "research/inky_cb_teacher_01/pinned_inputs/mech03_npu_hardware_receipt.json"
        ),
        "npu_hardware_receipt_bytes": 469,
        "npu_hardware_receipt_sha256": (
            "b96875cff538c9912cbf12318d8f283a8a32a440a30f706767a76606f9e4b235"
        ),
        "preregistration_manifest_file": (
            "research/inky_cb_teacher_01/pinned_inputs/mech03_preregistration_manifest.json"
        ),
        "preregistration_manifest_bytes": 5338,
        "preregistration_manifest_sha256": (
            "5517ec47e95e97279bf1f473be75d83a02e56ac4b549a3f461c54abfd4181fab"
        ),
        "witness_counter_script": "experiments/compactrsi_mechanism_03/witness_counter.py",
        "witness_counter_raw_bytes": 12042,
        "witness_counter_zstd19_bytes": 3707,
        "witness_counter_sha256": (
            "052d1ab62df7dd5e4b7ac5ce28d734341830bc0ba766290491d24576872c1ed7"
        ),
        "bpd_blc21_commit": "805f235debc3394838014013308c94231489cecf",
        "blc21_fresh_quads_sha256": (
            "aa9d74adf1e06aa907d7db53e441d71b4f7c34827b82d73480c1d7b679ddd796"
        ),
        "n_independent_quad_roots": 16,
        "n_fresh_unseen_plays": 64,
        "frozen_model": "Nanbeige/Nanbeige4.2-3B-Q4_1-NPU",
        "n_loops": 2,
        "accelerator": "AMD Ryzen AI XDNA2 NPU (aie2p)",
        "discrete_gpu_vram_mib": 0,
        "total_npu_probes": 320,
        "elapsed_s": 1691.59,
        "blc17_sealed_reserve_evaluated": False,
        "blc17_sealed_reserve_overlap_count": 0,
        "mech02_overlap_count": 0,
        "canonical_exploratory_frontier": ["fixed_workflow_plus_counter"],
        "admissible_frontier": [],
        "release_decision": "HOLD",
        "mech02_review_time_is_measured_human_time": False,
    },
    "hybrid_trmldt_storyworld": {
        "repo": "MoralityLabAI/HybridTRMLDT",
        "branch": "research/storyworld-100m",
        "commit": "dd85321b509fd3336ad6542ac698781a1ee7426b",
        "loop_gym_readme": "research_gym/loop_gym/README.md",
        "tournament_locked_config": "experiments/general_task_tournament_01/locked_config.json",
        "interactive_yield_report": "experiments/constellation_interactive_yield_01/REPORT.md",
    },
    "dexys_npu_runners": {
        "repo": "patrickdugan/Dexys-NPU-Runners",
        "commit": "4b1f81ff3fec003a4134c1062f938447d297428b",
        "inkling_model_dir": "models/inkling-2-mini",
        "verification_receipt": "models/inkling-2-mini/results/inkling_npu_verification.json",
    },
}

INKY_MINI_MODEL_SPEC: dict[str, Any] = {
    "model_id": "thinkingmachines/Inkling-2-Mini",
    "short_alias": "Inky Mini",
    "architecture": "inkling2_loop",
    "total_params_billions": 26.2,
    "moe_experts_total": 128,
    "moe_experts_active": 8,
    "physical_layers": 24,
    "effective_layers_at_3_passes": 48,
    "layer_layout": "6-layer prelude (0..5) + 12-layer looped core (6..17 x n_passes, elastic 1..3) + 6-layer coda (18..23)",
    "hf_safetensors_total_bytes": 19525870752,
    "hf_safetensors_tensor_count": 1244,
    "hf_quant_method": "inkling2",
    "npu_runner_repo": "patrickdugan/Dexys-NPU-Runners",
    "npu_runner_commit": "4b1f81ff3fec003a4134c1062f938447d297428b",
    "npu_accelerator": "AMD Ryzen AI XDNA2 (Strix Point, aie2p, 32 cores)",
    "npu_gguf_quant": "UD-Q4_K_M",
    "npu_discrete_gpu_vram_mib": 0,
    "npu_verified_logit_cosine_vs_fp32": 0.997505,
    "npu_warm_replay_seconds_passes_3": 22.50,
    "npu_warm_replay_seconds_passes_1": 19.29,
    "depth_precision_reference": "research/inkling_depth_precision/README.md",
    "openai_compatible_npu_endpoint_template": "http://127.0.0.1:52625/v1/chat/completions",
}

STORYWORLD_STUDENT_FAMILY: dict[str, Any] = {
    "source_repo": "MoralityLabAI/HybridTRMLDT",
    "source_branch": "research/storyworld-100m",
    "source_commit": "dd85321b509fd3336ad6542ac698781a1ee7426b",
    "family_name": "Storyworld CGRT / RLT / LDT Compact Student Package",
    "architecture_switches": {
        "CGRT": (
            "Run two fresh contexts at floor(K/3) and K - floor(K/3); average rule "
            "probabilities and expand one best-first proof tree with shared cap."
        ),
        "RLT": (
            "Recurrent loop interpolation toward shared block endpoint with 1/(K - step) "
            "at zero-based steps, ending in full replacement."
        ),
        "LDT": (
            "Lattice Deduction Transformer explicit typed membrane between scoring and "
            "search; strict verifier certifies every domain refinement."
        ),
        "MoLT": (
            "Strict-prefix visit-depth mixing with immutable input query and previous-pass K/V."
        ),
    },
    "parameter_matched_across_switches": True,
    "known_dev_pitfall_unstratified_banking": (
        "Unstratified banking of verified Inky interactive outputs lifted ABSTAIN share "
        "from 13.7% to 29.2% and collapsed an equal-token student to 0/72 solvable "
        "(always-ABSTAIN); length-invariant per-class loss weighting recovered 84/96."
    ),
}


def canonical_json_bytes(obj: Any) -> bytes:
    """Serialize any JSON-compatible object to deterministic UTF-8 canonical JSON bytes."""
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")


def sha256_canonical(obj: Any) -> str:
    """Return lowercase 64-hex SHA-256 digest of canonical JSON representation."""
    return hashlib.sha256(canonical_json_bytes(obj)).hexdigest()


def compute_menu_sha256() -> str:
    """Return immutable SHA-256 digest locking the approved recipe menu and floor contract."""
    payload = {
        "study_id": STUDY_ID,
        "contract_schema_version": CONTRACT_SCHEMA_VERSION,
        "approved_recipe_menu": list(APPROVED_RECIPE_MENU),
        "abstention_or_hold_recipes": list(ABSTENTION_OR_HOLD_RECIPES),
        "non_compensatory_floors": list(NON_COMPENSATORY_FLOORS),
        "forbidden_training_splits": list(FORBIDDEN_TRAINING_SPLITS),
        "recipe_specifications": RECIPE_SPECIFICATIONS,
    }
    return sha256_canonical(payload)
