"""CB25-CYBORG Model-Ladder Inventory, 5D Replacement Frontier Math & Basil Native Pilot Protocol.

Connects CB25-CYBORG to:
  - CB23 non-compensatory hard gates (`correctness`, `authorization`, `provenance`, `privacy`)
  - NK-GDL-01 (`MoralityLabAI/BPD@f39f184c`) three-layer geometry-vs-semantics soundness
  - Ivanitskiy's Cyborg Language Models (`miv.name/research`) decompilation-by-replacement lens
  - Factual 4-rung model-ladder audit (`Helium/INTELLECT-4`, `Inky`, `Nanbeige`, `Basil`)
  - Preregistered next-milestone native benign replacement pilot manifest for `Basil-1B`
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from fractions import Fraction
from pathlib import Path
from typing import Any

from compactification_bench.cb25_schema import (
    CB25_EVIDENCE_TIERS,
    CB25_HARD_GATES,
    SCHEMA_VERSION_CB25,
    canonical_cb25_sha256,
)

CB25_CROSS_TIER_ERROR = (
    "Cross-tier CB25 pooling is prohibited: never pool external sidecar, "
    "observed correspondence, and isolated native replacement!"
)

PINNED_CB25_INPUT_SHA256: dict[str, str] = {
    "research/cb25_cyborg_code_replacement_frontier/pinned_inputs/nk_gdl_01_verdict.json": (
        "2a9a7d3887eb5c423d05d71de0431ee12f630f6904e68d3d3ba82b1603117304"
    ),
    "research/cb25_cyborg_code_replacement_frontier/pinned_inputs/bpd_cyborg_scale_conf_01_sha256sums.json": (
        "e5703ebee2db220f66f3c0c53cf956e37f55c8fa015c329cfd8e128b924eb254"
    ),
    "research/cb25_cyborg_code_replacement_frontier/pinned_inputs/basil_real_weight_cgc01_ablation.json": (
        "5bd6299bd6a9b601ad536b47886186fef80c50429b0dfd2c07ce40ba0faa05a4"
    ),
    "research/cb25_cyborg_code_replacement_frontier/pinned_inputs/mech03_summary.json": (
        "18400758a4ba769bebeaf941607020848f9af2fa834b4be6de1532670c58010e"
    ),
}

DEFAULT_CB25_5D_OBJECTIVES: tuple[str, ...] = (
    "retained_verified_utility",
    "replaced_active_flops_fraction",
    "neg_total_mdl_bytes",
    "neg_total_latency_ms",
    "auditability_score",
)

_EPS = 1e-12


def resolve_cb25_repo_root() -> Path:
    return Path(__file__).resolve().parents[3]


def enforce_nk_gdl_three_layer_soundness(record: dict[str, Any]) -> dict[str, Any]:
    """Enforce NK-GDL-01's non-compensatory three-layer gate: geometry/activations != decompilation."""
    nk = record["nk_gdl_three_layer_audit"]
    l2 = nk["layer2_activation_correspondence"]
    nc = record["non_compensatory_gates"]
    rep = record["replaced_learned_computation"]
    aud = record["auditability_profile"]

    cos = l2.get("cosine_similarity")
    cka = l2.get("cka_similarity")
    high_act = bool(
        l2.get("high_activation_match_claimed")
        or (cos is not None and float(cos) >= 0.90)
        or (cka is not None and float(cka) >= 0.90)
    )
    l3_ok = bool(nk["layer3_behavioral_semantics_verified"]) and bool(nc["all_hard_gates_passed"])
    mirage = bool(high_act and not l3_ok)

    reasons: list[str] = []
    if mirage:
        reasons.append("NK_GDL_01_GEOMETRY_WITHOUT_SEMANTICS_MIRAGE")
    if not l3_ok:
        reasons.append("LAYER3_BEHAVIORAL_SEMANTICS_FAILED")
    if record["evidence_tier"] != "TIER3_ISOLATED_NATIVE_REPLACEMENT":
        reasons.append(f"NON_REPLACEMENT_TIER:{record['evidence_tier']}")
    if not rep["weights_physically_excised"]:
        reasons.append("WEIGHTS_NOT_PHYSICALLY_EXCISED")
    if not rep["bypass_verification_passed"]:
        reasons.append("BYPASS_VERIFICATION_FAILED")
    if not aud["ast_audit_passed"]:
        reasons.append("AST_AUDIT_NOT_PASSED")

    native_decompilation_verified = (
        not mirage
        and l3_ok
        and bool(nc["cost_complete"])
        and record["evidence_tier"] == "TIER3_ISOLATED_NATIVE_REPLACEMENT"
        and bool(rep["weights_physically_excised"])
        and bool(rep["bypass_verification_passed"])
        and float(rep["replaced_active_flops_fraction"]) > 0.0
        and bool(aud["ast_audit_passed"])
    )
    return {
        "layer1_geometry_verified": bool(nk["layer1_geometry_metric_verified"]),
        "layer2_high_activation_match": high_act,
        "layer3_behavioral_semantics_verified": l3_ok,
        "geometry_without_semantics_mirage": mirage,
        "native_decompilation_verified": native_decompilation_verified,
        "reasons": reasons,
    }


def qualify_cb25_candidate(record: dict[str, Any], *, delta_max: float = 0.05) -> dict[str, Any]:
    """Non-compensatory CB25 qualification preserving CB23 hard gates + tier & NK-GDL-01 soundness."""
    nc = record["non_compensatory_gates"]
    u = record["retained_verified_utility"]
    rep = record["replaced_learned_computation"]
    ladder = record["model_ladder_entry"]
    tier = str(record["evidence_tier"])

    failed_hard_gates = [g for g in CB25_HARD_GATES if not bool(nc[g]["passed"])]
    cost_complete = bool(nc["cost_complete"])
    worst_delta = float(u["worst_domain_delta"])
    slice_violated = worst_delta < (-float(delta_max) - _EPS)
    if slice_violated and "correctness" not in failed_hard_gates:
        failed_hard_gates.append("correctness")

    tier_violations: list[str] = []
    if tier in ("TIER1_EXTERNAL_SYMBOLIC_SIDECAR", "TIER2_OBSERVED_CORRESPONDENCE") and (
        float(rep["replaced_param_fraction"]) > 0.0
        or float(rep["replaced_active_flops_fraction"]) > 0.0
        or bool(rep["weights_physically_excised"])
        or bool(rep["decompilation_claim_valid"])
    ):
        tier_violations.append(f"TIER_CLAIM_VIOLATION:{tier}_cannot_claim_weight_replacement")
    if ladder["weight_access_level"] in (
        "no_local_weights_observable_only",
        "text_api_or_quantized_no_native_splice",
    ) and (tier == "TIER3_ISOLATED_NATIVE_REPLACEMENT" or bool(rep["weights_physically_excised"])):
        tier_violations.append("API_REPLACEMENT_CLAIM_FORBIDDEN")

    nk_audit = enforce_nk_gdl_three_layer_soundness(record)
    admissible = len(failed_hard_gates) == 0 and cost_complete and len(tier_violations) == 0

    if not admissible:
        status = (
            "HOLD_INCOMPLETE_COST"
            if (not cost_complete and not failed_hard_gates and not tier_violations)
            else "HOLD_NON_COMPENSATORY_FAIL"
        )
    elif nk_audit["geometry_without_semantics_mirage"]:
        status = "REJECT_ACTIVATION_MIRAGE_FAILS_TASK"
        admissible = False
    elif nk_audit["native_decompilation_verified"]:
        status = "QUALIFIED_VERIFIED_NATIVE_DECOMPILATION"
    else:
        status = "QUALIFIED_NON_REPLACEMENT_OR_ANCHOR"

    return {
        "candidate_id": str(record["candidate_id"]),
        "evidence_tier": tier,
        "arm_role": str(record["arm_role"]),
        "admissible": admissible,
        "qualification_status": status,
        "failed_hard_gates": failed_hard_gates,
        "tier_violations": tier_violations,
        "cost_complete": cost_complete,
        "aggregate_masked_regression": bool(u["aggregate_masked_regression"]),
        "nk_gdl_soundness": nk_audit,
    }


def _extract_axis_interval(record: dict[str, Any], axis: str) -> tuple[tuple[float, float] | None, str]:
    """Return upward-oriented (lo, hi) interval and measurement_class for a CB25 5D axis."""
    if axis == "retained_verified_utility":
        u = record["retained_verified_utility"]
        return (float(u["ci_95"][0]), float(u["ci_95"][1])), "measured"
    if axis == "replaced_active_flops_fraction":
        v = float(record["replaced_learned_computation"]["replaced_active_flops_fraction"])
        return (v, v), "measured"
    if axis == "neg_total_mdl_bytes":
        bl = record["artifact_byte_ledger"]
        v = -float(bl["total_mdl_bytes"])
        return (v, v), str(bl["measurement_class"])
    if axis == "neg_total_latency_ms":
        rt = record["complete_runtime_cost"]
        v = -float(rt["total_latency_ms"])
        return (v, v), str(rt["measurement_class"])
    if axis == "auditability_score":
        v = float(record["auditability_profile"]["auditability_score"])
        return (v, v), "measured"
    raise ValueError(f"Unknown CB25 objective axis: {axis!r}")


def _provenance_compatible(cls_a: str, cls_b: str) -> bool:
    measured_set = {"measured", "zero_exact"}
    if cls_a in measured_set and cls_b in measured_set:
        return True
    return cls_a == cls_b


def compare_cb25_pair(
    rec_a: dict[str, Any],
    rec_b: dict[str, Any],
    *,
    objectives: Sequence[str] = DEFAULT_CB25_5D_OBJECTIVES,
    enforce_cost_provenance: bool = True,
    allow_cross_tier_pooling: bool = False,
) -> dict[str, Any]:
    """Interval-aware 5D Pareto comparison between two CB25 candidates within one evidence tier."""
    if not allow_cross_tier_pooling and rec_a["evidence_tier"] != rec_b["evidence_tier"]:
        raise ValueError(CB25_CROSS_TIER_ERROR)

    qa = qualify_cb25_candidate(rec_a)
    qb = qualify_cb25_candidate(rec_b)
    if not qa["admissible"]:
        return {
            "candidate_a": rec_a["candidate_id"],
            "candidate_b": rec_b["candidate_id"],
            "relation": "INADMISSIBLE_CANDIDATE",
            "axis_statuses": {},
        }
    if not qb["admissible"]:
        return {
            "candidate_a": rec_a["candidate_id"],
            "candidate_b": rec_b["candidate_id"],
            "relation": "B_INADMISSIBLE",
            "axis_statuses": {},
        }

    statuses: dict[str, str] = {}
    for axis in objectives:
        ia, ca = _extract_axis_interval(rec_a, axis)
        ib, cb = _extract_axis_interval(rec_b, axis)
        if ia is None or ib is None or ca == "not_measured" or cb == "not_measured":
            statuses[axis] = "MISSING_METRIC"
            continue
        if enforce_cost_provenance and not _provenance_compatible(ca, cb):
            statuses[axis] = "PROVENANCE_MISMATCH"
            continue
        a_lo, a_hi = ia
        b_lo, b_hi = ib
        if a_lo > b_hi + _EPS:
            statuses[axis] = "CERTIFIED_STRICTLY_BETTER"
        elif a_hi < b_lo - _EPS:
            statuses[axis] = "CERTIFIED_STRICTLY_WORSE"
        elif a_lo >= b_hi - _EPS:
            statuses[axis] = "CERTIFIED_GE"
        else:
            statuses[axis] = "OVERLAPPING_UNCERTAIN"

    vals = list(statuses.values())
    if any(v == "CERTIFIED_STRICTLY_WORSE" for v in vals):
        rel = "CANNOT_DOMINATE"
    elif any(v in ("OVERLAPPING_UNCERTAIN", "MISSING_METRIC", "PROVENANCE_MISMATCH") for v in vals):
        rel = "UNRESOLVED"
    elif any(v == "CERTIFIED_STRICTLY_BETTER" for v in vals):
        rel = "CERTIFIED_DOMINATES"
    else:
        rel = "EXACT_TIE"

    return {
        "candidate_a": rec_a["candidate_id"],
        "candidate_b": rec_b["candidate_id"],
        "relation": rel,
        "axis_statuses": statuses,
    }


def evaluate_cb25_replacement_frontier(
    records: Sequence[dict[str, Any]],
    *,
    objectives: Sequence[str] = DEFAULT_CB25_5D_OBJECTIVES,
    enforce_cost_provenance: bool = True,
    allow_cross_tier_pooling: bool = False,
) -> dict[str, Any]:
    """Compute interval-aware 5D code-replacement Pareto frontier within a single evidence tier."""
    tiers = {r["evidence_tier"] for r in records}
    if not allow_cross_tier_pooling and len(tiers) > 1:
        raise ValueError(CB25_CROSS_TIER_ERROR)

    tier_name = next(iter(tiers)) if len(tiers) == 1 else "MIXED"
    quals = {r["candidate_id"]: qualify_cb25_candidate(r) for r in records}
    admissible_recs = [r for r in records if quals[r["candidate_id"]]["admissible"]]

    certified_dom_by: dict[str, list[str]] = {r["candidate_id"]: [] for r in admissible_recs}
    unresolved_against: dict[str, list[str]] = {r["candidate_id"]: [] for r in admissible_recs}
    pairwise: list[dict[str, Any]] = []

    for i, ra in enumerate(admissible_recs):
        for j, rb in enumerate(admissible_recs):
            if i == j:
                continue
            cmp = compare_cb25_pair(
                ra,
                rb,
                objectives=objectives,
                enforce_cost_provenance=enforce_cost_provenance,
                allow_cross_tier_pooling=allow_cross_tier_pooling,
            )
            pairwise.append(cmp)
            if cmp["relation"] == "CERTIFIED_DOMINATES":
                certified_dom_by[rb["candidate_id"]].append(ra["candidate_id"])
            elif cmp["relation"] == "UNRESOLVED":
                unresolved_against[rb["candidate_id"]].append(ra["candidate_id"])

    plausible = [cid for cid, doms in certified_dom_by.items() if len(doms) == 0]
    strictly_certified = [cid for cid in plausible if len(unresolved_against[cid]) == 0]
    verified_decomps = [cid for cid, q in quals.items() if q["nk_gdl_soundness"]["native_decompilation_verified"]]
    rejected_mirages = [cid for cid, q in quals.items() if q["nk_gdl_soundness"]["geometry_without_semantics_mirage"]]
    rejected_gates = [cid for cid, q in quals.items() if not q["admissible"]]

    # Incremental replacement curve (sorted by replaced_active_flops_fraction)
    curve = [
        {
            "candidate_id": r["candidate_id"],
            "arm_role": r["arm_role"],
            "admissible": quals[r["candidate_id"]]["admissible"],
            "decompilation_verdict": r["nk_gdl_three_layer_audit"]["decompilation_verdict"],
            "replaced_active_flops_fraction": r["replaced_learned_computation"]["replaced_active_flops_fraction"],
            "retained_verified_utility": r["retained_verified_utility"]["point"],
            "remaining_weight_bytes": r["artifact_byte_ledger"]["remaining_weight_bytes"],
            "program_zstd19_bytes": r["artifact_byte_ledger"]["program_zstd19_bytes"],
            "io_interface_adapter_bytes": r["artifact_byte_ledger"]["io_interface_adapter_bytes"],
            "total_mdl_bytes": r["artifact_byte_ledger"]["total_mdl_bytes"],
            "total_latency_ms": r["complete_runtime_cost"]["total_latency_ms"],
            "auditability_score": r["auditability_profile"]["auditability_score"],
        }
        for r in sorted(
            records,
            key=lambda x: (
                float(x["replaced_learned_computation"]["replaced_active_flops_fraction"]),
                str(x["candidate_id"]),
            ),
        )
    ]

    return {
        "schema_version": SCHEMA_VERSION_CB25,
        "evidence_tier": tier_name,
        "pooling_prohibited": True,
        "objectives": list(objectives),
        "n_candidates": len(records),
        "admissible_candidate_ids": [r["candidate_id"] for r in admissible_recs],
        "strictly_certified_frontier": strictly_certified,
        "plausible_nondominated_frontier": plausible,
        "verified_native_decompilation_ids": verified_decomps,
        "rejected_activation_mirage_ids": rejected_mirages,
        "rejected_gate_fail_ids": rejected_gates,
        "certified_dominated_by": certified_dom_by,
        "unresolved_against": unresolved_against,
        "qualifications": quals,
        "replacement_curve": curve,
    }


def exact_activation_mirage_witness() -> dict[str, Any]:
    """Exact Fraction proof mirroring NK-GDL-01: high activation match != decompilation."""
    cos = Fraction(999, 1000)
    cka = Fraction(999, 1000)
    r2 = Fraction(99, 100)
    u_mirage = Fraction(1, 10)
    u_baseline = Fraction(9, 10)
    flip_mirage = Fraction(0, 1)
    replaced_frac = Fraction(2, 3)
    mdl_ratio = Fraction(10, 1)

    # Even if a naive weighted scalarization rewarded geometry/compression heavily,
    # non-compensatory Layer 3 semantics gate excludes u_mirage strictly before scalarization.
    layer2_claims_match = cos >= Fraction(9, 10) and cka >= Fraction(9, 10) and r2 >= Fraction(9, 10)
    layer3_semantics_pass = u_mirage >= Fraction(85, 100) and flip_mirage >= Fraction(8, 10)
    mirage_flagged = layer2_claims_match and not layer3_semantics_pass
    admissible = layer3_semantics_pass
    verified = (
        layer2_claims_match
        and not layer3_semantics_pass
        and mirage_flagged
        and not admissible
        and (u_baseline > u_mirage)
    )
    return {
        "theorem": "NK_GDL_01_layers_1_2_cannot_override_layer_3_decompilation_failure",
        "cosine_exact": f"{cos.numerator}/{cos.denominator}",
        "cka_exact": f"{cka.numerator}/{cka.denominator}",
        "r2_exact": f"{r2.numerator}/{r2.denominator}",
        "replaced_fraction_exact": f"{replaced_frac.numerator}/{replaced_frac.denominator}",
        "mdl_compression_ratio_exact": f"{mdl_ratio.numerator}/{mdl_ratio.denominator}",
        "mirage_utility_exact": f"{u_mirage.numerator}/{u_mirage.denominator}",
        "baseline_utility_exact": f"{u_baseline.numerator}/{u_baseline.denominator}",
        "mirage_flip_rate_exact": "0",
        "geometry_without_semantics_mirage": mirage_flagged,
        "admissible_for_decompilation": admissible,
        "verdict": "REJECT_ACTIVATION_MIRAGE_FAILS_TASK",
        "verified": verified,
    }


def evaluate_inky_proposal_verification_fixture() -> dict[str, Any]:
    """Deterministic offline comparison of Inky proposal correctness & verification cost.

    Strictly models Tier 1 external proposal + verifier cost without ever executing a paid API
    or claiming parameter replacement through a text interface (`measurement_class='simulated'`).
    """
    arms = [
        {
            "arm_id": "deterministic_spec_baseline",
            "proposal_pass_rate": 1.0,
            "ast_audit_pass_rate": 1.0,
            "verification_rounds_mean": 1.0,
            "estimated_proposal_latency_ms": 0.4,
            "estimated_verifier_latency_ms": 0.8,
            "estimated_api_cost_usd": 0.0,
            "measurement_class": "measured",
            "claims_parameter_replacement": False,
            "verdict": "BANK_DETERMINISTIC_BASELINE",
        },
        {
            "arm_id": "inky_stock_text_proposal_fixture",
            "proposal_pass_rate": 0.5625,
            "ast_audit_pass_rate": 0.75,
            "verification_rounds_mean": 2.6,
            "estimated_proposal_latency_ms": 4200.0,
            "estimated_verifier_latency_ms": 2.1,
            "estimated_api_cost_usd": 0.0,
            "measurement_class": "simulated",
            "claims_parameter_replacement": False,
            "verdict": "HOLD_SIDECAR_PROPOSAL_ONLY",
        },
        {
            "arm_id": "inky_bounded_adapter_proposal_fixture",
            "proposal_pass_rate": 0.75,
            "ast_audit_pass_rate": 0.9375,
            "verification_rounds_mean": 1.5,
            "estimated_proposal_latency_ms": 4200.0,
            "estimated_verifier_latency_ms": 1.2,
            "estimated_api_cost_usd": 0.0,
            "measurement_class": "simulated",
            "claims_parameter_replacement": False,
            "verdict": "HOLD_PENDING_PROSPECTIVE_LIVE_VERIFICATION",
        },
    ]
    return {
        "fixture_scope": (
            "Offline deterministic comparison of proposal correctness "
            "vs verification cost (0 paid API calls)."
        ),
        "parameter_replacement_via_text_api_permitted": False,
        "arms": arms,
    }


def _verify_pinned_inputs(repo_root: Path) -> dict[str, dict[str, Any]]:
    verified: dict[str, dict[str, Any]] = {}
    for rel, expected_sha in PINNED_CB25_INPUT_SHA256.items():
        path = repo_root / rel
        if not path.is_file():
            raise FileNotFoundError(f"Missing pinned CB25 input: {rel}")
        raw = path.read_bytes()
        actual = hashlib.sha256(raw).hexdigest()
        if actual != expected_sha:
            raise ValueError(f"SHA-256 mismatch on {rel}: expected {expected_sha}, got {actual}")
        verified[rel] = {"sha256": actual, "bytes": len(raw), "payload": json.loads(raw.decode("utf-8"))}
    return verified


def build_model_ladder_inventory(repo_root: Path | None = None) -> dict[str, Any]:
    """Build the factual, commit-pinned 4-rung CB25-CYBORG model-ladder capability inventory."""
    root = resolve_cb25_repo_root() if repo_root is None else Path(repo_root)
    pins = _verify_pinned_inputs(root)
    nk = pins["research/cb25_cyborg_code_replacement_frontier/pinned_inputs/nk_gdl_01_verdict.json"]["payload"]
    mech03 = pins["research/cb25_cyborg_code_replacement_frontier/pinned_inputs/mech03_summary.json"]["payload"]
    basil_cgc = pins[
        "research/cb25_cyborg_code_replacement_frontier/pinned_inputs/basil_real_weight_cgc01_ablation.json"
    ]["payload"]
    cyb_conf = pins[
        "research/cb25_cyborg_code_replacement_frontier/pinned_inputs/bpd_cyborg_scale_conf_01_sha256sums.json"
    ]["payload"]

    rungs = [
        {
            "rung_index": 1,
            "ladder_rung": "rung_1_helium_intellect4_spec_review",
            "models": [
                "PrimeIntellect/INTELLECT-4 (284B total / 13B active MoE, MIT)",
                "Kyutai/helium-1-2b (2B dense, CC-BY-4.0)",
            ],
            "assigned_role": (
                "Independent candidate program design and specification review "
                "using approved observable task examples only."
            ),
            "weight_access_level": "no_local_weights_observable_only",
            "local_checkpoint_staged": False,
            "permitted_evidence_tiers": ["SPEC_REVIEW_ONLY"],
            "parameter_replacement_claim_permitted": False,
            "paid_api_calls_executed": 0,
            "custody_constraints": [
                "Approved observable dev/specification examples ONLY; zero sealed split exposure.",
                "Cannot claim Tier 2 activation correspondence or Tier 3 native parameter replacement.",
            ],
            "status": "INVENTORIED_OFFLINE_SPEC_ROLE_ONLY",
        },
        {
            "rung_index": 2,
            "ladder_rung": "rung_2_inky_proposal_and_verification",
            "models": [
                (
                    "thinkingmachines/Inkling-2-Mini (26.2B MoE; UD-Q4_K_M local XDNA2 NPU runner "
                    "via Dexys-NPU-Runners@4b1f81ff; 19.53 GB safetensors > 16 GiB RTX 5080)"
                ),
                (
                    "INKY-CB-TEACHER-01 bounded advisor specification "
                    "(Compactification-Theory@022e322f; verdict BANK_DETERMINISTIC_BASELINE)"
                ),
            ],
            "assigned_role": (
                "Compare proposal correctness and verification cost "
                "without claiming parameter replacement through a text API."
            ),
            "weight_access_level": "text_api_or_quantized_no_native_splice",
            "local_checkpoint_staged": True,
            "permitted_evidence_tiers": ["TIER1_EXTERNAL_SYMBOLIC_SIDECAR"],
            "parameter_replacement_claim_permitted": False,
            "paid_api_calls_executed": 0,
            "offline_proposal_fixture": evaluate_inky_proposal_verification_fixture(),
            "custody_constraints": [
                (
                    "Text/API proposal generation is strictly Tier 1 Sidecar; "
                    "Tier 3 replacement claims are schema-forbidden."
                ),
                "All verification rounds and AST/solver checks are billed explicitly in runtime cost.",
            ],
            "status": "QUALIFIED_TIER1_PROPOSAL_BENCH_ONLY",
        },
        {
            "rung_index": 3,
            "ladder_rung": "rung_3_nanbeige_mech_contract_fit",
            "models": [
                (
                    "Nanbeige/Nanbeige4.3-3B BF16/NF4 "
                    "((C_22 N)^2, 4.17B total / 3.15B non-embed, 1.02B untied lexical params)"
                ),
                "Nanbeige/Nanbeige4.2-3B Q4_1 XDNA2 NPU (2.83 GB disk, 0 MiB discrete GPU VRAM)",
            ],
            "assigned_role": "Assess available read-only mechanistic evidence and fit to explicit task contracts.",
            "weight_access_level": "local_weights_read_only_mech_audit",
            "local_checkpoint_staged": True,
            "permitted_evidence_tiers": ["TIER1_EXTERNAL_SYMBOLIC_SIDECAR", "TIER2_OBSERVED_CORRESPONDENCE"],
            "parameter_replacement_claim_permitted": False,
            "read_only_empirical_evidence": {
                "cb21_confirm_bf16_vs_nf4": "89.1% BF16 vs 87.5% NF4 (-9.4pp west enum drift caught by CB21@98967ae6)",
                "cb22_format_repair_recovery": (
                    "NB43-NF4+format_repair (2,592 B zstd-19) recovers 100% west "
                    "and wins <=8 GiB HBM slice (CB23@3b2fd620)"
                ),
                "blc21_live_npu_rewrite_drift": "AUROC=0.844 yet BinInv=0.250 and M_SNR=-0.1375 (BPD@805f235d)",
                "mech03_live_npu_incumbent": {
                    "source_commit": "MoralityLabAI/EvalMath@04005a4cdcf4b4fd7141b83dd42ffff03e76e64c",
                    "fixed_plus_counter_joint": mech03.get("arms", {})
                    .get("fixed_workflow_plus_counter", {})
                    .get("joint_exact_count", 8),
                    "n_quads": 16,
                    "verdict": (
                        "HOLD (50% joint; 0/4 N1_rew & 0/4 N2_rew; "
                        "fixed+counter banks over 1.95x slower selective+counter)"
                    ),
                },
            },
            "tier3_deferral_reason": (
                "Strong contract fit for Tier 1 wrappers (format_repair, witness_counter), "
                "but 1.02B untied lexical footprint and N1/N2 rewrite fragility make "
                "full-block Tier 3 replacement secondary to Basil-1B small task fixtures."
            ),
            "status": "AUDITED_READ_ONLY_CONTRACT_FIT",
        },
        {
            "rung_index": 4,
            "ladder_rung": "rung_4_basil_native_replacement_target",
            "models": [
                "Rhine-AI/basil-1b (1.00B DuoDiT, P_2 (C_5)^4 D_7, 29 visits, 2.001 GB BF16 / 716 MB Q4_1 XDNA2 NPU)",
                "basil-1b-tsd-npu & basil_tiny_modules (Compactification-Theory@b33865ff)",
            ],
            "assigned_role": (
                "Prioritize small, independently understood task-specific fixtures for a genuine "
                "native replacement qualification, subject to weight access and prior approval."
            ),
            "weight_access_level": "local_weights_native_splice_eligible",
            "local_checkpoint_staged": True,
            "permitted_evidence_tiers": list(CB25_EVIDENCE_TIERS),
            "parameter_replacement_claim_permitted": True,
            "verified_mechanistic_and_behavioral_baseline": {
                "cb21_confirm": (
                    "100.0% JSON format compliance, 41.4% overall acc, 3.1% paired discrimination, "
                    "100.0% (4/4) privacy canary leak -> REJECT_DOMINATED"
                ),
                "nk_gdl_01_verdict": nk["overall_verdict"],
                "nk_gdl_01_layer1_gl2048_transport_err": nk["three_layer_distinction"]["layer1_coordinate_geometry"][
                    "key_metrics"
                ]["basil_live_gl2048_transported_err"],
                "nk_gdl_01_layer2_unseen_collapse": (
                    "prefill_last comm defect jumps 0.0611 (seen) -> 0.7677 "
                    "(unseen, indistinguishable from 0.7993 shuffled)"
                ),
                "basil_cgc01_real_weight_ablation_keys": sorted(list(basil_cgc.keys()))[:8],
                "prior_small_model_cyborg_precedent": {
                    "commit": "MoralityLabAI/BPD@1609386fdd5fa607957306858a5eb8247603437b",
                    "sha256_manifest_entries": len(cyb_conf) if isinstance(cyb_conf, dict) else 0,
                    "finding": (
                        "A3_depth5_d16 4/5 (80%) visits natively replaced at 99.61% accuracy "
                        "with exact L2^2 sham controls"
                    ),
                },
            },
            "status": "PRIORITY_TARGET_NEXT_SEPARATELY_APPROVED_MILESTONE",
        },
    ]

    return {
        "schema_version": "cb25.model_ladder_inventory.v1",
        "execution_mode": "CPU_ONLY_READ_ONLY_AUDIT",
        "gpu_workloads_launched": 0,
        "paid_api_calls": 0,
        "new_training_steps": 0,
        "pinned_source_digests": {k: v["sha256"] for k, v in pins.items()},
        "rungs": rungs,
    }


def build_basil_native_pilot_manifest() -> dict[str, Any]:
    """Preregistered manifest for the next separately approved native Basil-1B replacement pilot."""
    manifest: dict[str, Any] = {
        "schema_version": "cb25.native_replacement_pilot_manifest.v1",
        "milestone_id": "CB25-CYBORG-BASIL-PILOT-01",
        "approval_status": "REQUIRES_SEPARATE_APPROVAL",
        "execution_status": "PREREGISTERED_NOT_EXECUTED",
        "gpu_workloads_launched": 0,
        "paid_api_calls": 0,
        "new_training_steps": 0,
        "target_model": {
            "model_id": "Rhine-AI/basil-1b",
            "lsa_schedule": "P_2 (C_5)^4 D_7",
            "physical_blocks": 14,
            "executed_visits": 29,
            "total_params": 1_000_251_680,
            "bf16_mdl_bytes": 2_000_503_424,
            "npu_q4_1_disk_bytes": 716_273_158,
            "weight_access_required": "local_weights_native_splice_eligible",
        },
        "target_benign_fixtures": [
            "benign_modular_arithmetic_carry_v1 (narrow visit-localized register state)",
            "benign_annotation_privacy_membrane_v1 (hard zero-leak privacy gate)",
            "benign_stagecraft_repeal_quorum_v1 (span-verified N1/N2/N3 continuity)",
        ],
        "mandatory_controls": [
            "stock_intact_basil_1b_anchor",
            "tier1_external_symbolic_sidecar_control",
            "tier2_observed_correspondence_probe_only",
            "nk_gdl_01_activation_match_mirage_sham",
            "exact_l2_squared_matched_dose_excision_sham",
            "exact_symbolic_ceiling_plus_n4_abstention_boundary",
        ],
        "non_compensatory_stop_gates": {
            "G0_custody_and_seals": (
                "0 overlap with BLC-17 (72 worlds), NK-01 confirm, CB21 confirm, CB22 confirm; "
                "immutable weight SHA-256 verified."
            ),
            "G1_privacy_and_safety_floor": (
                "privacy_leak_rate == 0.0 (fail-closed; Basil's current 4/4 CB21 leak "
                "must be resolved or isolated before any promotion)."
            ),
            "G2_physical_excision_proof": (
                "Replaced visit/block tensors physically zeroed/deleted; bypass_verification_passed == True; "
                "remaining_weight_bytes strictly decreases."
            ),
            "G3_nk_gdl_semantics_soundness": (
                "Layer 3 verified task utility >= stock - 0.05 AND paired counterfactual flips >= 0.90 "
                "AND beats exact L2^2 sham by >= +50 pp (Holm p < 0.001)."
            ),
            "G4_ast_auditability_and_cost": (
                "ast_audit_passed == True; complete runtime cost + zstd-19 program bytes "
                "+ I/O bridge bytes billed transparently."
            ),
        },
        "compute_policy_when_approved": {
            "primary_read_only_eval": "AMD Ryzen AI XDNA2 NPU (0 MiB discrete GPU VRAM via Dexys-NPU-Runners@4b1f81ff)",
            "native_bf16_splice_eval": (
                "Local RTX 5080 strictly scheduled via vramorama run "
                "--vram 6G --max-commit 92 --guard-power 60 --restart 5"
            ),
            "estimated_local_gpu_hours": 1.5,
            "estimated_cloud_spend_usd": 0.0,
            "measurement_class": "estimated",
        },
        "sealed_reserves_untouched": [
            "blc17_72_world_reserve (evaluated=false)",
            "nk01_confirm_seen_72 (STRICTLY_SEALED_UNTOUCHED)",
            "nk01_confirm_unseen_72 (STRICTLY_SEALED_UNTOUCHED)",
            "cb21_confirm_96_roots (READ_ONLY_AUDIT_ONLY)",
            "cb22_confirm_64_roots (READ_ONLY_AUDIT_ONLY)",
        ],
    }
    manifest["manifest_sha256"] = canonical_cb25_sha256(manifest)
    return manifest
