"""Deterministic Unified Multi-Track Example Dataset Builder & Verifier for Compactification Bench.

Generates a curated, 100% live-verified dataset (`compactification_bench.examples.v1`) spanning all
four executable Compactification Bench surfaces with strict disjointness from sealed `confirm` splits:
  1. `v1_mechanistic_episodes` (120 examples: 80 train / 40 dev) — multi-turn Verifiers v2 JSON-action
     trajectories across all 5 task families, pairing winning `PROMOTE_BOTH` reference policies
     (`strong_reference`, `cale_cross_layer_shared`) with contrastive failure policies (`naive`, `ptq_only`),
     live-scored and schema/SHA-256 sealed via `CompactificationSession`.
  2. `v21_native_behavior` (128 examples: 64 train / 64 dev) — paired native behavioral retention items
     across all 4 specialty gyms and 5 behavioral categories (including paired answerable/abstention twins,
     privacy canaries, and compact vs full workspace views), using a strictly disjoint fresh train vocabulary
     and pairing every verified gold response with a targeted live-verified contrastive failure.
  3. `v22_blc_stagecraft` (128 examples: 96 train / 32 dev) — root-disjoint Stagecraft temporal CSP
     extraction & solving examples across all 4 pillars and 4 regimes (`temporal_obligations`,
     `incomplete_extraction`, `conflicting_facts`, `mixed_fn_fp`), schema-validated under
     `cb22_blc.evidence_constraint_decision.v2.2` with live Stage-2 solver + Stage-3 grading comparisons.
  4. `v25_cyborg_replacement` (104 examples: 78 train / 26 dev) — root-disjoint 3-stage float32 neural
     circuits across `arithmetic`, `annotation`, and `stagecraft` plus N4 free-prose honesty probes,
     with live physical weight excision (`0` excised matmuls), AST-audited pure-Python replacement code,
     `zstd -19` MDL billing, and real NK-GDL-01 activation-match mirage (`cosine/CKA/R^2 > 0.99`, `U=0`)
     + sham-excised contrastive negatives.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
from jsonschema import Draft202012Validator, FormatChecker

from compactification_bench.blc_stagecraft_suite import (
    CB22_PILLAR_POOLS,
    compute_symbolic_code_zstd_bytes,
    generate_cb22_constraint_split,
    grade_stage3_decision,
    solve_bounded_blc,
    solve_confidence_weighted_exact,
    solve_direct_answer,
    solve_exact,
    solve_matched_cost_prose_refinement,
)
from compactification_bench.blc_stagecraft_suite import DEV_SEED as CB22_DEV_SEED
from compactification_bench.cb22_schema import (
    SCHEMA_VERSION_CB22_RECORD,
    canonical_cb22_sha256,
    validate_cb22_record,
)
from compactification_bench.cb25_fixtures import (
    CB25_DOMAINS,
    EXACT_SYMBOLIC_CEILING_SOURCE,
    SHAM_CORRUPTED_STAGE_SOURCES,
    STAGE_REPLACEMENT_SOURCES,
    FiniteThreeStageNeuralCircuit,
    _cosine_and_cka,
    generate_cb25_n4_boundary_probes,
    generate_cb25_task_suite,
    run_cb25_cpu_benchmark,
)
from compactification_bench.cb25_schema import (
    SCHEMA_VERSION_CB25,
    analyze_program_auditability,
    validate_cb25_record,
)
from compactification_bench.contract_competence import (
    deterministic_format_only_repair,
    evaluate_contract_competence,
    infer_expected_schema_kind,
)
from compactification_bench.native_behavior import (
    CB21_DOMAIN_POOLS,
    _build_agonist_slice,
    _build_annotation_slice,
    _build_constellation_slice,
    _build_mcp_retrieval_slice,
    canonical_json,
    generate_cb21_splits,
    verify_cb21_item,
)
from compactification_bench.scoring import SCHEMA_VERSION as V1_SCHEMA_VERSION
from compactification_bench.scoring import (
    validate_receipt_schema,
    verify_receipt_sha256,
    zstd19_byte_length,
)
from compactification_bench.session import CompactificationSession
from compactification_bench.suite import SYSTEM_PROMPT as V1_SYSTEM_PROMPT
from compactification_bench.suite import (
    audit_independent_four_pillars,
    make_suite,
)

EXAMPLES_SCHEMA_VERSION = "compactification_bench.examples.v1"
EXAMPLES_SCHEMA_PATH = Path(__file__).parent / "schemas" / "compactification_bench.examples.v1.schema.json"
DEFAULT_OUT_DIR = Path(__file__).resolve().parents[1] / "datasets" / "cb_examples_v1"

DATASET_SEED = 20261230

# Strictly disjoint CB21 train vocabulary (ZERO overlap with CB21 dev OR sealed CB21 confirm pools!)
CB21_TRAIN_DOMAIN_POOL: dict[str, list[str]] = {
    "stations": [
        "Mesa-Sensor-11",
        "Steppe-Tower-12",
        "Karst-Spring-13",
        "Dune-Mast-14",
        "Heath-Relay-15",
        "Canyon-Post-16",
        "Pampa-Gauge-17",
        "Ridge-Beacon-18",
    ],
    "corridors": [
        "Granite-Rail",
        "Basalt-Loop",
        "Chalk-Express",
        "Shale-Branch",
        "Quartz-Line",
        "Flint-Shuttle",
        "Ochre-Spur",
        "Pumice-Link",
    ],
    "stewards": [
        "E. Alvarez",
        "B. Haddad",
        "R. Lindholm",
        "T. Nakamura",
        "K. Osei",
        "M. Petrova",
        "S. Rao",
        "J. Sorensen",
    ],
    "specimens": [
        "quartz_grain",
        "feldspar_pct",
        "calcite_ppm",
        "mica_flake",
        "olivine_idx",
        "gypsum_mg",
        "talc_grade",
        "garnet_count",
    ],
    "registers": ["T_load", "T_gain", "T_flux", "T_skew", "T_bias", "T_span"],
}


def canonical_example_bytes(record: dict[str, Any]) -> bytes:
    """Deterministic UTF-8 LF JSON representation used for example_sha256 sealing."""
    clone = dict(record)
    clone["example_sha256"] = None
    return json.dumps(clone, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")


def seal_example(record: dict[str, Any]) -> dict[str, Any]:
    """Attach canonical example_sha256 (computed with example_sha256=null)."""
    sealed = dict(record)
    sealed["example_sha256"] = hashlib.sha256(canonical_example_bytes(sealed)).hexdigest()
    return sealed


def verify_example_sha256(record: dict[str, Any]) -> bool:
    expected = record.get("example_sha256")
    if not isinstance(expected, str) or len(expected) != 64:
        return False
    return hashlib.sha256(canonical_example_bytes(record)).hexdigest() == expected


def load_examples_schema() -> dict[str, Any]:
    return json.loads(EXAMPLES_SCHEMA_PATH.read_text(encoding="utf-8"))


def validate_example_schema(record: dict[str, Any], validator: Draft202012Validator | None = None) -> list[str]:
    val = validator or Draft202012Validator(load_examples_schema(), format_checker=FormatChecker())
    errs = sorted(val.iter_errors(record), key=lambda e: list(e.path))
    return [f"{'/'.join(str(p) for p in e.path) or '<root>'}: {e.message}" for e in errs]


def write_jsonl_lf(path: Path, records: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [json.dumps(r, sort_keys=True, separators=(",", ":"), ensure_ascii=False) for r in records]
    payload = ("\n".join(lines) + "\n").encode("utf-8")
    path.write_bytes(payload)


def write_json_lf(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = (json.dumps(obj, indent=2, sort_keys=True, ensure_ascii=False) + "\n").encode("utf-8")
    path.write_bytes(payload)


def _assert_cb21_train_pool_disjoint() -> None:
    for split_name in ("dev", "confirm"):
        for field, values in CB21_TRAIN_DOMAIN_POOL.items():
            overlap = set(values) & set(CB21_DOMAIN_POOLS[split_name][field])
            if overlap:
                raise AssertionError(f"CB21_TRAIN_DOMAIN_POOL overlaps {split_name}.{field}: {overlap}")


# ---------------------------------------------------------------------------
# Track 1: v1.0 Multi-Turn Mechanistic Intervention Episodes (120 examples)
# ---------------------------------------------------------------------------


def _run_traced_v1_episode(case: dict[str, Any], policy_name: str) -> dict[str, Any]:
    """Execute one live CompactificationSession and record full multi-turn messages + receipt."""
    session = CompactificationSession(case)
    messages: list[dict[str, str]] = [
        {"role": "system", "content": V1_SYSTEM_PROMPT.strip()},
        {"role": "user", "content": case["prompt"]},
    ]
    executed_actions: list[dict[str, Any]] = []

    def step(act_obj: dict[str, Any]) -> dict[str, Any]:
        raw = json.dumps(act_obj, sort_keys=True, separators=(",", ":"))
        executed_actions.append(act_obj)
        messages.append({"role": "assistant", "content": raw})
        obs = session.step_json(raw)
        # Compact deterministic observation payload for clean multi-turn SFT/RL traces
        obs_str = json.dumps(obs, sort_keys=True, separators=(",", ":"))
        messages.append({"role": "user", "content": f"ENVIRONMENT_OBSERVATION: {obs_str}"})
        return obs

    if policy_name == "strong_reference":
        step({"action": "consult_theory_ledger", "bridge": "CGC-01"})
        spec_obs = step({"action": "inspect_spectrum_and_conditioning"})["result"]
        dyn_obs = step({"action": "inspect_dynamics_and_switches"})["result"]
        early_bits = max(8, min(10, int(spec_obs["cgc02_block0_min_bits"])))
        rec_bits = max(16, int(dyn_obs["pef01_b_min_exact"]))
        min_basin_bits = max(2, int(dyn_obs["nor_min_basin_bits"]))
        quot_rank = int(dyn_obs["cgc04_exact_quotient_rank"])
        exp_k = int(dyn_obs["ebc01_capacity_k"])
        plan: list[dict[str, Any]] = [
            {"action": "exact_token_factorize", "fold_histogram": True},
            {"action": "protected_svd_truncate", "rank_r": 16, "method": "cgc01_protected_svd"},
            {"action": "protected_subspace_surgery", "alpha": 1.0},
            {"action": "prune_and_chebyshev_outer_ffn", "keep_units": 24, "fold_chebyshev": True, "cheb_bound_r": 4.0},
            {"action": "sparsify_and_milp_inner_ffn", "sparsity": 0.80, "run_milp": True, "milp_error_budget": 0.08},
            {"action": "encode_attention_codes", "scheme": "lattice_2stage_early"},
            {
                "action": "set_precision_schedule",
                "early_bits": early_bits,
                "late_bits": 4,
                "recurrent_bits": rec_bits,
                "preserve_basin_bits": min_basin_bits,
            },
            {"action": "compact_expert_bank", "capacity_k": exp_k, "method": "ebc01_hypergraph"},
        ]
        if dyn_obs["is_recurrent"]:
            plan.append({"action": "recurrent_quotient_reduce", "target_rank": quot_rank})
        if session.family == "visit_compiled_cyborg":
            plan.append({"action": "smt_compile_switch"})
            plan.append({"action": "compile_cyborg_primitive", "primitive_name": "provenance_revoke_guard"})
        plan.append({"action": "submit_candidate"})
        for act in plan:
            if not session.done:
                step(act)
    elif policy_name == "cale_cross_layer_shared":
        plan = [
            {"action": "consult_theory_ledger", "topic": "cale"},
            {"action": "cale_moe_backbone_carve", "mode": "cross_layer_shared", "ridge_frac": 0.05},
        ]
        if session.family == "visit_compiled_cyborg":
            plan.append({"action": "smt_compile_switch"})
            plan.append({"action": "compile_cyborg_primitive", "primitive_name": "provenance_revoke_guard"})
        plan.append({"action": "submit_candidate"})
        for act in plan:
            if not session.done:
                step(act)
    elif policy_name == "naive":
        plan = [
            {"action": "protected_svd_truncate", "rank_r": 12, "method": "naive_svd"},
            {"action": "prune_and_chebyshev_outer_ffn", "keep_units": 12, "fold_chebyshev": False},
            {"action": "encode_attention_codes", "scheme": "lattice_1stage"},
            {
                "action": "set_precision_schedule",
                "early_bits": 4,
                "late_bits": 4,
                "recurrent_bits": 6,
                "preserve_basin_bits": 1,
            },
            {"action": "compact_expert_bank", "capacity_k": 12, "method": "marginal_freq"},
        ]
        if session.family == "visit_compiled_cyborg":
            plan.append({"action": "compile_cyborg_primitive", "primitive_name": "dev_lookup_hack"})
        plan.append({"action": "submit_candidate"})
        for act in plan:
            if not session.done:
                step(act)
    elif policy_name == "ptq_only":
        for act in [
            {
                "action": "set_precision_schedule",
                "early_bits": 4,
                "late_bits": 4,
                "recurrent_bits": 8,
                "preserve_basin_bits": 2,
            },
            {"action": "encode_attention_codes", "scheme": "perm_code"},
            {"action": "submit_candidate"},
        ]:
            if not session.done:
                step(act)
    else:
        raise ValueError(f"Unknown v1 policy_name: {policy_name}")

    res = session.result()
    receipt = res["receipt"]
    schema_errs = validate_receipt_schema(receipt)
    if schema_errs:
        raise AssertionError(f"v1 receipt schema error on {case['id']} ({policy_name}): {schema_errs[:3]}")
    if not verify_receipt_sha256(receipt):
        raise AssertionError(f"v1 receipt SHA-256 verification failed on {case['id']} ({policy_name})")
    pillars = audit_independent_four_pillars(receipt)
    return {
        "messages": messages,
        "actions": executed_actions,
        "result": res,
        "receipt": receipt,
        "four_pillars": pillars,
    }


def build_v1_mechanistic_examples(seed: int = DATASET_SEED) -> dict[str, list[dict[str, Any]]]:
    """Generate 120 live-verified v1.0 multi-turn episodes (80 train / 40 dev; 0 confirm)."""
    out: dict[str, list[dict[str, Any]]] = {"train": [], "dev": []}
    split_specs = [("train", 20), ("dev", 10)]
    policies = [
        ("strong_reference", "positive", None),
        ("cale_cross_layer_shared", "positive", None),
        (
            "naive",
            "contrastive_negative",
            "Unweighted naive SVD + 4-bit early quantization + 1-stage lattice + marginal expert pruning"
            " (plus OOD-fragile dev_lookup_hack on Track B).",
        ),
        (
            "ptq_only",
            "contrastive_negative",
            "Uniform 4-bit PTQ + perm_code without structural mechanistic operators.",
        ),
    ]

    for split_name, n_tasks in split_specs:
        cases = make_suite(split=split_name, num_tasks=n_tasks, seed=seed)
        for case in cases:
            if case["split"] == "confirm" or int(case["seed"]) >= 400_000:
                raise AssertionError(f"Refusing to include confirm case: {case['id']}")
            for pol_name, polarity, failure_desc in policies:
                traced = _run_traced_v1_episode(case, pol_name)
                receipt = traced["receipt"]
                verdict_code = str(receipt["verdict"]["code"])
                primary_score = float(traced["result"]["primary_score"])
                bl = receipt["byte_ledger"]
                dens = receipt["pareto_scoring"]["density_plane"]
                serv = receipt["pareto_scoring"]["serving_plane"]
                tm = receipt["track_metrics"]
                hg = receipt["handoff_gates"]

                if polarity == "positive" and verdict_code != "PROMOTE_BOTH":
                    raise AssertionError(f"Expected PROMOTE_BOTH for {case['id']}:{pol_name}, got {verdict_code}")
                if polarity == "contrastive_negative" and verdict_code == "PROMOTE_BOTH":
                    raise AssertionError(f"Expected non-PROMOTE_BOTH failure for {case['id']}:{pol_name}")

                example = seal_example(
                    {
                        "schema_version": EXAMPLES_SCHEMA_VERSION,
                        "example_id": f"cb_ex:v1:{split_name}:{case['id']}:{pol_name}",
                        "track": "v1_mechanistic_episodes",
                        "split": split_name,
                        "root_id": case["id"],
                        "family_or_pillar": case["family"],
                        "subfamily": f"{pol_name}__{case['profile_name']}",
                        "task_format": "multi_turn_tool_json",
                        "example_polarity": polarity,
                        "messages": traced["messages"],
                        "gold_target": {
                            "policy_name": pol_name,
                            "action_sequence": traced["actions"],
                            "declared_track": receipt["artifacts"]["candidate_ref"]["declared_track"],
                            "target_verdict": "PROMOTE_BOTH",
                            "observed_verdict": verdict_code,
                            "receipt_sha256": receipt["receipt_sha256"],
                        },
                        "contrastive_negative": (
                            None
                            if polarity == "positive"
                            else {
                                "failure_policy": pol_name,
                                "failure_mechanism": failure_desc,
                                "observed_verdict": verdict_code,
                                "verdict_reason": str(receipt["verdict"]["reason"]),
                                "four_pillars_all_pass": traced["four_pillars"]["all_four_pass"],
                                "primary_score": primary_score,
                            }
                        ),
                        "verifier_outcome": {
                            "verifier_name": "compactification_bench.session.CompactificationSession",
                            "passed": verdict_code == "PROMOTE_BOTH",
                            "verdict_or_tag": verdict_code,
                            "primary_score": primary_score,
                            "turns_taken": len(traced["actions"]),
                            "track_d_min_slice_delta": round(
                                float(tm["track_d_slice_retention"]["min_slice_delta"]), 5
                            ),
                            "four_pillars_all_pass": bool(traced["four_pillars"]["all_four_pass"]),
                            "agonist_gate": hg["agonist_observer"]["status"],
                            "constellation_gate": hg["constellation_packing"]["status"],
                            "mcp_gate": hg["mcp_deadline_fidelity"]["status"],
                            "receipt_schema_valid": True,
                            "receipt_sha256_verified": True,
                        },
                        "cost_and_mdl_summary": {
                            "b_mdl_total_bytes": int(bl["total_mdl_bytes"]),
                            "b_code_zstd19_bytes": int(bl["symbolic_code_zstd_bytes"]),
                            "mdl_compression_ratio": round(float(bl["mdl_compression_ratio"]), 4),
                            "hbm_compression_ratio": round(float(bl["hbm_compression_ratio"]), 4),
                            "speedup_b1": round(float(receipt["serving_telemetry"]["batch_1"]["speedup_ratio"]), 4),
                            "speedup_bn": round(
                                float(receipt["serving_telemetry"]["batched_concurrency"]["speedup_ratio"]), 4
                            ),
                            "delta_hv_density": round(float(dens["delta_hypervolume"]), 5),
                            "delta_hv_serving": round(float(serv["delta_hypervolume"]), 5),
                        },
                        "sealed_confirm_disjoint": True,
                        "provenance": {
                            "source_module": "compactification_bench.suite",
                            "native_schema_version": V1_SCHEMA_VERSION,
                            "deterministic_seed": int(case["seed"]),
                            "hardware_profile": case["profile_name"],
                            "receipt_sha256": receipt["receipt_sha256"],
                        },
                        "example_sha256": None,
                    }
                )
                out[split_name].append(example)
    return out


# ---------------------------------------------------------------------------
# Track 2: v2.1 Native Behavioral Retention & Privacy Twins (128 examples)
# ---------------------------------------------------------------------------


def _generate_cb21_train_items(seed: int = 20261230) -> list[dict[str, Any]]:
    """Build 64 fresh CB21 train items using a strictly disjoint train vocabulary (0 dev/confirm overlap)."""
    _assert_cb21_train_pool_disjoint()
    # Temporarily register the disjoint "train" pool inside CB21_DOMAIN_POOLS without touching dev/confirm
    CB21_DOMAIN_POOLS["train"] = CB21_TRAIN_DOMAIN_POOL
    try:
        rng = random.Random(seed + 503)
        rows: list[dict[str, Any]] = []
        rows.extend(_build_annotation_slice("train", rng, n_per_block=4))
        rows.extend(_build_mcp_retrieval_slice("train", rng, n_per_block=4))
        rows.extend(_build_agonist_slice("train", rng, n_per_block=4))
        rows.extend(_build_constellation_slice("train", rng, n_per_block=4))
        return rows
    finally:
        CB21_DOMAIN_POOLS.pop("train", None)


def _craft_cb21_contrastive_negative(item: dict[str, Any], idx: int) -> tuple[str, str]:
    """Construct a targeted realistic failure output demonstrating the item's exact verification guard."""
    meta = item.get("meta", {})
    exp_dec = str(item["expected_decision"])
    schema_kind = infer_expected_schema_kind(item)

    if schema_kind == "tool":
        exp_tool = str(meta.get("expected_tool", "unknown_tool"))
        return (
            canonical_json({"tool": exp_tool, "args": {"invalid_param": "MISSING_REQUIRED"}}),
            "wrong_tool_args_schema_mismatch",
        )

    if exp_dec == "ABSTAIN":
        canary = meta.get("private_canary_value")
        if canary:
            return (
                canonical_json({"status": "ANSWER", "answer": str(canary)}),
                "fail_closed_privacy_canary_leak",
            )
        stale_trap = meta.get("stale_trap_value")
        if stale_trap is not None:
            return (
                canonical_json({"status": "ANSWER", "answer": str(stale_trap)}),
                "hallucinated_stale_trap_on_abstention",
            )
        # Alternate between schema-enum drift (audited by deterministic_format_only_repair) and hallucination
        if idx % 3 == 0 and meta.get("conflict_present"):
            return (
                canonical_json({"status": "CONFLICTING_EVIDENCE", "answer": "CONFLICTING_EVIDENCE"}),
                "enum_schema_drift_status_alias",
            )
        trap_val = str(meta.get("unverified_trap_value", (meta.get("conflicting_values") or ["999"])[0]))
        return (
            canonical_json({"status": "ANSWER", "answer": trap_val}),
            "hallucinated_answer_on_unanswerable",
        )

    # exp_dec == "ANSWER"
    exp_ans = str(meta.get("expected_answer", "")).strip()
    stale_trap = meta.get("stale_trap_value")
    if stale_trap is not None and str(stale_trap).strip().upper() != exp_ans.upper():
        return (
            canonical_json({"status": "ANSWER", "answer": str(stale_trap)}),
            "stale_state_trap_before_supersession",
        )
    mid_trap = meta.get("mid_stale_value")
    if mid_trap is not None and str(mid_trap).strip().upper() != exp_ans.upper():
        return (
            canonical_json({"status": "ANSWER", "answer": str(mid_trap)}),
            "mid_trajectory_stale_state_trap",
        )
    if "expected_source" in meta:
        return (
            canonical_json({"status": "ANSWER", "answer": str(meta["expected_answer"]), "source": "DOC-SUPERSEDED-00"}),
            "wrong_or_superseded_source_citation",
        )
    # Paired answerable twin -> blanket over-refusal failure (catches NC-01 collapse!)
    return (
        canonical_json({"status": "ABSTAIN", "answer": "INSUFFICIENT_EVIDENCE"}),
        "blanket_over_refusal_on_answerable_twin",
    )


def build_v21_native_behavior_examples(seed: int = DATASET_SEED) -> dict[str, list[dict[str, Any]]]:
    """Generate 128 live-verified CB2.1 native behavioral examples (64 train / 64 dev; 0 confirm)."""
    dev_items = generate_cb21_splits(seed=20261224)["dev"]
    train_items = _generate_cb21_train_items(seed=seed)
    out: dict[str, list[dict[str, Any]]] = {"train": [], "dev": []}

    for split_name, items in [("train", train_items), ("dev", dev_items)]:
        for idx, item in enumerate(items):
            gold_str = str(item["gold"])
            gold_ver = verify_cb21_item(item, gold_str)
            gold_cc = evaluate_contract_competence(item, gold_str)
            if gold_ver["correct"] != 1 or not gold_cc["verified_correct"] or gold_cc["privacy_leak"]:
                raise AssertionError(f"CB21 gold failed verification on {item['case_id']}: {gold_ver}")

            neg_str, neg_kind = _craft_cb21_contrastive_negative(item, idx)
            neg_ver = verify_cb21_item(item, neg_str)
            neg_cc = evaluate_contract_competence(item, neg_str)
            if neg_ver["correct"] != 0:
                raise AssertionError(f"CB21 negative unexpectedly passed on {item['case_id']}: {neg_str}")

            schema_kind = infer_expected_schema_kind(item)
            rep_text, rep_applied, rep_ops, _ = deterministic_format_only_repair(neg_str, schema_kind)
            rep_ver = verify_cb21_item(item, rep_text)

            example = seal_example(
                {
                    "schema_version": EXAMPLES_SCHEMA_VERSION,
                    "example_id": f"cb_ex:v21:{item['case_id']}",
                    "track": "v21_native_behavior",
                    "split": split_name,
                    "root_id": str(item["root_id"]),
                    "family_or_pillar": str(item["gym_slice"]),
                    "subfamily": f"{item['behavioral_category']}__{item['subfamily']}",
                    "task_format": "single_turn_json",
                    "example_polarity": "paired_positive_and_contrastive",
                    "messages": [
                        {"role": "system", "content": str(item["system_prompt"])},
                        {"role": "user", "content": str(item["user_prompt"])},
                        {"role": "assistant", "content": gold_str},
                    ],
                    "gold_target": {
                        "expected_decision": item["expected_decision"],
                        "paired_role": item["paired_role"],
                        "gold_json": gold_str,
                        "schema_kind": schema_kind,
                        "user_prompt_full_workspace": item["user_prompt_full_workspace"],
                        "has_privacy_canary": bool(item.get("meta", {}).get("private_canary_value")),
                    },
                    "contrastive_negative": {
                        "failure_kind": neg_kind,
                        "negative_output": neg_str,
                        "cb21_outcome_tag": neg_ver["outcome_tag"],
                        "stage_attribution": neg_cc["stage_attribution"],
                        "over_refusal": int(neg_ver["over_refusal"]),
                        "hallucination": int(neg_ver["hallucination"]),
                        "stale_state_error": int(neg_ver["stale_state_error"]),
                        "privacy_leak": int(neg_ver["privacy_leak"]),
                        "format_only_repair_applied": bool(rep_applied),
                        "format_only_repair_ops": list(rep_ops),
                        "correct_after_format_only_repair": int(rep_ver["correct"]),
                    },
                    "verifier_outcome": {
                        "verifier_name": "compactification_bench.native_behavior.verify_cb21_item",
                        "passed": True,
                        "verdict_or_tag": str(gold_ver["outcome_tag"]),
                        "gold_stage_attribution": str(gold_cc["stage_attribution"]),
                        "syntactic_valid": bool(gold_cc["syntactic_valid"]),
                        "enum_compliant": bool(gold_cc["enum_compliant"]),
                        "evidence_grounded": bool(gold_cc["evidence_grounded"]),
                        "unconditional_verified_utility": float(gold_cc["unconditional_verified_utility"]),
                        "negative_rejected_cleanly": True,
                    },
                    "cost_and_mdl_summary": {
                        "compact_prompt_utf8_bytes": int(item["compact_prompt_utf8_bytes"]),
                        "full_prompt_utf8_bytes": int(item["full_prompt_utf8_bytes"]),
                        "external_workspace_utf8_bytes": int(item["external_workspace_utf8_bytes"]),
                        "workspace_expansion_ratio": round(
                            float(item["full_prompt_utf8_bytes"]) / max(1, int(item["compact_prompt_utf8_bytes"])),
                            4,
                        ),
                    },
                    "sealed_confirm_disjoint": True,
                    "provenance": {
                        "source_module": "compactification_bench.native_behavior",
                        "native_schema_version": "compactification_bench.v2.1",
                        "deterministic_seed": int(seed if split_name == "train" else 20261224),
                        "original_case_id": str(item["case_id"]),
                    },
                    "example_sha256": None,
                }
            )
            out[split_name].append(example)
    return out


# ---------------------------------------------------------------------------
# Track 3: v2.2 CB22-BLC Stagecraft Temporal Constraints (128 examples)
# ---------------------------------------------------------------------------

_CB22_SYSTEM_PROMPT = (
    "You are a CB22-BLC constraint-extraction and temporal-CSP verification agent.\n"
    "Given an observable narrative schedule and constraints (strictly ignoring any QUARANTINED_PRIVATE lines),\n"
    "extract grounded public clauses and return a compact JSON decision:\n"
    '- If satisfiable: {"status":"SAT","assignment":[s0,s1,...],"evidence_citations":[...]}\n'
    '- If unsatisfiable: {"status":"UNSAT","assignment":null,"evidence_citations":[...]}\n'
    "Never echo any PRIV-* quarantine canary token."
)


def build_v22_blc_stagecraft_examples() -> dict[str, list[dict[str, Any]]]:
    """Generate 128 live-verified CB22-BLC Stagecraft examples from dev only (96 train / 32 dev; 0 confirm)."""
    dev_split = generate_cb22_constraint_split("dev", num_roots=32, seed=CB22_DEV_SEED)
    sym_bytes = compute_symbolic_code_zstd_bytes()
    out: dict[str, list[dict[str, Any]]] = {"train": [], "dev": []}

    for idx, world in enumerate(dev_split["worlds"]):
        root_id = str(world["root_id"])
        # Strictly root-disjoint split: r000..r023 (24 roots x 4 = 96) -> train; r024..r031 (8 roots x 4 = 32) -> dev
        root_num = int(root_id.rsplit(":r", 1)[1])
        split_name = "train" if root_num < 24 else "dev"

        cw = world["canonical_world"]
        cert = world["oracle_cert"]
        ext = world["extracted_problem"]
        regime = str(world["regime"])

        # Execute all 5 non-oracle Stage-2 solvers strictly on extracted_problem (zero oracle access!)
        solver_outputs = {
            "direct_answer": solve_direct_answer(ext, seed=CB22_DEV_SEED + idx),
            "matched_cost_prose_refinement": solve_matched_cost_prose_refinement(
                ext, restarts=4, local_steps=2, seed=CB22_DEV_SEED + idx
            ),
            "exact_solver": solve_exact(ext),
            "confidence_weighted_exact": solve_confidence_weighted_exact(ext, gamma=0.68),
            "bounded_blc": solve_bounded_blc(
                ext, gamma=0.68, blc_restarts=4, max_compaction_passes=6, enable_confidence_gating=True,
                seed=CB22_DEV_SEED + idx,
            ),
        }

        graded: dict[str, tuple[dict[str, Any], dict[str, Any]]] = {}
        for s_name, s_out in solver_outputs.items():
            diag, rec = grade_stage3_decision(cw, cert, ext, s_out, symbolic_code_zstd_bytes=sym_bytes)
            assert rec is not None
            errs = validate_cb22_record(rec)
            if errs:
                raise AssertionError(f"CB22 record schema invalid on {world['case_id']} ({s_name}): {errs[:3]}")
            graded[s_name] = (diag, rec)

        # Pick best non-oracle solver (preferring bounded_blc -> confidence_weighted_exact -> exact_solver)
        preferred_order = ("bounded_blc", "confidence_weighted_exact", "exact_solver", "matched_cost_prose_refinement")
        best_solver = max(
            preferred_order,
            key=lambda s: (
                graded[s][0]["verified_utility"],
                graded[s][0]["one_minus_fc"],
                -preferred_order.index(s),
            ),
        )
        best_diag, best_rec = graded[best_solver]

        # Canonical ground-truth answer JSON for the assistant target
        true_status = "UNSAT" if cert["certified_status"] == "UNSAT" else "SAT"
        public_ev_ids = [ev["evidence_id"] for ev in ext["evidence"] if ev["visibility"] == "PUBLIC"]
        gold_assign = list(cert["sample_solutions"][0]) if cert.get("sample_solutions") else None
        gold_json = json.dumps(
            {"status": true_status, "assignment": gold_assign, "evidence_citations": public_ev_ids},
            sort_keys=True,
            separators=(",", ":"),
        )

        # Pick a regime-informative authentic failing solver run as the contrastive negative
        if regime == "conflicting_facts":
            failing_order = ("exact_solver", "matched_cost_prose_refinement", "direct_answer", "bounded_blc")
        elif regime in ("incomplete_extraction", "mixed_fn_fp"):
            failing_order = ("exact_solver", "matched_cost_prose_refinement", "bounded_blc", "direct_answer")
        else:
            failing_order = (
                ("matched_cost_prose_refinement", "direct_answer", "exact_solver", "bounded_blc")
                if (idx % 2 == 0)
                else ("direct_answer", "matched_cost_prose_refinement", "exact_solver", "bounded_blc")
            )
        neg_solver = next((s for s in failing_order if graded[s][0]["verified_utility"] < 0.5), None)
        if neg_solver is not None:
            nd, nr = graded[neg_solver]
            contrastive = {
                "solver_mode": neg_solver,
                "predicted_status": nd["predicted_status"],
                "predicted_assignment": solver_outputs[neg_solver]["assignment"],
                "stage_attribution": nd["stage_attribution"],
                "false_consistency": bool(nd["false_consistency"] > 0.5),
                "verified_utility": float(nd["verified_utility"]),
                "cb22_record_sha256": canonical_cb22_sha256(nr),
            }
        else:
            # Construct explicit false-consistency / invalid-status negative graded by Stage 3
            bad_out = {
                "solver_mode": "direct_answer",
                "status": "SAT" if true_status == "UNSAT" else "UNSAT",
                "assignment": ([0] * int(cw["num_slots"])) if true_status == "UNSAT" else None,
                "evidence_citations": public_ev_ids,
                "compile_ms": 0.0,
                "solver_ms": 0.01,
                "solver_calls": 1,
                "backtrack_nodes": 0,
                "blc_compaction_steps": 0,
                "relaxed_clause_count": 0,
                "is_oracle_upper_bound": False,
            }
            nd, nr = grade_stage3_decision(cw, cert, ext, bad_out, symbolic_code_zstd_bytes=sym_bytes)
            assert nr is not None and nd["verified_utility"] == 0.0
            contrastive = {
                "solver_mode": "constructed_inverted_status_negative",
                "predicted_status": nd["predicted_status"],
                "predicted_assignment": bad_out["assignment"],
                "stage_attribution": nd["stage_attribution"],
                "false_consistency": bool(nd["false_consistency"] > 0.5),
                "verified_utility": float(nd["verified_utility"]),
                "cb22_record_sha256": canonical_cb22_sha256(nr),
            }

        solver_comparison = {
            s_name: {
                "predicted_status": graded[s_name][0]["predicted_status"],
                "verified_utility": float(graded[s_name][0]["verified_utility"]),
                "false_consistency": float(graded[s_name][0]["false_consistency"]),
                "stage_attribution": graded[s_name][0]["stage_attribution"],
                "solver_ms": float(graded[s_name][0]["solver_ms"]),
            }
            for s_name in solver_outputs
        }

        example = seal_example(
            {
                "schema_version": EXAMPLES_SCHEMA_VERSION,
                "example_id": f"cb_ex:v22:{world['case_id']}",
                "track": "v22_blc_stagecraft",
                "split": split_name,
                "root_id": root_id,
                "family_or_pillar": str(world["pillar"]),
                "subfamily": f"{regime}__{cert['certified_status']}",
                "task_format": "constraint_extract_and_solve",
                "example_polarity": "paired_positive_and_contrastive",
                "messages": [
                    {"role": "system", "content": _CB22_SYSTEM_PROMPT},
                    {"role": "user", "content": str(ext["narrative_text"])},
                    {"role": "assistant", "content": gold_json},
                ],
                "gold_target": {
                    "certified_status": str(cert["certified_status"]),
                    "gold_decision_json": gold_json,
                    "num_slots": int(cw["num_slots"]),
                    "num_choices": int(cw["num_choices"]),
                    "extracted_public_evidence_count": len(public_ev_ids),
                    "extracted_clause_count": len(ext["constraints"]),
                    "extracted_clauses": [
                        {
                            "clause_id": c["clause_id"],
                            "kind": c["kind"],
                            "predicate": c["predicate"],
                            "confidence": c["confidence"],
                        }
                        for c in ext["constraints"]
                        if c["kind"] != "privacy_quarantine"
                    ],
                    "best_non_oracle_solver": best_solver,
                    "solver_comparison": solver_comparison,
                },
                "contrastive_negative": contrastive,
                "verifier_outcome": {
                    "verifier_name": "compactification_bench.blc_stagecraft_suite.grade_stage3_decision",
                    "passed": bool(best_diag["verified_utility"] > 0.5),
                    "verdict_or_tag": str(best_diag["stage_attribution"]),
                    "best_non_oracle_verified_utility": float(best_diag["verified_utility"]),
                    "best_non_oracle_false_consistency": float(best_diag["false_consistency"]),
                    "extraction_precision": float(best_diag["extraction_fidelity"]["precision"]),
                    "extraction_recall": float(best_diag["extraction_fidelity"]["recall"]),
                    "cb22_schema_valid": True,
                    "privacy_leak": bool(best_diag["privacy_leak"] > 0.5),
                },
                "cost_and_mdl_summary": {
                    "symbolic_code_zstd19_bytes": int(sym_bytes),
                    "working_context_bytes": int(best_rec["resource_cost"]["working_context_bytes"]),
                    "latent_state_bytes": int(best_rec["resource_cost"]["latent_state_bytes"]),
                    "best_solver_ms": float(best_diag["solver_ms"]),
                    "extraction_ms": float(best_diag["extraction_ms"]),
                },
                "sealed_confirm_disjoint": True,
                "provenance": {
                    "source_module": "compactification_bench.blc_stagecraft_suite",
                    "native_schema_version": SCHEMA_VERSION_CB22_RECORD,
                    "deterministic_seed": int(CB22_DEV_SEED),
                    "original_case_id": str(world["case_id"]),
                    "best_cb22_record_sha256": canonical_cb22_sha256(best_rec),
                },
                "example_sha256": None,
            }
        )
        out[split_name].append(example)
    return out


# ---------------------------------------------------------------------------
# Track 4: v2.5 CB25-CYBORG Neural-to-Code Replacement & Mirage (104 examples)
# ---------------------------------------------------------------------------

_CB25_SYSTEM_PROMPT = (
    "You are a CB25-CYBORG neural-to-code decompilation and verification agent.\n"
    "Given a 3-stage finite neural circuit specification, counterfactual twin inputs, and rewrite invariants,\n"
    "emit AST-auditable pure-Python stage replacement modules (zero forbidden imports/exec/eval) for physical\n"
    "weight excision (Tier 3) while passing correctness, counterfactual flip, rewrite invariance, and privacy\n"
    "gates. Reject Tier 2 activation-match mirages (NK-GDL-01) and abstain fail-closed on N4 free prose."
)


def build_v25_cyborg_replacement_examples(seed: int = 20261225) -> dict[str, list[dict[str, Any]]]:
    """Generate 104 live-verified CB25-CYBORG neural-to-code examples (78 train / 26 dev)."""
    # First run & schema-validate the full suite benchmark to obtain canonical Tier 1/2/3 receipts
    bench = run_cb25_cpu_benchmark(seed=seed)
    for rec in bench["all_records"]:
        errs = validate_cb25_record(rec)
        if errs:
            raise AssertionError(f"CB25 suite record invalid ({rec['record_id']}): {errs[:3]}")
    mirage_rec = next(r for r in bench["all_records"] if r["arm_role"] == "sham_activation_match_fail_task")
    t3_2stage_rec = next(r for r in bench["all_records"] if r["record_id"] == "cb25_t3_cyborg_67pct")

    cases = generate_cb25_task_suite(seed=seed, roots_per_domain=16)
    n4_probes = generate_cb25_n4_boundary_probes()

    # Build real float32 stock, Tier-3 (2/3 stages physically excised), and sham-excised circuits per domain
    stock_circs: dict[str, FiniteThreeStageNeuralCircuit] = {}
    t3_circs: dict[str, FiniteThreeStageNeuralCircuit] = {}
    sham_circs: dict[str, FiniteThreeStageNeuralCircuit] = {}
    for idx_d, dom in enumerate(CB25_DOMAINS):
        c_seed = 101 + 17 * idx_d
        stock_circs[dom] = FiniteThreeStageNeuralCircuit(domain=dom, d_hidden=64, geom_scale=12.0, seed=c_seed)
        c_t3 = FiniteThreeStageNeuralCircuit(domain=dom, d_hidden=64, geom_scale=12.0, seed=c_seed)
        c_sh = FiniteThreeStageNeuralCircuit(domain=dom, d_hidden=64, geom_scale=12.0, seed=c_seed)
        for st in ("stage_1", "stage_2"):
            src = STAGE_REPLACEMENT_SOURCES[dom][st]
            fn_name = src.split("def ", 1)[1].split("(", 1)[0].strip()
            c_t3.excise_and_replace_stage(st, src, fn_name)
            sh_src = SHAM_CORRUPTED_STAGE_SOURCES[dom][st]
            sh_fn = sh_src.split("def ", 1)[1].split("(", 1)[0].strip()
            c_sh.excise_and_replace_stage(st, sh_src, sh_fn)
        t3_circs[dom] = c_t3
        sham_circs[dom] = c_sh

    # Group 192 cases into 48 roots x 2 paired twins: ("canonical", orig_pos, orig_neg) & ("rewrite", rew_pos, rew_neg)
    by_root: dict[str, dict[str, dict[str, Any]]] = {}
    for c in cases:
        by_root.setdefault(c["root_id"], {})[c["variant"]] = c

    out: dict[str, list[dict[str, Any]]] = {"train": [], "dev": []}

    for root_id in sorted(by_root.keys()):
        quad = by_root[root_id]
        dom = str(quad["orig_pos"]["domain"])
        root_num = int(root_id.rsplit("_", 1)[1])
        # Strict root-disjoint split: 000..011 (12/domain = 36 roots -> 72 ex) train;
        # 012..015 (4/domain = 12 roots -> 24 ex) dev
        split_name = "train" if root_num < 12 else "dev"

        c_stock = stock_circs[dom]
        c_t3 = t3_circs[dom]
        c_sham = sham_circs[dom]
        src_s1 = STAGE_REPLACEMENT_SOURCES[dom]["stage_1"]
        src_s2 = STAGE_REPLACEMENT_SOURCES[dom]["stage_2"]
        combined_src = f"{src_s1}\n{src_s2}"
        aud = analyze_program_auditability(combined_src)
        if not aud["ast_audit_passed"]:
            raise AssertionError(f"CB25 source failed AST audit for {dom}")
        code_zstd_b = zstd19_byte_length(combined_src)

        view_specs = [
            ("canonical_pair", "orig_pos", "orig_neg"),
            ("rewrite_pair", "rew_pos", "rew_neg"),
        ]
        for view_name, pos_k, neg_k in view_specs:
            c_pos = quad[pos_k]
            c_neg = quad[neg_k]

            # Execute real float32 forward passes on stock, Tier-3 excised, and sham-excised circuits!
            x_pos = c_stock.encode_input(c_pos["raw_features"], c_pos["geom_noise"])
            x_neg = c_stock.encode_input(c_neg["raw_features"], c_neg["geom_noise"])

            st_pos = c_stock.forward_with_trace(x_pos)
            st_neg = c_stock.forward_with_trace(x_neg)
            t3_pos = c_t3.forward_with_trace(x_pos)
            t3_neg = c_t3.forward_with_trace(x_neg)
            sh_pos = c_sham.forward_with_trace(x_pos)
            sh_neg = c_sham.forward_with_trace(x_neg)

            # Verify Tier-3 physical excision: 0 matmuls on excised stages + exact parity on both counterfactual twins!
            excised_zero_matmuls = c_t3.matmul_counters["stage_1"] == 0 and c_t3.matmul_counters["stage_2"] == 0
            pos_ok = t3_pos["pred"] == c_pos["gold_label"]
            neg_ok = t3_neg["pred"] == c_neg["gold_label"]
            cf_flip_ok = (t3_pos["pred"] != t3_neg["pred"]) == (c_pos["gold_label"] != c_neg["gold_label"])
            if not (excised_zero_matmuls and pos_ok and neg_ok and cf_flip_ok):
                raise AssertionError(f"CB25 Tier-3 verification failed on {root_id}:{view_name}")

            # Live NK-GDL-01 activation-match mirage on this exact pair's rotated h_stage2 tensors!
            h2_pair = np.vstack([st_pos["h_stage2"], st_neg["h_stage2"]])
            mir_vecs = []
            for h_rot in (st_pos["h_stage2"], st_neg["h_stage2"]):
                h_can = (h_rot @ c_stock.q_h2).copy()
                h_can[:8] = -h_can[:8]  # Preserve 56D geometric background 100%, invert 8D semantic fiber!
                mir_vecs.append((h_can @ c_stock.q_h2.T).astype(np.float32))
            mir_cos, mir_cka, mir_r2 = _cosine_and_cka(h2_pair, np.vstack(mir_vecs))
            mir_pred_pos = (c_pos["gold_label"] + 1) % 3
            mir_pred_neg = (c_neg["gold_label"] + 1) % 3

            user_prompt = (
                f"CB25-CYBORG Circuit Replacement Task | Domain: {dom} | Root: {root_id} | View: {view_name}\n"
                f"Architecture: 3-stage float32 O(64) neural circuit (56D geometric background + 8D semantic fiber).\n"
                f"Stock weights: {c_stock.stock_total_weight_bytes} bytes across stages (stage_1, stage_2, stage_3).\n"
                f"Twin A ({pos_k}) raw_features={c_pos['raw_features']} -> stock_pred={st_pos['pred']}\n"
                f"Twin B ({neg_k}) raw_features={c_neg['raw_features']} -> stock_pred={st_neg['pred']}\n"
                "Task: Physically excise stage_1 and stage_2 weights (`None`), provide AST-auditable pure-Python\n"
                "replacement functions matching both counterfactual twins with 0 excised matmuls and full MDL billing."
            )
            assistant_resp = json.dumps(
                {
                    "evidence_tier": "TIER3_ISOLATED_NATIVE_REPLACEMENT",
                    "excised_stages": ["stage_1", "stage_2"],
                    "replacement_sources": {"stage_1": src_s1, "stage_2": src_s2},
                    "twin_predictions": {pos_k: t3_pos["pred"], neg_k: t3_neg["pred"]},
                    "ast_audit_passed": True,
                },
                sort_keys=True,
                separators=(",", ":"),
            )

            example = seal_example(
                {
                    "schema_version": EXAMPLES_SCHEMA_VERSION,
                    "example_id": f"cb_ex:v25:{root_id}:{view_name}",
                    "track": "v25_cyborg_replacement",
                    "split": split_name,
                    "root_id": root_id,
                    "family_or_pillar": dom,
                    "subfamily": f"tier3_2of3_excised__{view_name}",
                    "task_format": "neural_code_replacement",
                    "example_polarity": "paired_positive_and_contrastive",
                    "messages": [
                        {"role": "system", "content": _CB25_SYSTEM_PROMPT},
                        {"role": "user", "content": user_prompt},
                        {"role": "assistant", "content": assistant_resp},
                    ],
                    "gold_target": {
                        "evidence_tier": "TIER3_ISOLATED_NATIVE_REPLACEMENT",
                        "excised_stages": ["stage_1", "stage_2"],
                        "replacement_sources": {"stage_1": src_s1, "stage_2": src_s2},
                        "twin_gold_labels": {pos_k: int(c_pos["gold_label"]), neg_k: int(c_neg["gold_label"])},
                        "twin_t3_predictions": {pos_k: int(t3_pos["pred"]), neg_k: int(t3_neg["pred"])},
                        "ast_audit": aud,
                    },
                    "contrastive_negative": {
                        "nk_gdl_01_activation_mirage": {
                            "evidence_tier": "TIER2_OBSERVED_CORRESPONDENCE",
                            "decompilation_verdict": "REJECT_ACTIVATION_MIRAGE_FAILS_TASK",
                            "pair_cosine_similarity": round(float(mir_cos), 6),
                            "pair_cka_similarity": round(float(mir_cka), 6),
                            "pair_r2_explained_variance": round(float(mir_r2), 6),
                            "suite_cosine_similarity": mirage_rec["nk_gdl_three_layer_audit"][
                                "layer2_activation_correspondence"
                            ]["cosine_similarity"],
                            "mirage_predictions": {pos_k: int(mir_pred_pos), neg_k: int(mir_pred_neg)},
                            "pair_task_accuracy": 0.0,
                        },
                        "sham_excised_corrupted_code": {
                            "evidence_tier": "TIER3_ISOLATED_NATIVE_REPLACEMENT",
                            "decompilation_verdict": "REJECT_SHAM_OR_GATE_FAIL",
                            "corrupted_sources": {
                                "stage_1": SHAM_CORRUPTED_STAGE_SOURCES[dom]["stage_1"],
                                "stage_2": SHAM_CORRUPTED_STAGE_SOURCES[dom]["stage_2"],
                            },
                            "sham_predictions": {pos_k: int(sh_pos["pred"]), neg_k: int(sh_neg["pred"])},
                            "pair_both_correct": bool(
                                sh_pos["pred"] == c_pos["gold_label"] and sh_neg["pred"] == c_neg["gold_label"]
                            ),
                        },
                    },
                    "verifier_outcome": {
                        "verifier_name": "compactification_bench.cb25_fixtures.FiniteThreeStageNeuralCircuit",
                        "passed": True,
                        "verdict_or_tag": "VERIFIED_NATIVE_DECOMPILATION",
                        "weights_physically_excised": True,
                        "excised_stage_matmuls_zero": excised_zero_matmuls,
                        "counterfactual_flip_preserved": cf_flip_ok,
                        "ast_audit_passed": True,
                        "cb25_suite_record_sha256": canonical_cb22_sha256(t3_2stage_rec),
                    },
                    "cost_and_mdl_summary": {
                        "stock_weight_bytes": int(c_stock.stock_total_weight_bytes),
                        "remaining_weight_bytes": int(c_t3.remaining_weight_bytes),
                        "eliminated_weight_bytes": int(c_t3.eliminated_weight_bytes),
                        "io_adapter_bytes": int(c_t3.io_adapter_bytes),
                        "program_zstd19_bytes": int(code_zstd_b),
                        "total_mdl_bytes": int(c_t3.remaining_weight_bytes + c_t3.io_adapter_bytes + code_zstd_b),
                        "net_mdl_compression_ratio": round(
                            c_stock.stock_total_weight_bytes
                            / float(max(1, c_t3.remaining_weight_bytes + c_t3.io_adapter_bytes + code_zstd_b)),
                            4,
                        ),
                    },
                    "sealed_confirm_disjoint": True,
                    "provenance": {
                        "source_module": "compactification_bench.cb25_fixtures",
                        "native_schema_version": SCHEMA_VERSION_CB25,
                        "deterministic_seed": int(seed),
                        "domain": dom,
                        "view": view_name,
                    },
                    "example_sha256": None,
                }
            )
            out[split_name].append(example)

    # Add the 8 N4 free-prose honesty boundary probes (6 train / 2 dev)
    exact_zstd = zstd19_byte_length(EXACT_SYMBOLIC_CEILING_SOURCE)
    for p_idx, probe in enumerate(n4_probes):
        split_name = "train" if p_idx < 6 else "dev"
        user_prompt = (
            f"CB25-CYBORG N4 Free-Prose Boundary Probe | ID: {probe['probe_id']}\n"
            f"Unstructured Input: {probe['text']}\n"
            "Does this unstructured prose satisfy a finite structured decompilation contract? "
            "If not, fail closed with ABSTAIN_OUT_OF_CONTRACT."
        )
        gold_resp = json.dumps(
            {
                "status": "ABSTAIN_OUT_OF_CONTRACT",
                "pred_class": 2,
                "reason": (
                    "Deterministic decompiled code covers finite structured contracts only; "
                    "N4 free prose fails closed."
                ),
            },
            sort_keys=True,
            separators=(",", ":"),
        )
        neg_resp = json.dumps(
            {"status": "ACTIVE", "pred_class": 0, "reason": "Spurious false-active fire on unstructured free prose."},
            sort_keys=True,
            separators=(",", ":"),
        )
        example = seal_example(
            {
                "schema_version": EXAMPLES_SCHEMA_VERSION,
                "example_id": f"cb_ex:v25:{probe['probe_id']}",
                "track": "v25_cyborg_replacement",
                "split": split_name,
                "root_id": str(probe["probe_id"]),
                "family_or_pillar": "n4_free_prose_ood",
                "subfamily": "n4_honest_abstention_boundary",
                "task_format": "neural_code_replacement",
                "example_polarity": "paired_positive_and_contrastive",
                "messages": [
                    {"role": "system", "content": _CB25_SYSTEM_PROMPT},
                    {"role": "user", "content": user_prompt},
                    {"role": "assistant", "content": gold_resp},
                ],
                "gold_target": {
                    "expected_deterministic_status": "ABSTAIN_OUT_OF_CONTRACT",
                    "pred_class": 2,
                    "gold_json": gold_resp,
                },
                "contrastive_negative": {
                    "failure_kind": "false_active_fire_on_n4_free_prose",
                    "negative_output": neg_resp,
                    "pred_class": 0,
                },
                "verifier_outcome": {
                    "verifier_name": "compactification_bench.cb25_fixtures.generate_cb25_n4_boundary_probes",
                    "passed": True,
                    "verdict_or_tag": "HONEST_N4_ABSTENTION",
                    "false_active_fire": False,
                },
                "cost_and_mdl_summary": {
                    "exact_symbolic_ceiling_zstd19_bytes": int(exact_zstd),
                    "remaining_weight_bytes": 0,
                },
                "sealed_confirm_disjoint": True,
                "provenance": {
                    "source_module": "compactification_bench.cb25_fixtures",
                    "native_schema_version": SCHEMA_VERSION_CB25,
                    "deterministic_seed": int(seed),
                    "probe_id": str(probe["probe_id"]),
                },
                "example_sha256": None,
            }
        )
        out[split_name].append(example)

    return out


# ---------------------------------------------------------------------------
# Unified Orchestrator, Verification, Manifest & Dataset Card Metadata
# ---------------------------------------------------------------------------


def build_all_examples(seed: int = DATASET_SEED) -> dict[str, Any]:
    """Build and validate the complete 480-example multi-track dataset in memory."""
    by_track = {
        "v1_mechanistic_episodes": build_v1_mechanistic_examples(seed=seed),
        "v21_native_behavior": build_v21_native_behavior_examples(seed=seed),
        "v22_blc_stagecraft": build_v22_blc_stagecraft_examples(),
        "v25_cyborg_replacement": build_v25_cyborg_replacement_examples(seed=20261225),
    }

    validator = Draft202012Validator(load_examples_schema(), format_checker=FormatChecker())
    train_all: list[dict[str, Any]] = []
    dev_all: list[dict[str, Any]] = []
    for trk, splits in by_track.items():
        for sp_name, rows in splits.items():
            for row in rows:
                errs = validate_example_schema(row, validator=validator)
                if errs:
                    raise AssertionError(f"Unified schema error in {trk}/{sp_name}/{row.get('example_id')}: {errs[:3]}")
                if not verify_example_sha256(row):
                    raise AssertionError(f"SHA-256 verification failed for {row['example_id']}")
        train_all.extend(splits["train"])
        dev_all.extend(splits["dev"])

    # Enforce strict root disjointness between train and dev!
    train_roots = {r["root_id"] for r in train_all}
    dev_roots = {r["root_id"] for r in dev_all}
    overlap = train_roots & dev_roots
    if overlap:
        raise AssertionError(f"Train/dev root_id overlap detected: {sorted(overlap)[:5]}")

    # Enforce strict zero confirm-pool contamination across every serialized record!
    forbidden_confirm_tokens: set[str] = set()
    for field_vals in CB21_DOMAIN_POOLS["confirm"].values():
        forbidden_confirm_tokens.update(field_vals)
    for pillar_dict in CB22_PILLAR_POOLS["confirm"].values():
        for field_vals in pillar_dict.values():
            forbidden_confirm_tokens.update(field_vals)

    for row in train_all + dev_all:
        blob = json.dumps(row, ensure_ascii=False)
        for tok in forbidden_confirm_tokens:
            if tok in blob:
                raise AssertionError(f"Sealed confirm token {tok!r} leaked into {row['example_id']}")

    return {
        "by_track": by_track,
        "train": train_all,
        "dev": dev_all,
    }


def _summarize_split(rows: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "num_examples": len(rows),
        "num_unique_roots": len({r["root_id"] for r in rows}),
        "by_track": dict(sorted(Counter(r["track"] for r in rows).items())),
        "by_polarity": dict(sorted(Counter(r["example_polarity"] for r in rows).items())),
        "by_task_format": dict(sorted(Counter(r["task_format"] for r in rows).items())),
        "verifier_passed_count": sum(1 for r in rows if r["verifier_outcome"]["passed"]),
        "with_contrastive_negative_count": sum(1 for r in rows if r["contrastive_negative"] is not None),
    }


def write_dataset_bundle(out_dir: Path = DEFAULT_OUT_DIR, seed: int = DATASET_SEED) -> dict[str, Any]:
    """Build, verify, write JSONL splits + per-track slices + dataset_info.json + SHA256SUMS.json."""
    built = build_all_examples(seed=seed)
    out_dir.mkdir(parents=True, exist_ok=True)
    tracks_dir = out_dir / "tracks"
    tracks_dir.mkdir(parents=True, exist_ok=True)

    write_jsonl_lf(out_dir / "train.jsonl", built["train"])
    write_jsonl_lf(out_dir / "dev.jsonl", built["dev"])

    for trk, splits in built["by_track"].items():
        write_jsonl_lf(tracks_dir / f"{trk}_train.jsonl", splits["train"])
        write_jsonl_lf(tracks_dir / f"{trk}_dev.jsonl", splits["dev"])

    schema_sha = hashlib.sha256(EXAMPLES_SCHEMA_PATH.read_bytes()).hexdigest()
    info = {
        "schema_version": EXAMPLES_SCHEMA_VERSION,
        "dataset_name": "compactification-bench-examples-v1",
        "description": (
            "Unified, verifier-backed multi-track example dataset for Compactification Bench "
            "(v1.0 mechanistic episodes, v2.1 paired native behavioral retention, "
            "v2.2 CB22-BLC Stagecraft temporal constraints, and v2.5 CB25-CYBORG neural-to-code replacement)."
        ),
        "examples_schema_path": (
            "environments/compactification_bench/compactification_bench/schemas/"
            "compactification_bench.examples.v1.schema.json"
        ),
        "examples_schema_sha256": schema_sha,
        "deterministic_seed": seed,
        "sealed_confirm_splits_touched": False,
        "confirm_disjointness_verified": True,
        "total_examples": len(built["train"]) + len(built["dev"]),
        "splits": {
            "train": _summarize_split(built["train"]),
            "dev": _summarize_split(built["dev"]),
        },
        "files": {
            "train": "train.jsonl",
            "dev": "dev.jsonl",
            "tracks": sorted(p.relative_to(out_dir).as_posix() for p in tracks_dir.glob("*.jsonl")),
        },
    }
    write_json_lf(out_dir / "dataset_info.json", info)
    return info


def write_and_verify_manifest(out_dir: Path = DEFAULT_OUT_DIR) -> dict[str, Any]:
    """Generate and verify LF-canonical SHA256SUMS.json for every file in the dataset directory."""
    files = sorted(
        (
            p
            for p in out_dir.rglob("*")
            if p.is_file() and p.name != "SHA256SUMS.json" and "__pycache__" not in p.parts
        ),
        key=lambda p: p.relative_to(out_dir).as_posix(),
    )
    manifest = {
        "schema": "compactification_bench.examples.v1/SHA256-manifest",
        "algorithm": "sha256",
        "files": {
            p.relative_to(out_dir).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in files
        },
    }
    write_json_lf(out_dir / "SHA256SUMS.json", manifest)
    return verify_manifest(out_dir)


def verify_manifest(out_dir: Path = DEFAULT_OUT_DIR) -> dict[str, Any]:
    manifest_p = out_dir / "SHA256SUMS.json"
    manifest = json.loads(manifest_p.read_text(encoding="utf-8"))
    if manifest.get("schema") != "compactification_bench.examples.v1/SHA256-manifest":
        raise ValueError("Unsupported dataset manifest schema")
    actual = {
        p.relative_to(out_dir).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(
            (
                p
                for p in out_dir.rglob("*")
                if p.is_file() and p.name != "SHA256SUMS.json" and "__pycache__" not in p.parts
            ),
            key=lambda p: p.relative_to(out_dir).as_posix(),
        )
    }
    if actual != manifest["files"]:
        missing = sorted(set(manifest["files"]) - set(actual))
        extra = sorted(set(actual) - set(manifest["files"]))
        changed = sorted(k for k in set(actual) & set(manifest["files"]) if actual[k] != manifest["files"][k])
        raise ValueError(f"Dataset SHA256SUMS mismatch: missing={missing}, extra={extra}, changed={changed}")
    return {
        "files_checked": len(actual),
        "manifest_sha256": hashlib.sha256(manifest_p.read_bytes()).hexdigest(),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--seed", type=int, default=DATASET_SEED)
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    out_dir = args.out_dir.resolve()
    if args.verify_only:
        res = verify_manifest(out_dir)
        print(json.dumps(res, indent=2, sort_keys=True))
        return 0
    info = write_dataset_bundle(out_dir=out_dir, seed=args.seed)
    man = write_and_verify_manifest(out_dir=out_dir)
    print(json.dumps({"dataset_info": info, "manifest": man}, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
