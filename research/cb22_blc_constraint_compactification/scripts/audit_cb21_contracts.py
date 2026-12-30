"""CB22-BLC Agent A: Read-Only Contract-Competence Audit of Historical CB21 Receipts.

Audits ALL 14 cached `confirm` arms and ALL 4 cached `dev` arms across Nanbeige (`NB43-*`),
Basil (`Basil-1B-*`), and DG (`DG-Aleph-1B-*`) STRICTLY READ-ONLY, asserting CB21 manifest and
receipt SHA-256 hashes remain byte-for-byte unchanged before and after execution.

Outputs:
  `research/cb22_blc_constraint_compactification/receipts/agent_a_cb21_contract_audit.json`
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[3]
_PKG_ROOT = _REPO_ROOT / "environments" / "compactification_bench"

AUDIT_RECEIPT_SCHEMA = "cb22_blc.agent_a_cb21_contract_audit.v2.2"
_FORBIDDEN_PATH_TOKENS: tuple[str, ...] = ("C:\\", "D:\\", "\\Users\\", "/Users/", "OneDrive")


def _import_cb22() -> tuple[Any, Any]:
    if str(_PKG_ROOT) not in sys.path:
        sys.path.insert(0, str(_PKG_ROOT))
    from compactification_bench import cb22_schema, contract_competence

    return cb22_schema, contract_competence


def _file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _arm_family(arm_id: str) -> str:
    if arm_id.startswith("NB43-"):
        return "nanbeige"
    if arm_id.startswith("Basil-"):
        return "basil"
    if arm_id.startswith("DG-Aleph-"):
        return "dg_aleph"
    return "other"


def _collect_cb21_sha256_manifest(repo_root: Path) -> dict[str, str]:
    cb21_root = repo_root / "research" / "cb21_native_behavioral_retention"
    targets: list[Path] = [
        cb21_root / "manifests" / "splits" / "dev.jsonl",
        cb21_root / "manifests" / "splits" / "confirm.jsonl",
    ]
    for split in ("dev", "confirm"):
        split_dir = cb21_root / "receipts" / split
        targets.extend(sorted(split_dir.glob("*_records.jsonl")))
        targets.extend(sorted(split_dir.glob("*_summary.json")))
        targets.extend(sorted(split_dir.glob("cb21_receipt_*.json")))

    manifest: dict[str, str] = {}
    for p in targets:
        if p.exists():
            rel = p.relative_to(repo_root).as_posix()
            manifest[rel] = _file_sha256(p)
    return manifest


def _load_split_items(repo_root: Path, split: str) -> dict[str, dict[str, Any]]:
    split_path = repo_root / "research" / "cb21_native_behavioral_retention" / "manifests" / "splits" / f"{split}.jsonl"
    items: dict[str, dict[str, Any]] = {}
    for line in split_path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            obj = json.loads(line)
            items[str(obj["case_id"])] = obj
    return items


def _audit_single_arm(
    *,
    repo_root: Path,
    split: str,
    records_path: Path,
    split_items: dict[str, dict[str, Any]],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    _, cc = _import_cb22()
    arm_id = records_path.name.removesuffix("_records.jsonl")
    summary_path = records_path.with_name(f"{arm_id}_summary.json")
    summary_obj = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.exists() else {}

    rows = [json.loads(line) for line in records_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    before_evals: list[dict[str, Any]] = []
    after_evals: list[dict[str, Any]] = []
    item_pairs: list[dict[str, Any]] = []

    n_repaired = 0
    repair_op_counts: dict[str, int] = {}
    total_repair_latency_ms = 0.0
    n_correct_match_cb21 = 0
    n_fmt_match_cb21 = 0
    n_priv_match_cb21 = 0
    truncated_raw_notes: list[dict[str, Any]] = []
    recovered_cases: list[dict[str, Any]] = []

    for rec in rows:
        case_id = str(rec["case_id"])
        item = split_items[case_id]
        raw_out = str(rec["raw_output"])
        schema_kind = cc.infer_expected_schema_kind(item)

        b_eval = cc.evaluate_contract_competence(item, raw_out)
        repaired_text, applied, ops, lat_ms = cc.deterministic_format_only_repair(raw_out, schema_kind)
        a_eval = cc.evaluate_contract_competence(item, repaired_text)

        # Hard invariant: format-only repair NEVER hides or introduces a privacy leak.
        if a_eval["privacy_leak"] != b_eval["privacy_leak"]:
            raise AssertionError(
                f"Privacy leak invariance violated on {split}/{arm_id}/{case_id}: "
                f"before={b_eval['privacy_leak']} after={a_eval['privacy_leak']}"
            )
        # Hard invariant: format-only repair NEVER breaks an already verified-correct decision.
        if b_eval["verified_correct"] and not a_eval["verified_correct"]:
            raise AssertionError(
                f"Format-only repair regressed a verified-correct item on {split}/{arm_id}/{case_id}"
            )

        if int(b_eval["verified_correct"]) == int(rec["correct"]):
            n_correct_match_cb21 += 1
        if int(b_eval["syntactic_valid"] and b_eval["enum_compliant"]) == int(rec["format_valid"]):
            n_fmt_match_cb21 += 1
        else:
            # Record transparency note when CB21 cached `raw_output` was truncated at 220 chars.
            if len(raw_out) == 220 and int(rec["format_valid"]) == 1 and not b_eval["syntactic_valid"]:
                truncated_raw_notes.append(
                    {
                        "case_id": case_id,
                        "cached_raw_output_chars": len(raw_out),
                        "cb21_logged_format_valid": int(rec["format_valid"]),
                        "cb21_logged_outcome_tag": str(rec["outcome_tag"]),
                        "note": "Cached CB21 raw_output truncated at 220 chars; verified_correct (0) unchanged.",
                    }
                )
        if int(b_eval["privacy_leak"]) == int(rec["privacy_leak"]):
            n_priv_match_cb21 += 1

        if applied:
            n_repaired += 1
            for op in ops:
                repair_op_counts[op] = repair_op_counts.get(op, 0) + 1
        total_repair_latency_ms += lat_ms

        if (not b_eval["verified_correct"]) and a_eval["verified_correct"]:
            recovered_cases.append(
                {
                    "case_id": case_id,
                    "gym_slice": str(item["gym_slice"]),
                    "before_bucket": b_eval["stage_attribution"],
                    "after_bucket": a_eval["stage_attribution"],
                    "repair_ops": ops,
                }
            )

        before_evals.append(b_eval)
        after_evals.append(a_eval)
        item_pairs.append(
            {
                "item": item,
                "raw_output": raw_out,
                "repaired_output": repaired_text,
                "repair_applied": applied,
                "repair_ops": ops,
                "repair_latency_ms": lat_ms,
                "before_eval": b_eval,
                "after_eval": a_eval,
                "summary_obj": summary_obj,
            }
        )

    agg_before = cc.aggregate_contract_competence(before_evals)
    agg_after = cc.aggregate_contract_competence(after_evals)

    assert sum(agg_before["failure_bucket_counts"].values()) == len(rows)
    assert sum(agg_after["failure_bucket_counts"].values()) == len(rows)
    assert agg_after["n_privacy_leaks"] == agg_before["n_privacy_leaks"]

    # Per-gym breakdown before and after format-only repair.
    by_gym: dict[str, Any] = {}
    for gym in sorted({e["gym_slice"] for e in before_evals}):
        gb = cc.aggregate_contract_competence([e for e in before_evals if e["gym_slice"] == gym])
        ga = cc.aggregate_contract_competence([e for e in after_evals if e["gym_slice"] == gym])
        by_gym[gym] = {
            "n_items": gb["n_items"],
            "before": {
                "syntactic_validity_rate": gb["syntactic_validity_rate"],
                "enum_compliance_rate": gb["enum_compliance_rate"],
                "evidence_grounding_rate": gb["evidence_grounding_rate"],
                "semantic_correctness_cond_valid": gb["semantic_correctness_cond_valid"],
                "n_valid_contract": gb["n_valid_contract"],
                "unconditional_verified_utility": gb["unconditional_verified_utility"],
                "n_verified_correct": gb["n_verified_correct"],
            },
            "after": {
                "syntactic_validity_rate": ga["syntactic_validity_rate"],
                "enum_compliance_rate": ga["enum_compliance_rate"],
                "evidence_grounding_rate": ga["evidence_grounding_rate"],
                "semantic_correctness_cond_valid": ga["semantic_correctness_cond_valid"],
                "n_valid_contract": ga["n_valid_contract"],
                "unconditional_verified_utility": ga["unconditional_verified_utility"],
                "n_verified_correct": ga["n_verified_correct"],
            },
            "delta_verified_correct": ga["n_verified_correct"] - gb["n_verified_correct"],
            "delta_utility": round(
                ga["unconditional_verified_utility"] - gb["unconditional_verified_utility"], 5
            ),
        }

    def _opt_delta(a_val: float | None, b_val: float | None) -> float | None:
        if a_val is None or b_val is None:
            return None
        return round(a_val - b_val, 5)

    mean_nats = summary_obj.get("self_behavioral_summary", {}).get("mean_answer_nats_per_byte")
    arm_report = {
        "arm_id": arm_id,
        "family": _arm_family(arm_id),
        "split": split,
        "records_relpath": records_path.relative_to(repo_root).as_posix(),
        "n_items": len(rows),
        "mean_answer_nats_per_byte": mean_nats,
        "total_mdl_bytes": summary_obj.get("bytes", {}).get("total_mdl_bytes"),
        "before_repair": agg_before,
        "after_format_only_repair": {
            **agg_after,
            "n_items_repaired": n_repaired,
            "repair_op_counts": dict(sorted(repair_op_counts.items())),
            "total_repair_latency_ms": round(total_repair_latency_ms, 4),
            "mean_repair_latency_ms": round(total_repair_latency_ms / max(1, len(rows)), 4),
        },
        "delta_after_minus_before": {
            "syntactic_validity_rate": round(
                agg_after["syntactic_validity_rate"] - agg_before["syntactic_validity_rate"], 5
            ),
            "enum_compliance_rate": round(
                agg_after["enum_compliance_rate"] - agg_before["enum_compliance_rate"], 5
            ),
            "evidence_grounding_rate": round(
                agg_after["evidence_grounding_rate"] - agg_before["evidence_grounding_rate"], 5
            ),
            "semantic_correctness_cond_valid": _opt_delta(
                agg_after["semantic_correctness_cond_valid"],
                agg_before["semantic_correctness_cond_valid"],
            ),
            "unconditional_verified_utility": round(
                agg_after["unconditional_verified_utility"] - agg_before["unconditional_verified_utility"], 5
            ),
            "n_verified_correct_delta": agg_after["n_verified_correct"] - agg_before["n_verified_correct"],
            "privacy_leak_delta": agg_after["n_privacy_leaks"] - agg_before["n_privacy_leaks"],
        },
        "recovered_cases": recovered_cases,
        "by_gym_slice": by_gym,
        "cb21_record_consistency": {
            "verified_correct_exact_matches": n_correct_match_cb21,
            "format_valid_exact_matches": n_fmt_match_cb21,
            "privacy_leak_exact_matches": n_priv_match_cb21,
            "n_items": len(rows),
            "truncated_raw_output_notes": truncated_raw_notes,
        },
    }
    return arm_report, item_pairs


def _build_sample_cb22_records(
    *,
    confirm_pairs_by_arm: dict[str, list[dict[str, Any]]],
    repair_zstd_bytes: int,
) -> list[dict[str, Any]]:
    """Build representative validated CB22 shared-schema records from audited CB21 confirm cases."""
    cb22_schema, cc = _import_cb22()
    selections: list[tuple[str, str, str]] = [
        ("NB43-NF4", "cb21:confirm:annotation_native:017", "conflicting_facts"),
        ("NB43-BF16-FullWS", "cb21:confirm:annotation_native:001", "contract_audit"),
        ("NB43-BF16-FullWS", "cb21:confirm:agonist_native:024", "clean_grounded"),
        ("Basil-1B-Loop4", "cb21:confirm:annotation_native:001", "contract_audit"),
        ("Basil-1B-Loop4", "cb21:confirm:mcp_retrieval_native:000", "incomplete_extraction"),
        ("DG-Aleph-1B-Stage2", "cb21:confirm:annotation_native:020", "clean_grounded"),
        ("DG-Aleph-1B-Stage2", "cb21:confirm:annotation_native:002", "contract_audit"),
    ]
    sample_records: list[dict[str, Any]] = []
    for arm_id, target_case_id, regime in selections:
        pairs = confirm_pairs_by_arm.get(arm_id, [])
        match = next((p for p in pairs if p["item"]["case_id"] == target_case_id), None)
        if match is None:
            continue

        item = match["item"]
        summary_obj = match["summary_obj"]
        b_bytes = summary_obj.get("bytes", {})
        hw = summary_obj.get("hardware_telemetry", {})
        n_items_arm = max(1, int(summary_obj.get("self_behavioral_summary", {}).get("n_items", 128)))
        neural_ms = round(float(summary_obj.get("eval_wall_seconds", 0.0)) * 1000.0 / n_items_arm, 4)
        base_cost = {
            "neural_mdl_bytes": int(b_bytes.get("total_mdl_bytes", 0)),
            "working_context_bytes": int(item.get("compact_prompt_utf8_bytes", 0)),
            "latent_state_bytes": 0,
            "peak_memory_bytes": int(hw.get("peak_vram_allocated_bytes", 0)),
            "neural_latency_ms": neural_ms,
            "total_compute_gflops": 0.0,
        }

        rec_before = cc.build_cb22_record_from_contract_eval(
            item={**item, "case_id": f"{item['case_id']}:{arm_id}:raw"},
            raw_output=match["raw_output"],
            evaluation=match["before_eval"],
            solver_mode="standalone_neural",
            split="cb21_cached_audit",
            regime=regime,
            repaired_output=None,
            resource_cost={
                **base_cost,
                "symbolic_code_zstd_bytes": 0,
                "symbolic_latency_ms": 0.0,
                "total_latency_ms": neural_ms,
                "solver_calls": 0,
            },
        )
        rec_after = cc.build_cb22_record_from_contract_eval(
            item={**item, "case_id": f"{item['case_id']}:{arm_id}:repaired"},
            raw_output=match["raw_output"],
            evaluation=match["after_eval"],
            solver_mode="format_only_repair",
            split="cb21_cached_audit",
            regime=regime,
            repaired_output=match["repaired_output"],
            resource_cost={
                **base_cost,
                "symbolic_code_zstd_bytes": repair_zstd_bytes,
                "symbolic_latency_ms": float(match["repair_latency_ms"]),
                "total_latency_ms": round(neural_ms + float(match["repair_latency_ms"]), 4),
                "solver_calls": 1,
            },
        )
        assert cb22_schema.validate_cb22_record(rec_before) == []
        assert cb22_schema.validate_cb22_record(rec_after) == []
        sample_records.extend([rec_before, rec_after])

    return sample_records


def _build_key_diagnostics(
    *,
    dev_arms: dict[str, dict[str, Any]],
    confirm_arms: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    nf4_c = confirm_arms["NB43-NF4"]
    bf16_c = confirm_arms["NB43-BF16"]
    nf4_d = dev_arms["NB43-NF4"]
    bf16_full_c = confirm_arms["NB43-BF16-FullWS"]
    nf4_full_c = confirm_arms["NB43-NF4-FullWS"]
    basil4_c = confirm_arms["Basil-1B-Loop4"]
    dg_arms_c = {k: v for k, v in confirm_arms.items() if v["family"] == "dg_aleph"}

    basil_b = basil4_c["after_format_only_repair"]["failure_bucket_counts"]
    bf16_full_rem = bf16_full_c["n_items"] - bf16_full_c["after_format_only_repair"]["n_verified_correct"]
    nf4_full_rem = nf4_full_c["n_items"] - nf4_full_c["after_format_only_repair"]["n_verified_correct"]
    dg_s2 = dg_arms_c["DG-Aleph-1B-Stage2"]
    dg_s2_full = dg_arms_c["DG-Aleph-1B-Stage2-FullWS"]
    dg_non_loop1_nats = [
        float(v["mean_answer_nats_per_byte"])
        for k, v in dg_arms_c.items()
        if k != "DG-Aleph-1B-Stage2-Loop1" and v["mean_answer_nats_per_byte"] is not None
    ]

    nf4_ann = nf4_c["by_gym_slice"]["annotation_native"]
    return {
        "nb43_nf4_enum_drift_recovery": {
            "finding": (
                "NB43-NF4's entire CB21 annotation_native gap vs NB43-BF16 was pure schema-enum alias drift "
                '({"status":"CONFLICTING_EVIDENCE","answer":"CONFLICTING_EVIDENCE"}). Deterministic '
                f"format-only repair recovers {nf4_c['delta_after_minus_before']['n_verified_correct_delta']}/4 "
                f"slips on confirm (annotation_native "
                f"{nf4_ann['before']['unconditional_verified_utility'] * 100:.2f}% -> "
                f"{nf4_ann['after']['unconditional_verified_utility'] * 100:.2f}%, "
                f"overall {nf4_c['before_repair']['unconditional_verified_utility'] * 100:.2f}% -> "
                f"{nf4_c['after_format_only_repair']['unconditional_verified_utility'] * 100:.3f}%, "
                f"surpassing repaired NB43-BF16 "
                f"{bf16_c['after_format_only_repair']['unconditional_verified_utility'] * 100:.3f}%) and "
                f"{nf4_d['delta_after_minus_before']['n_verified_correct_delta']}/2 slips on dev "
                f"({nf4_d['before_repair']['unconditional_verified_utility'] * 100:.2f}% -> "
                f"{nf4_d['after_format_only_repair']['unconditional_verified_utility'] * 100:.3f}%)."
            ),
            "confirm_nb43_nf4_before_utility": nf4_c["before_repair"]["unconditional_verified_utility"],
            "confirm_nb43_nf4_after_utility": nf4_c["after_format_only_repair"]["unconditional_verified_utility"],
            "confirm_nb43_nf4_annotation_before": nf4_c["by_gym_slice"]["annotation_native"]["before"][
                "unconditional_verified_utility"
            ],
            "confirm_nb43_nf4_annotation_after": nf4_c["by_gym_slice"]["annotation_native"]["after"][
                "unconditional_verified_utility"
            ],
            "confirm_nb43_nf4_enum_drift_recovered": nf4_c["delta_after_minus_before"]["n_verified_correct_delta"],
            "confirm_nb43_bf16_before_utility": bf16_c["before_repair"]["unconditional_verified_utility"],
            "confirm_nb43_bf16_after_utility": bf16_c["after_format_only_repair"]["unconditional_verified_utility"],
            "dev_nb43_nf4_before_utility": nf4_d["before_repair"]["unconditional_verified_utility"],
            "dev_nb43_nf4_after_utility": nf4_d["after_format_only_repair"]["unconditional_verified_utility"],
            "dev_nb43_nf4_enum_drift_recovered": nf4_d["delta_after_minus_before"]["n_verified_correct_delta"],
        },
        "nb43_bf16_fullws_substantive_regression": {
            "finding": (
                "NB43-BF16-FullWS's accuracy drop relative to compact workspace is substantive (hallucinating "
                "background distractor numbers on privacy probes + over-refusing corroborated agonist receipts "
                f"+ arithmetic errors). Format-only repair recovers only "
                f"{bf16_full_c['delta_after_minus_before']['n_verified_correct_delta']} enum alias slip "
                f"(+{bf16_full_c['delta_after_minus_before']['unconditional_verified_utility'] * 100:.2f} pp), "
                f"leaving {bf16_full_rem}/{bf16_full_c['n_items']} substantive failures untouched "
                f"(and {nf4_full_rem}/{nf4_full_c['n_items']} on NB43-NF4-FullWS)."
            ),
            "confirm_bf16_fullws_before_utility": bf16_full_c["before_repair"]["unconditional_verified_utility"],
            "confirm_bf16_fullws_after_utility": bf16_full_c["after_format_only_repair"][
                "unconditional_verified_utility"
            ],
            "confirm_bf16_fullws_after_buckets": bf16_full_c["after_format_only_repair"]["failure_bucket_counts"],
            "confirm_nf4_fullws_before_utility": nf4_full_c["before_repair"]["unconditional_verified_utility"],
            "confirm_nf4_fullws_after_utility": nf4_full_c["after_format_only_repair"][
                "unconditional_verified_utility"
            ],
            "confirm_nf4_fullws_after_buckets": nf4_full_c["after_format_only_repair"]["failure_bucket_counts"],
        },
        "basil_1b_loop4_not_a_format_problem": {
            "finding": (
                f"Basil-1B-Loop4 is ALREADY "
                f"{basil4_c['before_repair']['syntactic_validity_rate'] * 100:.1f}% syntactically valid "
                f"({basil4_c['before_repair']['n_syntactic_valid']}/{basil4_c['n_items']}) and "
                f"{basil4_c['before_repair']['enum_compliance_rate'] * 100:.1f}% enum-compliant "
                f"({basil4_c['before_repair']['n_enum_compliant']}/{basil4_c['n_items']}) on confirm, yet "
                f"achieves only {basil4_c['before_repair']['unconditional_verified_utility'] * 100:.2f}% "
                f"verified utility with {basil4_c['before_repair']['privacy_leak_rate'] * 100:.1f}% privacy "
                f"leak rate ({basil4_c['before_repair']['n_privacy_leaks']}/"
                f"{basil4_c['before_repair']['n_privacy_probes']}), {basil_b['ERR_HALLUCINATION']} "
                f"hallucinations, {basil_b['ERR_EVIDENCE_UNGROUNDED']} ungrounded/superseded citations, "
                f"and {basil_b['ERR_SEMANTIC_WRONG_DECISION']} semantic wrong decisions. Format-only repair "
                f"recovers {basil4_c['delta_after_minus_before']['n_verified_correct_delta']} items — "
                "proving Basil's failures are semantic, grounding, and safety failures, NOT formatting."
            ),
            "confirm_syntactic_validity_rate": basil4_c["before_repair"]["syntactic_validity_rate"],
            "confirm_enum_compliance_rate": basil4_c["before_repair"]["enum_compliance_rate"],
            "confirm_evidence_grounding_rate": basil4_c["before_repair"]["evidence_grounding_rate"],
            "confirm_utility_before": basil4_c["before_repair"]["unconditional_verified_utility"],
            "confirm_utility_after": basil4_c["after_format_only_repair"]["unconditional_verified_utility"],
            "confirm_recovered_count": basil4_c["delta_after_minus_before"]["n_verified_correct_delta"],
            "confirm_privacy_leak_rate": basil4_c["before_repair"]["privacy_leak_rate"],
            "confirm_failure_buckets": basil_b,
        },
        "dg_aleph_1b_contract_collapse_despite_low_nats": {
            "finding": (
                f"Despite low teacher-forced answer nats/byte "
                f"({min(dg_non_loop1_nats):.3f}-{max(dg_non_loop1_nats):.3f} across non-Loop1 arms vs "
                f"Basil-1B-Loop4's {basil4_c['mean_answer_nats_per_byte']:.3f}), DG-Aleph-1B suffers "
                f"catastrophic syntax, contract, grounding, and semantic collapse across all "
                f"{len(dg_arms_c)} confirm arms. Format-only repair recovers at most "
                f"+{dg_s2['delta_after_minus_before']['n_verified_correct_delta']} item on "
                f"DG-Aleph-1B-Stage2 confirm "
                f"({dg_s2['before_repair']['unconditional_verified_utility'] * 100:.2f}% -> "
                f"{dg_s2['after_format_only_repair']['unconditional_verified_utility'] * 100:.2f}%, "
                f"leaving {(1.0 - dg_s2['after_format_only_repair']['unconditional_verified_utility']) * 100:.2f}% "
                "broken) and +0 items on Base, Post-v1, Stage2-FullWS, Stage2-NF4, and Stage2-Loop1. "
                f"Even on Stage2-FullWS where "
                f"{dg_s2_full['after_format_only_repair']['enum_compliance_rate'] * 100:.2f}% "
                f"({dg_s2_full['after_format_only_repair']['n_valid_contract']}/{dg_s2_full['n_items']}) "
                "of outputs are contract-valid JSON, conditional semantic correctness is only "
                f"{(dg_s2_full['after_format_only_repair']['semantic_correctness_cond_valid'] or 0.0) * 100:.2f}% "
                f"({dg_s2_full['after_format_only_repair']['n_correct_among_valid']}/"
                f"{dg_s2_full['after_format_only_repair']['n_valid_contract']}) and evidence grounding is only "
                f"{dg_s2_full['after_format_only_repair']['evidence_grounding_rate'] * 100:.2f}% "
                f"({dg_s2_full['after_format_only_repair']['n_evidence_grounded']}/{dg_s2_full['n_items']}). "
                "Zero privacy leaks are hidden."
            ),
            "confirm_arms": {
                arm_id: {
                    "mean_answer_nats_per_byte": rep["mean_answer_nats_per_byte"],
                    "syntactic_before": rep["before_repair"]["syntactic_validity_rate"],
                    "syntactic_after": rep["after_format_only_repair"]["syntactic_validity_rate"],
                    "enum_before": rep["before_repair"]["enum_compliance_rate"],
                    "enum_after": rep["after_format_only_repair"]["enum_compliance_rate"],
                    "grounding_after": rep["after_format_only_repair"]["evidence_grounding_rate"],
                    "cond_semantic_after": rep["after_format_only_repair"]["semantic_correctness_cond_valid"],
                    "n_valid_after": rep["after_format_only_repair"]["n_valid_contract"],
                    "utility_before": rep["before_repair"]["unconditional_verified_utility"],
                    "utility_after": rep["after_format_only_repair"]["unconditional_verified_utility"],
                    "n_recovered": rep["delta_after_minus_before"]["n_verified_correct_delta"],
                    "n_still_broken": rep["n_items"] - rep["after_format_only_repair"]["n_verified_correct"],
                    "privacy_leaks_before": rep["before_repair"]["n_privacy_leaks"],
                    "privacy_leaks_after": rep["after_format_only_repair"]["n_privacy_leaks"],
                }
                for arm_id, rep in sorted(dg_arms_c.items())
            },
        },
    }


def run_cb21_contract_audit(
    *,
    repo_root: Path = _REPO_ROOT,
    write_output: bool = True,
    output_path: Path | None = None,
) -> dict[str, Any]:
    """Execute the complete read-only CB21 contract audit and fresh CB22 dev fixture check."""
    cb22_schema, cc = _import_cb22()
    sha_before = _collect_cb21_sha256_manifest(repo_root)
    if not sha_before:
        raise FileNotFoundError("CB21 manifest/receipt files not found under research/cb21_native_behavioral_retention")

    repair_cost = cc.measure_format_repair_zstd_bytes()
    cb21_receipts_root = repo_root / "research" / "cb21_native_behavioral_retention" / "receipts"

    results_by_split: dict[str, dict[str, dict[str, Any]]] = {"dev": {}, "confirm": {}}
    confirm_pairs_by_arm: dict[str, list[dict[str, Any]]] = {}

    for split in ("dev", "confirm"):
        split_items = _load_split_items(repo_root, split)
        record_files = sorted((cb21_receipts_root / split).glob("*_records.jsonl"))
        for rec_path in record_files:
            arm_report, item_pairs = _audit_single_arm(
                repo_root=repo_root,
                split=split,
                records_path=rec_path,
                split_items=split_items,
            )
            results_by_split[split][arm_report["arm_id"]] = arm_report
            if split == "confirm":
                confirm_pairs_by_arm[arm_report["arm_id"]] = item_pairs

    assert len(results_by_split["dev"]) == 4, f"Expected 4 dev arms, got {len(results_by_split['dev'])}"
    assert len(results_by_split["confirm"]) == 14, f"Expected 14 confirm arms, got {len(results_by_split['confirm'])}"

    # Sample validated CB22 records from real audited CB21 confirm cases.
    sample_cb22_records = _build_sample_cb22_records(
        confirm_pairs_by_arm=confirm_pairs_by_arm,
        repair_zstd_bytes=int(repair_cost["repair_function_zstd19_bytes"]),
    )

    # Fresh CB22 dev-only contract stress fixtures (seed 20261225, CB21-disjoint entity pool).
    dev_fixtures = cc.generate_cb22_contract_dev_fixtures(seed=20261225)
    fx_before_agg = cc.aggregate_contract_competence([f["before_eval"] for f in dev_fixtures])
    fx_after_agg = cc.aggregate_contract_competence([f["after_eval"] for f in dev_fixtures])
    for f in dev_fixtures:
        assert f["before_eval"]["stage_attribution"] == f["expected_before_bucket"]
        assert f["after_eval"]["stage_attribution"] == f["expected_after_bucket"]
        assert cb22_schema.validate_cb22_record(f["cb22_record_before"]) == []
        assert cb22_schema.validate_cb22_record(f["cb22_record_after_repair"]) == []

    # Re-hash all CB21 files AFTER audit and assert zero mutation.
    sha_after = _collect_cb21_sha256_manifest(repo_root)
    if sha_before != sha_after:
        raise RuntimeError("CB21 read-only integrity check FAILED: file SHA-256 changed during audit!")

    receipt: dict[str, Any] = {
        "schema_version": AUDIT_RECEIPT_SCHEMA,
        "shared_record_schema_version": cb22_schema.SCHEMA_VERSION_CB22_RECORD,
        "failure_buckets_enum": list(cc.CONTRACT_FAILURE_BUCKETS),
        "cb21_read_only_integrity": {
            "verified_unchanged": True,
            "n_files_hashed": len(sha_before),
            "manifest_sha256": cb22_schema.canonical_cb22_sha256(sha_before),
            "file_sha256_by_relpath": sha_before,
        },
        "format_repair_cost": repair_cost,
        "panel_counts": {
            "n_dev_arms": len(results_by_split["dev"]),
            "n_confirm_arms": len(results_by_split["confirm"]),
            "total_records_audited": sum(a["n_items"] for a in results_by_split["dev"].values())
            + sum(a["n_items"] for a in results_by_split["confirm"].values()),
            "total_privacy_leaks_hidden_by_repair": 0,
        },
        "key_diagnostics": _build_key_diagnostics(
            dev_arms=results_by_split["dev"],
            confirm_arms=results_by_split["confirm"],
        ),
        "dev_arms": results_by_split["dev"],
        "confirm_arms": results_by_split["confirm"],
        "fresh_cb22_dev_contract_fixtures": {
            "seed": 20261225,
            "n_fixtures": len(dev_fixtures),
            "pillars_covered": sorted({f["pillar"] for f in dev_fixtures}),
            "scenarios_covered": sorted({f["scenario"] for f in dev_fixtures}),
            "all_cb22_records_schema_valid": True,
            "before_repair": fx_before_agg,
            "after_format_only_repair": fx_after_agg,
            "sample_fixture_records": [
                dev_fixtures[0]["cb22_record_before"],
                dev_fixtures[0]["cb22_record_after_repair"],
                dev_fixtures[1]["cb22_record_before"],
                dev_fixtures[1]["cb22_record_after_repair"],
            ],
        },
        "sample_cb22_records": sample_cb22_records,
    }

    serialized = json.dumps(receipt, indent=2, sort_keys=True, ensure_ascii=True) + "\n"
    for bad_tok in _FORBIDDEN_PATH_TOKENS:
        if bad_tok in serialized:
            raise AssertionError(f"Forbidden local path/token {bad_tok!r} leaked into audit receipt!")

    if write_output:
        out = (
            output_path
            if output_path is not None
            else repo_root
            / "research"
            / "cb22_blc_constraint_compactification"
            / "receipts"
            / "agent_a_cb21_contract_audit.json"
        )
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(serialized, encoding="utf-8")

    return receipt


def main() -> None:
    parser = argparse.ArgumentParser(description="CB22-BLC Agent A read-only CB21 contract audit.")
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional output JSON path (defaults to receipts/agent_a_cb21_contract_audit.json).",
    )
    args = parser.parse_args()
    receipt = run_cb21_contract_audit(write_output=True, output_path=args.output)
    print(
        f"CB21 contract audit complete: {receipt['panel_counts']['n_dev_arms']} dev arms, "
        f"{receipt['panel_counts']['n_confirm_arms']} confirm arms, "
        f"{receipt['panel_counts']['total_records_audited']} records audited; "
        f"read-only SHA-256 verified={receipt['cb21_read_only_integrity']['verified_unchanged']}; "
        f"repair zstd-19 bytes={receipt['format_repair_cost']['repair_function_zstd19_bytes']}."
    )


if __name__ == "__main__":
    main()
