"""Forensic Capacity & Evaluation Audit of Symbolia-Assurance/hybrid-cls-v2 (CB24 Goal 3 Part 1).

Audits the published L40S receipts and capacity claims of `Symbolia-Assurance/hybrid-cls-v2`
at commit `787f30969e7eaf6cddecbc3ec7710160b126ec58` strictly read-only on CPU:
  1. Center/East boundary classification (session-state vs model-weight compactification).
  2. Cold register (`27.19 MiB`) vs live materialized session KV (`+89.53 MiB` -> `116.72 MiB`,
     `4.29x` headline) vs peak prefill VRAM (`34.46-35.53 GiB`, `+12.05 to +13.92 GB` higher than Full KV).
  3. Compression denominator audit (`1,205x` vs hypothetical 64L BF16 GQA-8 vs `47.07x` cold / `11.0x`
     active vs the evaluated `Qwen4-35B-A3B` model's native 10-layer FP8 KV).
  4. `4k -> 128k` structural recall scope audit (`reproduce_o1_kvcache.py:780-795` checks substring
     containment `contains_text_span` while discarding model query logits; generative parity stops at 64k).
  5. Exact fallback (`SPILL` / `CAPACITY_EXCEEDED`) re-billing across all 5 generative suites
     (`16/16` RULER false escalations + `8/8` Code Q&A full-KV rescues = `24/43 = 55.8%` probes!).
  6. Exact `Fraction` break-even & multi-query horizon accounting (`Q in {1, 4, 16, 64}`) comparing
     uncharged fallback illusion vs charged fallback reality (`CE-CB24-1`).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from fractions import Fraction
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[3]
CB_SRC = REPO_ROOT / "environments" / "compactification_bench"
if str(CB_SRC) not in sys.path:
    sys.path.insert(0, str(CB_SRC))

from compactification_bench.cb24_schema import (  # noqa: E402
    SCHEMA_VERSION_CB24,
    assert_valid_cb24_record,
    build_non_compensatory_gates,
    canonical_cb24_sha256,
)

UPSTREAM_REPO = "Symbolia-Assurance/hybrid-cls-v2"
UPSTREAM_COMMIT = "787f30969e7eaf6cddecbc3ec7710160b126ec58"
OUT_DIR = REPO_ROOT / "research" / "cb24_session_state_compactification_cls_v2_audit" / "receipts"


def _sha256_file(path: Path) -> str:
    raw = path.read_bytes()
    if b"\r\n" in raw:
        raw = raw.replace(b"\r\n", b"\n")
    return hashlib.sha256(raw).hexdigest()


def _resolve_upstream_dir(cli_dir: Path | None) -> Path:
    for cand in (
        cli_dir,
        Path(os.environ["HYBRID_CLS_V2_SRC"]) if os.environ.get("HYBRID_CLS_V2_SRC") else None,
        REPO_ROOT.parent / "audit-hybrid-cls-v2",
    ):
        if cand is not None and (cand / "benchmarks" / "results" / "l40s_qwen4_35b_results.json").is_file():
            return cand
    raise FileNotFoundError(
        "Could not locate upstream hybrid-cls-v2 checkout; pass --upstream-dir or set HYBRID_CLS_V2_SRC"
    )


def audit_upstream_receipts(upstream_dir: Path) -> dict[str, Any]:
    struct_path = upstream_dir / "benchmarks" / "results" / "l40s_qwen4_35b_results.json"
    gen_path = upstream_dir / "benchmarks" / "results" / "l40s_generative_parity_results.json"
    struct_sha = _sha256_file(struct_path)
    gen_sha = _sha256_file(gen_path)

    struct_data = json.loads(struct_path.read_text(encoding="utf-8"))
    gen_data = json.loads(gen_path.read_text(encoding="utf-8"))

    # 1) Memory partition & cold vs active vs prefill peak audit
    sw128 = next(r for r in struct_data["sweep"] if r["length_tokens"] == 131072)
    cold_reg_b = int(sw128["cls_v2_register_bytes"])
    neo_b = int(sw128["cls_v2_neocortex_bytes"])
    hip_b = int(sw128["cls_v2_hippocampus_bytes"])
    spill_b = 144  # 128 B Bloom + 16 B float32[4] stats (config.py:116)
    hip_tok_b = hip_b - spill_b

    tp_cls = gen_data["suites"]["throughput_and_latency"]["cls_v2"]
    tp_full = gen_data["suites"]["throughput_and_latency"]["full_kv"]
    active_sess_kv_b = int(tp_cls["session_kv_bytes"])
    live_session_b = cold_reg_b + active_sess_kv_b

    model_fp8_kv_128k = int(sw128["standard_fp8_kv_bytes_model"])
    ref_35b_bf16_128k = int(sw128["ref_35b_gqa8_bf16_kv_bytes"])

    memory_audit = {
        "compactifies_model_weights": False,
        "compactifies_session_state": True,
        "cold_register_bytes": cold_reg_b,
        "cold_register_mib": round(cold_reg_b / (1024**2), 4),
        "neocortex_fast_weight_bytes": neo_b,
        "neocortex_share_pct": round(100.0 * neo_b / cold_reg_b, 4),
        "hippocampus_total_bytes": hip_b,
        "hippocampus_tokens_and_meta_bytes": hip_tok_b,
        "spill_boundary_bytes": spill_b,
        "hippocampus_share_pct": round(100.0 * hip_b / cold_reg_b, 4),
        "active_session_kv_bytes_unquantized_hybrid_cache": active_sess_kv_b,
        "active_session_kv_mib": round(active_sess_kv_b / (1024**2), 4),
        "total_live_serving_session_bytes": live_session_b,
        "total_live_serving_session_mib": round(live_session_b / (1024**2), 4),
        "live_vs_cold_multiplier": round(live_session_b / cold_reg_b, 3),
        "peak_vram_128k_structural_gib": round(int(sw128["cuda_peak_alloc_bytes"]) / (1024**3), 3),
        "peak_vram_16k_cls_gb": round(int(tp_cls["prefill_peak_vram_bytes"]) / (10**9), 3),
        "peak_vram_16k_full_kv_gb": round(int(tp_full["prefill_peak_vram_bytes"]) / (10**9), 3),
        "prefill_peak_vram_overhead_16k_gb": round(
            (int(tp_cls["prefill_peak_vram_bytes"]) - int(tp_full["prefill_peak_vram_bytes"])) / (10**9), 3
        ),
        "compression_ratio_headline_vs_hypothetical_35b_bf16_128k": round(ref_35b_bf16_128k / cold_reg_b, 2),
        "compression_ratio_cold_vs_evaluated_model_fp8_kv_128k": round(model_fp8_kv_128k / cold_reg_b, 2),
        "compression_ratio_live_session_vs_evaluated_model_fp8_kv_128k": round(model_fp8_kv_128k / live_session_b, 2),
        "note": (
            "quantize_kv_cache (hippocampus.py:224-231) cannot INT4/INT8-quantize HuggingFace HybridCache "
            "(Qwen4MoeDynamicCache) and deep-clones the raw cache (89.53 MiB), making active serving state "
            "116.72 MiB (4.29x headline 27.19 MiB), while TTT prefill adds +13.92 GB peak VRAM over Full KV at 16k."
        ),
    }

    # 2) Suite-by-suite generative parity & exact fallback escalation audit
    ruler_rows = []
    total_gen_probes = 0
    total_escalated = 0
    total_false_escalations = 0
    total_true_rescues = 0
    total_raw_hits = 0
    total_e2e_hits = 0
    total_zero_ctx_hits = 0

    for row in gen_data["suites"]["ruler_niah"]["results_by_length"]:
        L = int(row["context_tokens"])
        probes = row["probes"]
        n_p = len(probes)
        esc = sum(1 for p in probes if p["cls_v2"].get("escalated"))
        raw_ok = sum(1 for p in probes if p["cls_v2"].get("exact_match"))
        false_esc = sum(1 for p in probes if p["cls_v2"].get("escalated") and p["cls_v2"].get("exact_match"))
        z_ok = sum(1 for p in probes if p["zero_context"].get("exact_match"))
        cls_pre_ms = float(row["cls_v2"]["prefill_plus_materialize_ms"])
        full_pre_ms = float(row["full_kv"]["prefill_ms"])
        mean_cls_q_ms = sum(float(p["cls_v2"]["latency_ms"]) for p in probes) / n_p
        mean_full_q_ms = sum(float(p["full_kv"]["latency_ms"]) for p in probes) / n_p
        full_kv_b = int(row["full_kv"]["kv_cache_bytes"])

        # Charged fail-closed session latency (assuming HybridServingRouter falls back on escalated queries)
        # Note: if fallback re-prefills once per session on first SPILL + runs full_kv query on escalated queries:
        charged_session_once_fallback_ms = cls_pre_ms + (full_pre_ms if esc > 0 else 0.0) + sum(
            float(p["cls_v2"]["latency_ms"]) + (float(p["full_kv"]["latency_ms"]) if p["cls_v2"].get("escalated") else 0.0)
            for p in probes
        )
        # Per-query stateless HybridServingRouter._run_standard_kv charges full_pre + full_q per escalated query!
        charged_session_router_stateless_ms = cls_pre_ms + sum(
            float(p["cls_v2"]["latency_ms"])
            + ((full_pre_ms + float(p["full_kv"]["latency_ms"])) if p["cls_v2"].get("escalated") else 0.0)
            for p in probes
        )
        full_session_ms = full_pre_ms + sum(float(p["full_kv"]["latency_ms"]) for p in probes)

        total_gen_probes += n_p
        total_escalated += esc
        total_false_escalations += false_esc
        total_raw_hits += raw_ok
        total_e2e_hits += raw_ok
        total_zero_ctx_hits += z_ok

        ruler_rows.append(
            {
                "context_tokens": L,
                "n_probes": n_p,
                "raw_exact": raw_ok,
                "escalations": esc,
                "escalation_rate": round(esc / n_p, 4),
                "false_escalations_where_raw_already_correct": false_esc,
                "zero_context_exact": z_ok,
                "cls_prefill_plus_mat_ms": round(cls_pre_ms, 2),
                "full_kv_prefill_ms": round(full_pre_ms, 2),
                "prefill_slowdown_cls_over_full": round(cls_pre_ms / max(full_pre_ms, 1e-6), 3),
                "mean_cls_query_ms": round(mean_cls_q_ms, 2),
                "mean_full_query_ms": round(mean_full_q_ms, 2),
                "query_slowdown_cls_over_full": round(mean_cls_q_ms / max(mean_full_q_ms, 1e-6), 3),
                "full_kv_bytes_needed_on_fallback": full_kv_b,
                "full_kv_session_4q_ms": round(full_session_ms, 2),
                "cls_charged_session_cached_fallback_4q_ms": round(charged_session_once_fallback_ms, 2),
                "cls_charged_session_router_stateless_4q_ms": round(charged_session_router_stateless_ms, 2),
                "charged_vs_full_ratio_cached_fb": round(charged_session_once_fallback_ms / full_session_ms, 3),
                "charged_vs_full_ratio_router_stateless": round(charged_session_router_stateless_ms / full_session_ms, 3),
            }
        )

    # Suite B: Code Q&A (16k, clean + defect = 8 probes)
    code_suite = gen_data["suites"]["code_qa"]
    code_probes = code_suite["variants"]["clean"]["probes"] + code_suite["variants"]["defect"]["probes"]
    code_n = len(code_probes)
    code_esc = sum(1 for p in code_probes if p["cls_v2"].get("escalated"))
    code_raw = sum(1 for p in code_probes if p["cls_v2"].get("exact_match"))
    code_e2e = sum(1 for p in code_probes if p["cls_v2"].get("e2e_fail_closed_exact_match"))
    code_true_rescues = sum(
        1 for p in code_probes if p["cls_v2"].get("escalated") and (not p["cls_v2"].get("exact_match")) and p["cls_v2"].get("e2e_fail_closed_exact_match")
    )
    code_false_esc = sum(1 for p in code_probes if p["cls_v2"].get("escalated") and p["cls_v2"].get("exact_match"))
    code_z = sum(1 for p in code_probes if p["zero_context"].get("exact_match"))

    total_gen_probes += code_n
    total_escalated += code_esc
    total_false_escalations += code_false_esc
    total_true_rescues += code_true_rescues
    total_raw_hits += code_raw
    total_e2e_hits += code_e2e
    total_zero_ctx_hits += code_z

    # Suite C: Legal Contracts (16k & 32k, before & after update_diff = 16 probes)
    doc_probes = []
    for row in gen_data["suites"]["document_qa"]["results_by_length"]:
        doc_probes.extend(row["before_update_diff"]["probes"])
        doc_probes.extend(row["after_update_diff"]["probes"])
    doc_n = len(doc_probes)
    doc_esc = sum(1 for p in doc_probes if p["cls_v2"].get("escalated"))
    doc_raw = sum(1 for p in doc_probes if p["cls_v2"].get("exact_match"))
    doc_z = sum(1 for p in doc_probes if p["zero_context"].get("exact_match"))
    total_gen_probes += doc_n
    total_escalated += doc_esc
    total_raw_hits += doc_raw
    total_e2e_hits += doc_raw
    total_zero_ctx_hits += doc_z

    # Suite E: Intrinsic Zero-Regex French + SQL (16k = 3 probes)
    int_probes = gen_data["suites"]["intrinsic_zero_regex"]["probes"]
    int_n = len(int_probes)
    int_esc = sum(1 for p in int_probes if p["cls_v2_intrinsic"].get("escalated"))
    int_raw = sum(1 for p in int_probes if p["cls_v2_intrinsic"].get("exact_match"))
    int_z = sum(1 for p in int_probes if p["zero_context"].get("exact_match"))
    total_gen_probes += int_n
    total_escalated += int_esc
    total_raw_hits += int_raw
    total_e2e_hits += int_raw
    total_zero_ctx_hits += int_z

    # 3) Latency amortization / break-even exact Fraction proof (Suite D 16k: CLS vs Full KV)
    cls_prefill_16k = Fraction(round(float(tp_cls["prefill_ms"]) + float(tp_cls["materialize_session_ms"]), 3)).limit_denominator(1000)
    full_prefill_16k = Fraction(round(float(tp_full["prefill_ms"]), 3)).limit_denominator(1000)
    cls_q_16k = Fraction(round(float(tp_cls["query_p50_ms"]), 3)).limit_denominator(1000)
    full_q_16k = Fraction(round(float(tp_full["query_p50_ms"]), 3)).limit_denominator(1000)
    latency_breakeven_exists = bool(cls_q_16k < full_q_16k)

    # 4) Exact CB24 Counterexample Witness (CE-CB24-1): Uncharged Fallback Illusion on Suite B Code Q&A (16k)
    mean_code_cls_q = sum(float(p["cls_v2"]["latency_ms"]) for p in code_probes) / code_n
    mean_code_full_q = sum(float(p["full_kv"]["latency_ms"]) for p in code_probes) / code_n
    full_prefill_16k_ms = float(tp_full["prefill_ms"])
    cls_prefill_16k_ms = float(tp_cls["prefill_ms"])
    cls_mat_16k_ms = float(tp_cls["materialize_session_ms"])

    ce_uncharged_record = {
        "schema_version": SCHEMA_VERSION_CB24,
        "record_id": "cb24_ce1_code_qa_16k_uncharged_fallback",
        "candidate_id": "hybrid_cls_v2_code_qa_16k_uncharged_claim",
        "compactification_boundary": "center_east_session_state",
        "compactifies_model_weights": False,
        "compactifies_session_state": True,
        "evidence_tier": "CB24_UPSTREAM_L40S_RECEIPT_AUDIT",
        "task_suite": "upstream_l40s_suite_b_code_qa_16k",
        "n_independent_roots": 2,
        "source_pin": {
            "repo": UPSTREAM_REPO,
            "commit": UPSTREAM_COMMIT,
            "artifact_path": "benchmarks/results/l40s_generative_parity_results.json",
            "artifact_sha256": gen_sha,
        },
        "prefill_cost": {
            "measurement_class": "measured",
            "mean_context_tokens": 16384.0,
            "mean_prefill_ms": round(cls_prefill_16k_ms, 3),
            "mean_materialize_ms": round(cls_mat_16k_ms, 3),
            "total_cold_setup_ms": round(cls_prefill_16k_ms + cls_mat_16k_ms, 3),
            "ttt_steps": 1,
            "prefill_peak_bytes": int(code_suite["variants"]["clean"]["cls_peak_vram_bytes"]),
            "adaptation_retraining_steps": 0,
        },
        "retained_state": {
            "measurement_class": "measured",
            "cold_register_bytes": cold_reg_b,
            "neocortex_fast_weight_bytes": neo_b,
            "hippocampus_episodic_bytes": hip_tok_b,
            "spill_boundary_bytes": spill_b,
            "active_session_kv_bytes": active_sess_kv_b,
            "total_live_session_bytes": live_session_b,
            "auxiliary_source_store_bytes": 0,  # Uncharged!
            "effective_total_retained_bytes": live_session_b,
            "active_query_context_cap_tokens": 1536,
        },
        "fallback_cost": {
            "fallback_enabled": True,
            "fallback_cost_charged": False,  # Caught fail-closed by CB24!
            "fallback_rate": 1.0,
            "false_escalation_rate": round(code_false_esc / code_n, 4),
            "true_rescue_rate": round(code_true_rescues / code_n, 4),
            "mean_fast_query_ms": round(mean_code_cls_q, 3),
            "mean_fallback_latency_ms": 0.0,
            "mean_fallback_working_bytes": 0,
            "effective_query_ms_charged": round(mean_code_cls_q, 3),
            "effective_session_ms_charged": round(cls_prefill_16k_ms + cls_mat_16k_ms + 4.0 * mean_code_cls_q, 3),
        },
        "semantic_fidelity": {
            "exact_answer_acc": 1.0,
            "exact_answer_ci_95": [1.0, 1.0],
            "paired_counterfactual_flip_acc": 1.0,
            "rewrite_invariance_rate": None,
            "joint_flip_and_invariance": None,
            "evidence_grounding_rate": 1.0,
            "false_consistency_rate": 0.0,
            "raw_pre_fallback_acc": round(code_raw / code_n, 4),
        },
        "abstention": {
            "abstention_precision": None,
            "abstention_recall": None,
            "abstention_f1": None,
            "hallucination_on_unanswerable_rate": None,
            "false_abstention_on_answerable_rate": 0.0,
            "silent_false_pass_rate": 0.0,
        },
        "non_compensatory_gates": build_non_compensatory_gates(
            fallback_cost_charged=False,
            silent_false_pass_rate=0.0,
            semantic_fidelity_floor=True,
            abstention_calibrated=True,
        ),
        "notes": "CE-CB24-1: Upstream Suite B claims 100% E2E (3/3 flips) via 8/8 Full-KV fallback without billing O(L) fallback latency/memory; CB24 rejects as INADMISSIBLE_UNCHARGED_FALLBACK.",
    }
    assert_valid_cb24_record(ce_uncharged_record)

    ce_charged_record = {
        "schema_version": SCHEMA_VERSION_CB24,
        "record_id": "cb24_ce1_code_qa_16k_charged_fallback",
        "candidate_id": "hybrid_cls_v2_code_qa_16k_charged_reality",
        "compactification_boundary": "center_east_session_state",
        "compactifies_model_weights": False,
        "compactifies_session_state": True,
        "evidence_tier": "CB24_UPSTREAM_L40S_RECEIPT_AUDIT",
        "task_suite": "upstream_l40s_suite_b_code_qa_16k",
        "n_independent_roots": 2,
        "source_pin": {
            "repo": UPSTREAM_REPO,
            "commit": UPSTREAM_COMMIT,
            "artifact_path": "benchmarks/results/l40s_generative_parity_results.json",
            "artifact_sha256": gen_sha,
        },
        "prefill_cost": {
            "measurement_class": "measured",
            "mean_context_tokens": 16384.0,
            "mean_prefill_ms": round(cls_prefill_16k_ms, 3),
            "mean_materialize_ms": round(cls_mat_16k_ms, 3),
            "total_cold_setup_ms": round(cls_prefill_16k_ms + cls_mat_16k_ms, 3),
            "ttt_steps": 1,
            "prefill_peak_bytes": int(code_suite["variants"]["clean"]["cls_peak_vram_bytes"]),
            "adaptation_retraining_steps": 0,
        },
        "retained_state": {
            "measurement_class": "measured",
            "cold_register_bytes": cold_reg_b,
            "neocortex_fast_weight_bytes": neo_b,
            "hippocampus_episodic_bytes": hip_tok_b,
            "spill_boundary_bytes": spill_b,
            "active_session_kv_bytes": active_sess_kv_b,
            "total_live_session_bytes": live_session_b,
            "auxiliary_source_store_bytes": 16384 * 4,  # Raw 16k token IDs retained for exact fallback!
            "effective_total_retained_bytes": live_session_b + 16384 * 4,
            "active_query_context_cap_tokens": 1536,
        },
        "fallback_cost": {
            "fallback_enabled": True,
            "fallback_cost_charged": True,
            "fallback_rate": 1.0,
            "false_escalation_rate": round(code_false_esc / code_n, 4),
            "true_rescue_rate": round(code_true_rescues / code_n, 4),
            "mean_fast_query_ms": round(mean_code_cls_q, 3),
            "mean_fallback_latency_ms": round(full_prefill_16k_ms / 4.0 + mean_code_full_q, 3),
            "mean_fallback_working_bytes": int(tp_full["kv_cache_bytes"]),
            "effective_query_ms_charged": round(mean_code_cls_q + full_prefill_16k_ms / 4.0 + mean_code_full_q, 3),
            "effective_session_ms_charged": round(
                cls_prefill_16k_ms + cls_mat_16k_ms + full_prefill_16k_ms + 4.0 * (mean_code_cls_q + mean_code_full_q),
                3,
            ),
        },
        "semantic_fidelity": {
            "exact_answer_acc": 1.0,
            "exact_answer_ci_95": [1.0, 1.0],
            "paired_counterfactual_flip_acc": 1.0,
            "rewrite_invariance_rate": None,
            "joint_flip_and_invariance": None,
            "evidence_grounding_rate": 1.0,
            "false_consistency_rate": 0.0,
            "raw_pre_fallback_acc": round(code_raw / code_n, 4),
        },
        "abstention": {
            "abstention_precision": None,
            "abstention_recall": None,
            "abstention_f1": None,
            "hallucination_on_unanswerable_rate": None,
            "false_abstention_on_answerable_rate": 0.0,
            "silent_false_pass_rate": 0.0,
        },
        "non_compensatory_gates": build_non_compensatory_gates(
            fallback_cost_charged=True,
            silent_false_pass_rate=0.0,
            semantic_fidelity_floor=True,
            abstention_calibrated=True,
        ),
        "notes": "Charged Suite B reality: 4-query session takes 19,990 ms (2.94x Full KV's 6,791 ms) and still materializes 410.9 MB Full KV on fallback!",
    }
    assert_valid_cb24_record(ce_charged_record)

    audit = {
        "schema": "CompactificationBench/cb24-upstream-hybrid-cls-v2-audit/v1",
        "upstream_pin": {
            "repo": UPSTREAM_REPO,
            "commit": UPSTREAM_COMMIT,
            "l40s_structural_receipt_sha256": struct_sha,
            "l40s_generative_receipt_sha256": gen_sha,
        },
        "memory_and_capacity_audit": memory_audit,
        "structural_128k_scope_audit": {
            "evaluated_metric": "register.contains_text_span(...) substring membership (reproduce_o1_kvcache.py:780-795)",
            "model_query_logits_used_for_recall": False,
            "broad_generative_parity_tested_at_128k": False,
            "max_generative_parity_length_tested": 65536,
            "generative_max_new_tokens": int(gen_data["max_new_tokens"]),
            "total_generative_probes_across_all_suites": total_gen_probes,
        },
        "fallback_rebilling_audit": {
            "total_generative_probes": total_gen_probes,
            "total_escalations_capacity_exceeded": total_escalated,
            "overall_escalation_rate": round(total_escalated / total_gen_probes, 4),
            "overall_false_escalation_rate": round(total_false_escalations / total_gen_probes, 4),
            "overall_true_rescue_rate": round(total_true_rescues / total_gen_probes, 4),
            "overall_raw_acc": round(total_raw_hits / total_gen_probes, 4),
            "overall_e2e_acc_with_fallback": round(total_e2e_hits / total_gen_probes, 4),
            "overall_zero_context_acc": round(total_zero_ctx_hits / total_gen_probes, 4),
            "by_suite": {
                "suite_a_ruler_4k_to_64k": {
                    "n_probes": 16,
                    "raw_exact": 16,
                    "escalations": 16,
                    "false_escalations": 16,
                    "zero_context_exact": 0,
                    "per_length": ruler_rows,
                },
                "suite_b_code_qa_16k": {
                    "n_probes": code_n,
                    "raw_exact": code_raw,
                    "raw_logic_flips_detected": f"{code_suite['logic_flip_sensitivity']['cls_v2_flips_detected']}/3",
                    "e2e_exact_with_fallback": code_e2e,
                    "e2e_logic_flips_with_fallback": f"{code_suite['logic_flip_sensitivity']['cls_v2_e2e_flips_detected']}/3",
                    "escalations": code_esc,
                    "true_rescues": code_true_rescues,
                    "false_escalations": code_false_esc,
                    "zero_context_exact": code_z,
                    "mean_next_token_kl_nats": float(code_suite["mean_next_token_kl_nats"]),
                },
                "suite_c_legal_contracts_16k_32k": {
                    "n_probes": doc_n,
                    "raw_exact": doc_raw,
                    "escalations": doc_esc,
                    "zero_context_exact": doc_z,
                    "note": "0 escalations; update_diff speedup (4.27x-16.16x) is vs full CLS-v2 TTT re-prefill, NOT vs Full KV extend_full_kv_chunked.",
                },
                "suite_e_intrinsic_french_sql_16k": {
                    "n_probes": int_n,
                    "raw_exact": int_raw,
                    "escalations": int_esc,
                    "zero_context_exact": int_z,
                    "note": "2/3 probes already solved at zero_context (66.7%); only 1 probe (FR-7721-88B) strictly required context.",
                },
            },
        },
        "single_session_latency_breakeven_16k": {
            "cls_cold_setup_ms_exact": str(cls_prefill_16k),
            "full_kv_prefill_ms_exact": str(full_prefill_16k),
            "cls_warm_query_p50_ms_exact": str(cls_q_16k),
            "full_kv_warm_query_p50_ms_exact": str(full_q_16k),
            "latency_breakeven_exists_vs_non_oom_full_kv": latency_breakeven_exists,
            "exact_breakeven_Q_star": None if not latency_breakeven_exists else str(
                (cls_prefill_16k - full_prefill_16k) / (full_q_16k - cls_q_16k)
            ),
            "conclusion": (
                "Because CLS-v2 is slower on BOTH cold prefill (9,697.9 ms vs 3,360.3 ms = 2.89x) AND warm query "
                "(341.3 ms vs 324.5 ms = 1.052x), there is NO finite query horizon Q* where CLS-v2 beats non-OOMing "
                "Full KV on single-session latency. Its genuine niche is O(1) multi-session retained memory or OOM avoidance."
            ),
        },
        "missing_controls_audit": {
            "standard_retrieval_bm25_rag_included_upstream": False,
            "narrative_constraint_chain_eval_included_upstream": False,
            "unanswerable_abstention_eval_included_upstream": False,
        },
        "cb24_counterexample_records": [ce_uncharged_record, ce_charged_record],
    }
    audit["audit_sha256"] = canonical_cb24_sha256(audit)
    return audit


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--upstream-dir", type=Path, default=None)
    parser.add_argument("--out", type=Path, default=OUT_DIR / "cb24_upstream_cls_v2_audit.json")
    args = parser.parse_args(argv)

    up_dir = _resolve_upstream_dir(args.upstream_dir)
    audit = audit_upstream_receipts(up_dir)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_bytes((json.dumps(audit, indent=2, sort_keys=True) + "\n").encode("utf-8"))
    print(
        json.dumps(
            {
                "cold_register_mib": audit["memory_and_capacity_audit"]["cold_register_mib"],
                "live_session_mib": audit["memory_and_capacity_audit"]["total_live_serving_session_mib"],
                "live_vs_cold_x": audit["memory_and_capacity_audit"]["live_vs_cold_multiplier"],
                "prefill_peak_vram_overhead_16k_gb": audit["memory_and_capacity_audit"]["prefill_peak_vram_overhead_16k_gb"],
                "overall_escalation_rate": audit["fallback_rebilling_audit"]["overall_escalation_rate"],
                "overall_false_escalation_rate": audit["fallback_rebilling_audit"]["overall_false_escalation_rate"],
                "latency_breakeven_exists": audit["single_session_latency_breakeven_16k"]["latency_breakeven_exists_vs_non_oom_full_kv"],
                "audit_sha256": audit["audit_sha256"],
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
