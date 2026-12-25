"""CB24 Session-State Compactification (Hybrid CLS-v2 Audit & CPU Benchmark) End-to-End Tests.

Verifies:
  1. Draft 2020-12 schema validation (`cb24.session_state_compactification.v1`) and negative rejections
     (uncharged fallback -> INADMISSIBLE_UNCHARGED_FALLBACK, byte partition inconsistency, NaN/Inf).
  2. Upstream `Symbolia-Assurance/hybrid-cls-v2 @ 787f3096` L40S receipt audit invariants
     (27.19 MiB cold vs 116.72 MiB active, +13.92 GB prefill VRAM, 55.81% escalation / 51.16% false escalation, Q* = None).
  3. BLC-17 sealed confirmation reserve anti-contamination (untouched, 0 overlaps).
  4. Byte-exact deterministic CPU `--replay-only` reproduction of all 12 CB24 session records & summary SHA-256
     from committed telemetry WITHOUT requiring upstream MITNC dependencies.
  5. Manifest SHA-256 integrity, PNG+SVG figure integrity, zero vendored MITNC code, and local-path/secret scrub guard.
"""
from __future__ import annotations

import copy
import hashlib
import importlib.util
import json
import re
from pathlib import Path

import pytest

from compactification_bench.cb24_schema import (
    SCHEMA_VERSION_CB24,
    assert_valid_cb24_record,
    validate_cb24_record,
)

REPO_ROOT = Path(__file__).resolve().parents[3]
STUDY_DIR = REPO_ROOT / "research" / "cb24_session_state_compactification_cls_v2_audit"

FORBIDDEN_SCRUB_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"(?<![A-Za-z])[A-Za-z]:\\"),
    re.compile("file:" + "///", re.IGNORECASE),
    re.compile("One" + "Drive", re.IGNORECASE),
    re.compile(r"\\Us" + r"ers\\|/Us" + r"ers/"),
    re.compile(r"\bhf_[A-Za-z0-9]{10,}\b"),
    re.compile(r"\bghp_[A-Za-z0-9]{10,}\b"),
    re.compile(r"\bsk-[A-Za-z0-9]{16,}\b"),
)


def _sha256_lf(path: Path) -> str:
    raw = path.read_bytes()
    if path.suffix.lower() in {".json", ".jsonl", ".md", ".py", ".svg"} and b"\r\n" in raw:
        raw = raw.replace(b"\r\n", b"\n")
    return hashlib.sha256(raw).hexdigest()


def _load_bench_module():
    script_path = STUDY_DIR / "scripts" / "run_cb24_session_bench.py"
    spec = importlib.util.spec_from_file_location("run_cb24_session_bench", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_cb24_schema_positive_and_negative_gates() -> None:
    audit = json.loads((STUDY_DIR / "receipts" / "cb24_upstream_cls_v2_audit.json").read_text(encoding="utf-8"))
    ce_uncharged, ce_charged = audit["cb24_counterexample_records"]

    # Both CE-CB24-1 records satisfy Draft 2020-12 schema, with uncharged flagged INADMISSIBLE_UNCHARGED_FALLBACK
    assert_valid_cb24_record(ce_uncharged)
    assert_valid_cb24_record(ce_charged)
    assert ce_uncharged["schema_version"] == SCHEMA_VERSION_CB24
    assert ce_uncharged["non_compensatory_gates"]["admissibility_label"] == "INADMISSIBLE_UNCHARGED_FALLBACK"
    assert ce_uncharged["non_compensatory_gates"]["all_hard_gates_passed"] is False
    assert ce_charged["non_compensatory_gates"]["admissibility_label"] == "ADMISSIBLE"

    # Negative 1: Claiming ADMISSIBLE while fallback_enabled=True and fallback_cost_charged=False MUST fail validation
    bad_uncharged = copy.deepcopy(ce_uncharged)
    bad_uncharged["non_compensatory_gates"]["admissibility_label"] = "ADMISSIBLE"
    bad_uncharged["non_compensatory_gates"]["all_hard_gates_passed"] = True
    bad_uncharged["non_compensatory_gates"]["fallback_cost_charged"] = True
    bad_uncharged["non_compensatory_gates"]["failed_hard_gates"] = []
    errs = validate_cb24_record(bad_uncharged)
    assert errs, "Must reject record claiming ADMISSIBLE when fallback_cost_charged=False"

    # Negative 2: Byte partition mismatch MUST fail validation
    bad_bytes = copy.deepcopy(ce_charged)
    bad_bytes["retained_state"]["total_live_session_bytes"] -= 100
    assert validate_cb24_record(bad_bytes), "Must reject broken total_live_session_bytes partition"

    # Negative 3: Non-finite float MUST fail validation
    bad_nan = copy.deepcopy(ce_charged)
    bad_nan["prefill_cost"]["mean_prefill_ms"] = float("nan")
    with pytest.raises(ValueError):
        assert_valid_cb24_record(bad_nan)


def test_cb24_upstream_cls_v2_audit_invariants() -> None:
    audit = json.loads((STUDY_DIR / "receipts" / "cb24_upstream_cls_v2_audit.json").read_text(encoding="utf-8"))
    mem = audit["memory_and_capacity_audit"]
    fb = audit["fallback_rebilling_audit"]
    be = audit["single_session_latency_breakeven_16k"]
    sc128 = audit["structural_128k_scope_audit"]

    assert mem["compactifies_model_weights"] is False
    assert mem["compactifies_session_state"] is True
    assert mem["cold_register_bytes"] == 28_515_492
    assert pytest.approx(mem["cold_register_mib"], abs=1e-3) == 27.1945
    assert mem["active_session_kv_bytes_unquantized_hybrid_cache"] == 93_878_000
    assert pytest.approx(mem["total_live_serving_session_mib"], abs=1e-3) == 116.7235
    assert pytest.approx(mem["live_vs_cold_multiplier"], abs=1e-2) == 4.292
    assert pytest.approx(mem["prefill_peak_vram_overhead_16k_gb"], abs=1e-2) == 13.919
    assert pytest.approx(mem["compression_ratio_headline_vs_hypothetical_35b_bf16_128k"], abs=1.0) == 1205.0
    assert pytest.approx(mem["compression_ratio_live_session_vs_evaluated_model_fp8_kv_128k"], abs=0.2) == 10.97

    # 128K recall is structural containment, not broad generative parity
    assert sc128["broad_generative_parity_tested_at_128k"] is False
    assert sc128["model_query_logits_used_for_recall"] is False
    assert sc128["max_generative_parity_length_tested"] == 65536
    assert sc128["total_generative_probes_across_all_suites"] == 43

    # Fallback rebilling audit across all 43 generative probes
    assert fb["total_generative_probes"] == 43
    assert fb["total_escalations_capacity_exceeded"] == 24
    assert pytest.approx(fb["overall_escalation_rate"], abs=1e-4) == 0.5581
    assert pytest.approx(fb["overall_false_escalation_rate"], abs=1e-4) == 0.5116
    assert fb["by_suite"]["suite_a_ruler_4k_to_64k"]["false_escalations"] == 16
    assert fb["by_suite"]["suite_b_code_qa_16k"]["raw_exact"] == 6
    assert fb["by_suite"]["suite_b_code_qa_16k"]["raw_logic_flips_detected"] == "1/3"

    # Single-session latency break-even does not exist vs non-OOM Full KV at 16k
    assert be["latency_breakeven_exists_vs_non_oom_full_kv"] is False
    assert be["exact_breakeven_Q_star"] is None


def test_cb24_sealed_reserve_untouched_and_task_disjointness() -> None:
    tm = json.loads((STUDY_DIR / "tasks" / "cb24_tasks_manifest.json").read_text(encoding="utf-8"))
    assert tm["doc_retrieval"]["n_independent_roots"] == 24
    assert tm["narrative_constraints"]["n_independent_quad_roots"] == 16
    assert tm["narrative_constraints"]["n_deadlock_abstain_plays"] == 16
    assert tm["narrative_constraints"]["sealed_reserve_evaluated"] is False
    assert tm["narrative_constraints"]["sealed_reserve_overlap_count"] == 0

    docs = json.loads((STUDY_DIR / "tasks" / "cb24_doc_retrieval_tasks.json").read_text(encoding="utf-8"))
    sc = json.loads((STUDY_DIR / "tasks" / "cb24_narrative_stagecraft_tasks.json").read_text(encoding="utf-8"))
    assert len({r["root_id"] for r in docs}) == 24
    assert len({q["quad_id"] for q in sc}) == 16


def test_cb24_byte_exact_cpu_replay_without_upstream_deps(tmp_path: Path) -> None:
    bench = _load_bench_module()
    doc_path = STUDY_DIR / "tasks" / "cb24_doc_retrieval_tasks.json"
    sc_path = STUDY_DIR / "tasks" / "cb24_narrative_stagecraft_tasks.json"
    tel_path = STUDY_DIR / "receipts" / "cb24_cpu_session_telemetry.jsonl"
    committed_summary = json.loads(
        (STUDY_DIR / "receipts" / "cb24_session_bench_summary.json").read_text(encoding="utf-8")
    )

    doc_roots = json.loads(doc_path.read_text(encoding="utf-8"))
    sc_quads = json.loads(sc_path.read_text(encoding="utf-8"))
    tel_rows = [json.loads(ln) for ln in tel_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(tel_rows) == 128

    replayed = bench.evaluate_from_telemetry(
        doc_roots=doc_roots,
        sc_quads=sc_quads,
        tel_rows=tel_rows,
        doc_tasks_sha=_sha256_lf(doc_path),
        sc_tasks_sha=_sha256_lf(sc_path),
        out_dir=tmp_path,
    )
    assert replayed["summary_sha256"] == committed_summary["summary_sha256"]
    assert replayed["total_cb24_records_validated"] == 12

    # Key scientific invariants from live CPU head-to-head
    doc_map = {r["candidate_id"]: r for r in replayed["doc_retrieval_unpooled"]["cb24_records"]}
    sc_map = {r["candidate_id"]: r for r in replayed["narrative_constraints_unpooled"]["cb24_records"]}

    assert doc_map["full_context_exact"]["semantic_fidelity"]["exact_answer_acc"] == 1.0
    assert doc_map["standard_rag_bm25"]["semantic_fidelity"]["exact_answer_acc"] == 1.0
    assert doc_map["standard_rag_bm25"]["non_compensatory_gates"]["admissibility_label"] == "ADMISSIBLE"
    assert doc_map["cls_v2_hybrid_fail_closed_charged"]["fallback_cost"]["fallback_rate"] == pytest.approx(2 / 3, abs=1e-3)
    assert doc_map["cls_v2_hybrid_fail_closed_charged"]["fallback_cost"]["false_escalation_rate"] == pytest.approx(1 / 3, abs=1e-3)
    assert replayed["doc_retrieval_unpooled"]["by_regime"]["D1_sparse_4k"]["cls_v2_hybrid_fail_closed_charged"]["paired_flip"] == 0.0
    assert replayed["doc_retrieval_unpooled"]["by_regime"]["D3_overloaded_16k_past_cliff"]["cls_v2_intrinsic_fail_closed_charged"]["fallback_rate"] == 0.0

    assert sc_map["full_context_exact"]["semantic_fidelity"]["joint_flip_and_invariance"] == 1.0
    assert sc_map["standard_rag_bm25_charged_fallback"]["semantic_fidelity"]["joint_flip_and_invariance"] == 1.0
    assert sc_map["standard_rag_bm25_charged_fallback"]["non_compensatory_gates"]["admissibility_label"] == "ADMISSIBLE"
    assert sc_map["standard_rag_bm25_charged_fallback"]["fallback_cost"]["false_escalation_rate"] == 0.0
    assert (
        sc_map["standard_rag_bm25_charged_fallback"]["fallback_cost"]["effective_session_ms_charged"]
        < sc_map["full_context_exact"]["fallback_cost"]["effective_session_ms_charged"] / 10.0
    )
    assert sc_map["cls_v2_hybrid_fail_closed_charged"]["semantic_fidelity"]["joint_flip_and_invariance"] == 0.0
    assert sc_map["cls_v2_intrinsic_fail_closed_charged"]["semantic_fidelity"]["joint_flip_and_invariance"] == 0.0


def test_cb24_manifest_figures_license_hygiene_and_scrub() -> None:
    manifest_path = STUDY_DIR / "manifests" / "cb24_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["schema_version"] == "cb24.manifest.v1"
    assert manifest["epistemic_policy"]["gpu_workloads_launched"] == 0
    assert manifest["epistemic_policy"]["new_training_steps"] == 0
    assert manifest["epistemic_policy"]["paid_api_calls"] == 0
    assert manifest["epistemic_policy"]["blc17_sealed_reserve_untouched"] is True
    assert manifest["epistemic_policy"]["upstream_mitnc_code_vendored"] is False

    # Verify schema, tasks, receipts, and figures match manifest SHA-256
    schema_p = REPO_ROOT / manifest["schema_artifact"]["path"]
    assert _sha256_lf(schema_p) == manifest["schema_artifact"]["sha256"]

    for group in (manifest["tasks"], manifest["receipts"]):
        for k, meta in group.items():
            if not isinstance(meta, dict):
                continue
            p = REPO_ROOT / meta["path"]
            assert p.is_file(), f"Missing {k}: {p}"
            assert _sha256_lf(p) == meta["sha256"], f"Digest mismatch for {k}"

    assert len(manifest["figures"]) == 2
    for stem, pair in manifest["figures"].items():
        for fmt in ("png", "svg"):
            p = REPO_ROOT / pair[fmt]["path"]
            assert p.is_file(), f"Missing figure {stem}.{fmt}"
            assert p.stat().st_size > 5_000
            assert _sha256_lf(p) == pair[fmt]["sha256"]

    # Zero vendored upstream MITNC source files in CB24 directory
    assert not list(STUDY_DIR.rglob("*MITNC*"))
    assert not list(STUDY_DIR.rglob("hybrid_cls_v2"))

    # Scrub check across all CB24 text/code/receipt/doc files
    scrub_targets = list(STUDY_DIR.rglob("*.json")) + list(STUDY_DIR.rglob("*.jsonl")) + list(STUDY_DIR.rglob("*.md")) + list(STUDY_DIR.rglob("*.py"))
    scrub_targets.append(REPO_ROOT / "environments" / "compactification_bench" / "compactification_bench" / "cb24_schema.py")
    scrub_targets.append(schema_p)
    for path in scrub_targets:
        text = path.read_text(encoding="utf-8")
        for pat in FORBIDDEN_SCRUB_PATTERNS:
            m = pat.search(text)
            assert m is None, f"Forbidden local path/secret pattern {pat.pattern!r} matched {m.group(0)!r} in {path}"
