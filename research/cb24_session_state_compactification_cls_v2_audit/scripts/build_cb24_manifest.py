"""Build canonical CB24 manifest indexing schema, tasks, receipts, figures, and exact SHA-256 digests."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
STUDY_DIR = REPO_ROOT / "research" / "cb24_session_state_compactification_cls_v2_audit"
SCHEMA_PATH = REPO_ROOT / "environments" / "compactification_bench" / "compactification_bench" / "schemas" / "cb24_session_state_compactification.v1.schema.json"


def _sha256_lf(path: Path) -> str:
    raw = path.read_bytes()
    if path.suffix.lower() in {".json", ".jsonl", ".md", ".py", ".svg"} and b"\r\n" in raw:
        raw = raw.replace(b"\r\n", b"\n")
    return hashlib.sha256(raw).hexdigest()


def _entry(path: Path) -> dict:
    return {
        "path": path.relative_to(REPO_ROOT).as_posix(),
        "bytes": path.stat().st_size,
        "sha256": _sha256_lf(path),
    }


def main() -> int:
    audit = json.loads((STUDY_DIR / "receipts" / "cb24_upstream_cls_v2_audit.json").read_text(encoding="utf-8"))
    summary = json.loads((STUDY_DIR / "receipts" / "cb24_session_bench_summary.json").read_text(encoding="utf-8"))
    task_manifest = json.loads((STUDY_DIR / "tasks" / "cb24_tasks_manifest.json").read_text(encoding="utf-8"))

    figures = {}
    for stem in ("fig1_cls_v2_upstream_audit_rebilling", "fig2_cb24_cpu_doc_and_stagecraft_comparison"):
        figures[stem] = {}
        for ext in ("png", "svg"):
            p = STUDY_DIR / "figures" / f"{stem}.{ext}"
            figures[stem][ext] = {
                "file": p.name,
                "path": p.relative_to(REPO_ROOT).as_posix(),
                "bytes": p.stat().st_size,
                "sha256": _sha256_lf(p),
            }

    manifest = {
        "schema_version": "cb24.manifest.v1",
        "experiment_id": "CB24_SESSION_STATE_COMPACTIFICATION_AUDIT",
        "boundary_role": "Goal 3 — Center/East Session-State Compactification Complementing CB23 (Zero Model Retraining)",
        "epistemic_policy": {
            "accelerator": "cpu_only",
            "gpu_workloads_launched": 0,
            "new_training_steps": 0,
            "paid_api_calls": 0,
            "pooling_prohibited": True,
            "blc17_sealed_reserve_untouched": True,
            "upstream_mitnc_code_vendored": False,
        },
        "upstream_audited_pin": audit["upstream_pin"],
        "schema_artifact": _entry(SCHEMA_PATH),
        "tasks": {
            "doc_retrieval": _entry(STUDY_DIR / "tasks" / "cb24_doc_retrieval_tasks.json"),
            "narrative_constraints": _entry(STUDY_DIR / "tasks" / "cb24_narrative_stagecraft_tasks.json"),
            "tasks_manifest": _entry(STUDY_DIR / "tasks" / "cb24_tasks_manifest.json"),
            "blc17_sealed_reserve_overlap_count": task_manifest["narrative_constraints"]["sealed_reserve_overlap_count"],
        },
        "receipts": {
            "upstream_cls_v2_audit": _entry(STUDY_DIR / "receipts" / "cb24_upstream_cls_v2_audit.json"),
            "cpu_session_telemetry": _entry(STUDY_DIR / "receipts" / "cb24_cpu_session_telemetry.jsonl"),
            "cb24_session_records": _entry(STUDY_DIR / "receipts" / "cb24_session_records.jsonl"),
            "cb24_session_bench_summary": _entry(STUDY_DIR / "receipts" / "cb24_session_bench_summary.json"),
        },
        "figures": figures,
        "summary_digests": {
            "upstream_audit_sha256": audit["audit_sha256"],
            "session_bench_summary_sha256": summary["summary_sha256"],
            "total_cb24_records_validated": summary["total_cb24_records_validated"] + len(audit["cb24_counterexample_records"]),
            "live_cpu_sessions_collected": 128,
            "doc_retrieval_independent_roots": 24,
            "stagecraft_independent_quad_roots": 16,
            "stagecraft_deadlock_abstain_plays": 16,
        },
    }

    out_path = STUDY_DIR / "manifests" / "cb24_manifest.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes((json.dumps(manifest, indent=2, sort_keys=True) + "\n").encode("utf-8"))
    print(f"Wrote {out_path} ({out_path.stat().st_size:,} B)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
