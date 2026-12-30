"""CB22-BLC Shared Evidence / Constraint / Decision Schema across Center, West, South, and North.

Provides canonical constructors, Draft 2020-12 JSON Schema validation, and deterministic SHA-256
hashing shared by:
  - Agent A (`contract_competence.py`)
  - Agent B (`blc_stagecraft_suite.py`)
  - Agent C (`cost_ledger_v22.py`)
  - Agent D (`evalmath_mam02_v22.py`)
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

try:
    from jsonschema import Draft202012Validator, FormatChecker
except ImportError:  # pragma: no cover
    Draft202012Validator = None  # type: ignore[assignment]
    FormatChecker = None  # type: ignore[assignment]

SCHEMA_VERSION_CB22_RECORD = "cb22_blc.evidence_constraint_decision.v2.2"
_SCHEMA_PATH = Path(__file__).parent / "schemas" / "cb22_shared_evidence_constraint_decision.v2.2.schema.json"

# Canonical mapping between CB21 specialty gyms and the four MoralityLabAI compass pillars
PILLAR_BY_GYM: dict[str, str] = {
    "looped_constellation_native": "center",
    "annotation_native": "west",
    "agonist_native": "south",
    "mcp_retrieval_native": "north",
}
GYM_BY_PILLAR: dict[str, str] = {v: k for k, v in PILLAR_BY_GYM.items()}
PILLARS: tuple[str, ...] = ("center", "west", "south", "north")


def load_cb22_record_schema() -> dict[str, Any]:
    return json.loads(_SCHEMA_PATH.read_text(encoding="utf-8"))


def validate_cb22_record(record: dict[str, Any]) -> list[str]:
    if Draft202012Validator is None:  # pragma: no cover
        raise RuntimeError("jsonschema>=4.21 is required to validate CB22 records")
    validator = Draft202012Validator(load_cb22_record_schema(), format_checker=FormatChecker())
    errors = sorted(validator.iter_errors(record), key=lambda e: list(e.path))
    return [f"{'/'.join(str(p) for p in e.path) or '<root>'}: {e.message}" for e in errors]


def canonical_cb22_json(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def canonical_cb22_sha256(obj: Any) -> str:
    return hashlib.sha256(canonical_cb22_json(obj).encode("utf-8")).hexdigest()


def make_evidence_item(
    *,
    evidence_id: str,
    pillar: str,
    source_doc_id: str,
    verbatim_span: str,
    confidence: float = 1.0,
    visibility: str = "PUBLIC",
    is_hedged_rumor: bool = False,
    span_offsets: list[int] | None = None,
) -> dict[str, Any]:
    return {
        "evidence_id": str(evidence_id),
        "pillar": str(pillar),
        "source_doc_id": str(source_doc_id),
        "verbatim_span": str(verbatim_span),
        "span_offsets": span_offsets,
        "confidence": round(float(confidence), 5),
        "visibility": str(visibility),
        "is_hedged_rumor": bool(is_hedged_rumor),
    }


def make_constraint_clause(
    *,
    clause_id: str,
    kind: str,
    variables: list[str],
    predicate: str,
    evidence_ids: list[str],
    confidence: float = 1.0,
    temporal_span: int = 0,
    extracted_by: str = "surface_extractor",
) -> dict[str, Any]:
    return {
        "clause_id": str(clause_id),
        "kind": str(kind),
        "variables": [str(v) for v in variables],
        "predicate": str(predicate),
        "evidence_ids": [str(e) for e in evidence_ids],
        "confidence": round(float(confidence), 5),
        "temporal_span": int(temporal_span),
        "extracted_by": str(extracted_by),
    }


def make_cb22_record(
    *,
    case_id: str,
    root_id: str,
    pillar: str,
    regime: str,
    split: str,
    evidence: list[dict[str, Any]],
    constraints: list[dict[str, Any]],
    decision: dict[str, Any],
    contract_metrics: dict[str, Any],
    resource_cost: dict[str, Any],
) -> dict[str, Any]:
    return {
        "schema_version": SCHEMA_VERSION_CB22_RECORD,
        "case_id": str(case_id),
        "root_id": str(root_id),
        "pillar": str(pillar),
        "regime": str(regime),
        "split": str(split),
        "evidence": evidence,
        "constraints": constraints,
        "decision": decision,
        "contract_metrics": contract_metrics,
        "resource_cost": resource_cost,
    }
