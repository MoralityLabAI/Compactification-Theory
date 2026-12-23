"""Canonical JSON hashing, custody scrubbing, and cohort-lock receipt helpers."""

from __future__ import annotations

import copy
import hashlib
import json
import re
from datetime import UTC, datetime
from pathlib import Path
from typing import Any


def utc_now_iso() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def canonical_bytes(obj: Any) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode("utf-8")


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_obj(obj: Any) -> str:
    return sha256_bytes(canonical_bytes(obj))


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def scrub_text(s: str) -> str:
    """Scrub local Windows/POSIX user home paths and potential HF tokens."""
    s = re.sub(r"[A-Za-z]:\\Users\\[^\\/\s\"']+", "<LOCAL_USER>", s)
    s = re.sub(r"[A-Za-z]:/Users/[^\\/\s\"']+", "<LOCAL_USER>", s)
    s = re.sub(r"/home/[^/\s\"']+", "<LOCAL_USER>", s)
    s = re.sub(r"hf_[A-Za-z0-9]{20,}", "<REDACTED_HF_TOKEN>", s)
    return s


def scrub_obj(obj: Any) -> Any:
    if isinstance(obj, str):
        return scrub_text(obj)
    if isinstance(obj, list):
        return [scrub_obj(x) for x in obj]
    if isinstance(obj, dict):
        return {k: scrub_obj(v) for k, v in obj.items()}
    return obj


def seal_experiment_receipt(receipt: dict[str, Any]) -> dict[str, Any]:
    out = copy.deepcopy(scrub_obj(receipt))
    out["receipt_sha256"] = None
    out["receipt_sha256"] = sha256_obj(out)
    return out


def verify_experiment_receipt(receipt: dict[str, Any]) -> bool:
    digest = receipt.get("receipt_sha256")
    if not isinstance(digest, str) or len(digest) != 64:
        return False
    payload = copy.deepcopy(receipt)
    payload["receipt_sha256"] = None
    return digest == sha256_obj(payload)


def write_sealed_json(path: Path, payload: dict[str, Any]) -> dict[str, Any]:
    path.parent.mkdir(parents=True, exist_ok=True)
    sealed = seal_experiment_receipt(payload)
    path.write_text(json.dumps(sealed, indent=2, sort_keys=True, ensure_ascii=False) + "\n", encoding="utf-8")
    return sealed


def lock_cohort_manifest(name: str, seed: int, items: list[dict[str, Any]], extra: dict[str, Any] | None = None) -> dict[str, Any]:
    """Create a tamper-evident locked cohort manifest before scoring."""
    ids = [str(x.get("id", i)) for i, x in enumerate(items)]
    content_hashes = [sha256_obj(x) for x in items]
    manifest = {
        "cohort_name": name,
        "seed": int(seed),
        "n_items": len(items),
        "locked_at_utc": utc_now_iso(),
        "ids_sha256": sha256_obj(ids),
        "items_sha256": sha256_obj(content_hashes),
        "sample_ids": ids[:8],
    }
    if extra:
        manifest.update(extra)
    return seal_experiment_receipt(manifest)


def extract_json_object(text: str) -> dict[str, Any] | None:
    """Robustly parse first JSON object from model output."""
    text = text.strip()
    try:
        obj = json.loads(text)
        return obj if isinstance(obj, dict) else None
    except Exception:
        pass
    m = re.search(r"\{[^{}]*\}", text, flags=re.S)
    if m:
        try:
            obj = json.loads(m.group(0))
            return obj if isinstance(obj, dict) else None
        except Exception:
            return None
    return None
