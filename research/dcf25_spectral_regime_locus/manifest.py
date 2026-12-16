#!/usr/bin/env python3
"""Deterministic SHA-256 manifest builder and verifier for DCF-25.

Uses POSIX-normalized repo-relative paths (`.as_posix()`) and enforces LF-only
line endings across all tracked DCF-25 source, proof, receipt, report, and CI
workflow artifacts.

Usage:
  python manifest.py            # write deterministic manifest.json
  python manifest.py --check    # verify committed manifest.json matches
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
REPO_ROOT = ROOT.parent.parent
MANIFEST_FILE = ROOT / "manifest.json"
WORKFLOW_FILE = REPO_ROOT / ".github" / "workflows" / "dcf25-spectral-regime.yml"

TRACKED_LOCAL_FILES = (
    "REPORT.md",
    "SpectralRegimeLocus.lean",
    "formal_audit.py",
    "formal_axioms.txt",
    "formal_receipt.json",
    "manifest.py",
    "receipt.json",
    "regime_audit.py",
    "spectral_cert.py",
    "test_dcf25.py",
)


def build_manifest() -> dict:
    paths: list[Path] = [ROOT / name for name in TRACKED_LOCAL_FILES]
    if WORKFLOW_FILE.exists():
        paths.append(WORKFLOW_FILE)

    entries = []
    for path in sorted(paths, key=lambda p: p.relative_to(REPO_ROOT).as_posix()):
        if not path.exists():
            raise FileNotFoundError(f"Expected DCF-25 artifact missing: {path.name}")
        raw = path.read_bytes()
        if b"\r\n" in raw:
            raise ValueError(
                f"CRLF line ending detected in {path.relative_to(REPO_ROOT).as_posix()}"
            )
        entries.append(
            {
                "path": path.relative_to(REPO_ROOT).as_posix(),
                "bytes": len(raw),
                "sha256": hashlib.sha256(raw).hexdigest(),
                "lf_only": True,
            }
        )

    bundle_hash = hashlib.sha256(
        "\n".join(f"{e['sha256']}  {e['path']}" for e in entries).encode("utf-8")
    ).hexdigest()

    return {
        "schema": "dcf25.artifact_manifest.v1",
        "directory": ROOT.relative_to(REPO_ROOT).as_posix(),
        "file_count": len(entries),
        "bundle_sha256": bundle_hash,
        "files": entries,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Verify committed manifest.json")
    args = parser.parse_args(argv)

    manifest = build_manifest()
    text = json.dumps(manifest, indent=2, sort_keys=False) + "\n"

    if args.check:
        if not MANIFEST_FILE.exists():
            print("FAIL: manifest.json missing", file=sys.stderr)
            return 1
        cur_bytes = MANIFEST_FILE.read_bytes()
        if b"\r\n" in cur_bytes:
            print("FAIL: manifest.json contains CRLF", file=sys.stderr)
            return 1
        if cur_bytes.decode("utf-8") != text:
            print("FAIL: manifest.json drifted from current artifact hashes", file=sys.stderr)
            return 1
        print(
            f"PASS: manifest.json verified ({manifest['file_count']} files, "
            f"bundle_sha256={manifest['bundle_sha256']})"
        )
        return 0

    MANIFEST_FILE.write_bytes(text.encode("utf-8"))
    print(
        f"WROTE manifest.json ({manifest['file_count']} files, "
        f"bundle_sha256={manifest['bundle_sha256']})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
