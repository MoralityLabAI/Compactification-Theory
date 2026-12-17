"""NOR-10C deterministic manifest generator and verifier (POSIX paths, LF-only)."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
MANIFEST_FILE = HERE / "manifest.json"

TRACKED_FILES = (
    "REPORT.md",
    "SaddleManifold.lean",
    "formal_audit.py",
    "formal_axioms.txt",
    "formal_receipt.json",
    "heldout_audit.py",
    "manifest.py",
    "receipt.json",
    "saddle_geometry.py",
    "test_nor10c.py",
)

FORBIDDEN_SUBSTRINGS = (
    "C:" + chr(92) + "Users",
    "C:" + "/Users",
    "D:" + chr(92) + "chs-worktrees",
    "D:" + "/chs-worktrees",
    "pat" + "ri",
)


def build_manifest() -> dict:
    entries = []
    for name in sorted(TRACKED_FILES):
        p = HERE / name
        if not p.exists():
            raise FileNotFoundError(f"Missing tracked NOR-10C artifact: {name}")
        raw = p.read_bytes()
        if b"\r\n" in raw:
            raise AssertionError(f"CRLF line ending detected in {name}")
        text = raw.decode("utf-8")
        for bad in FORBIDDEN_SUBSTRINGS:
            if bad in text:
                raise AssertionError(f"Forbidden local path substring {bad!r} in {name}")
        rel = p.relative_to(ROOT).as_posix()
        entries.append(
            {
                "path": rel,
                "bytes": len(raw),
                "sha256": hashlib.sha256(raw).hexdigest(),
            }
        )
    digest_input = "\n".join(f"{e['sha256']}  {e['path']}" for e in entries) + "\n"
    return {
        "schema": "nor10c.heldout_separatrix.manifest.v1",
        "directory": HERE.relative_to(ROOT).as_posix(),
        "file_count": len(entries),
        "bundle_sha256": hashlib.sha256(digest_input.encode("utf-8")).hexdigest(),
        "files": entries,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--write", action="store_true", help="Write manifest.json")
    ap.add_argument("--check", action="store_true", help="Verify manifest.json matches disk")
    args = ap.parse_args()

    manifest = build_manifest()
    blob = json.dumps(manifest, indent=2, sort_keys=True) + "\n"

    if args.write:
        MANIFEST_FILE.write_bytes(blob.encode("utf-8"))
    if args.check:
        if not MANIFEST_FILE.exists():
            raise AssertionError("manifest.json missing")
        if MANIFEST_FILE.read_bytes() != blob.encode("utf-8"):
            raise AssertionError("manifest.json drifted from tracked NOR-10C files")

    print(
        json.dumps(
            {
                "file_count": manifest["file_count"],
                "bundle_sha256": manifest["bundle_sha256"],
                "checked": args.check,
            }
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
