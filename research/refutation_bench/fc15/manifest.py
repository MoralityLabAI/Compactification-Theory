#!/usr/bin/env python3
"""Hash and verify the FC-15 reproducibility bundle (LF, POSIX relative paths)."""
from __future__ import annotations

from pathlib import Path
import hashlib
import json
import re
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
MANIFEST = HERE / "manifest.json"
BASE_COMMIT = "edebcdb6608917c8993311f3665f8e9d0b46ee21"
SCOPE = "FC-15 deliverable plus hosted workflow; manifest excludes itself"

LOCAL_PATH_RE = re.compile(
    r"(?i)(?:[a-z]:[/\\](?:users|chs-worktrees|bonsai-npu|program files)[/\\]|/(?:users|home)/[a-z0-9._-]+/)"
)


def inventory() -> list[dict[str, object]]:
    paths = [
        p for p in HERE.iterdir()
        if p.is_file()
        and p.suffix in {".json", ".md", ".py", ".txt"}
        and p != MANIFEST
    ]
    wf = ROOT / ".github/workflows/fc15-npu-neural-prover.yml"
    if wf.exists():
        paths.append(wf)
    result: list[dict[str, object]] = []
    for path in sorted(paths, key=lambda p: p.relative_to(ROOT).as_posix()):
        if not path.resolve().is_relative_to(ROOT.resolve()):
            raise ValueError("Inventory path escapes repository")
        data = path.read_bytes()
        rel = path.relative_to(ROOT).as_posix()
        if not data:
            raise ValueError(f"Empty input: {rel}")
        if b"\r\n" in data:
            raise ValueError(f"CRLF line endings found in {rel}; LF required")
        text = data.decode("utf-8")
        if LOCAL_PATH_RE.search(text):
            raise ValueError(f"Forbidden local path pattern found in {rel}")
        result.append({
            "path": rel,
            "bytes": len(data),
            "sha256": hashlib.sha256(data).hexdigest(),
        })
    return result


def main() -> None:
    if sys.argv[1:] == ["build"]:
        bundle = {
            "version": 1,
            "base_commit": BASE_COMMIT,
            "scope": SCOPE,
            "files": inventory(),
        }
        MANIFEST.write_text(json.dumps(bundle, indent=2) + "\n", encoding="utf-8", newline="\n")
        print(json.dumps({
            "status": "FC15_MANIFEST_BUILT",
            "files": len(bundle["files"]),
            "bytes": sum(int(x["bytes"]) for x in bundle["files"]),
        }))
    elif sys.argv[1:]:
        raise SystemExit("usage: python3 manifest.py [build]")
    else:
        expected = json.loads(MANIFEST.read_text(encoding="utf-8"))
        if (
            not isinstance(expected, dict)
            or set(expected) != {"version", "base_commit", "scope", "files"}
            or type(expected["version"]) is not int
            or expected["version"] != 1
            or expected["base_commit"] != BASE_COMMIT
            or expected["scope"] != SCOPE
            or not isinstance(expected["files"], list)
            or not expected["files"]
        ):
            raise ValueError("Invalid manifest metadata or empty inventory")
        if expected["files"] != inventory():
            raise ValueError("Manifest differs from complete FC-15 inventory")
        print(json.dumps({
            "status": "FC15_MANIFEST_PASS",
            "files": len(expected["files"]),
            "bytes": sum(int(x["bytes"]) for x in expected["files"]),
        }))


if __name__ == "__main__":
    main()
