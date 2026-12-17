#!/usr/bin/env python3
"""Hash and verify the AEG-02 reproducibility bundle."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
MANIFEST = HERE / "manifest.json"
BASE_COMMIT = "831276e11d4a1a476570b856b72925cb06c8058a"
SCOPE = "AEG-02 algebraic exceptional-locus verifier deliverable plus hosted workflow; manifest excludes itself"


def inventory() -> list[dict[str, object]]:
    paths = [
        p
        for p in HERE.iterdir()
        if p.is_file()
        and p.suffix in {".json", ".lean", ".md", ".py", ".txt"}
        and p != MANIFEST
    ]
    wf = ROOT / ".github/workflows/aeg02-algebraic-locus.yml"
    if wf.exists():
        paths.append(wf)
    result: list[dict[str, object]] = []
    for path in sorted(paths, key=lambda p: p.relative_to(ROOT).as_posix()):
        if not path.resolve().is_relative_to(ROOT):
            raise ValueError("Inventory path escapes repository")
        data = path.read_bytes()
        rel = path.relative_to(ROOT).as_posix()
        if not data:
            raise ValueError(f"Empty input: {rel}")
        if b"\r\n" in data:
            raise ValueError(f"CRLF line endings detected in: {rel}")
        result.append(
            {
                "path": rel,
                "bytes": len(data),
                "sha256": hashlib.sha256(data).hexdigest(),
            }
        )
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
        print(json.dumps({"status": "AEG02_MANIFEST_BUILT", "files": len(bundle["files"])}))
    elif sys.argv[1:]:
        raise SystemExit("usage: python manifest.py [build]")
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
            raise ValueError("Manifest differs from complete AEG-02 inventory")
        print(
            json.dumps(
                {
                    "status": "AEG02_MANIFEST_PASS",
                    "files": len(expected["files"]),
                    "bytes": sum(int(x["bytes"]) for x in expected["files"]),
                }
            )
        )


if __name__ == "__main__":
    main()
