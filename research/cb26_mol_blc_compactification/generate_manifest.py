#!/usr/bin/env python3
"""Generate deterministic SHA256SUMS.txt and verify hygiene/integrity for CB26-MOL-BLC."""

from __future__ import annotations

import hashlib
import re
import sys
from pathlib import Path

H26_DIR = Path(__file__).resolve().parent
EXPECTED_PREFLIGHT_BLOB_SHA1 = "bc45006d675378ab963aae42dd3270939e25e150"

REQUIRED_FILES = [
    ".gitattributes",
    "README.md",
    "THEORY_NOTE.md",
    "REPORT.md",
    "VERDICT.md",
    "eval_stats.py",
    "evalmath_preflight.py",
    "mam02_frontier.py",
    "domains.py",
    "mol_architecture.py",
    "mol_blc_decomp.py",
    "intellect4_driver.py",
    "evalmath_cb26_gate.py",
    "plot_zaxis_frontiers.py",
    "run_cb26_mol_blc_benchmark.py",
    "generate_manifest.py",
    "test_cb26_mol_blc.py",
    "fixtures/arc2_official_public.json",
    "receipts/cb26_mol_blc_zaxis_benchmark.json",
    "receipts/intellect4_driver_campaign.json",
    "receipts/evalmath_cb26_qualification.json",
    "receipts/hive_shards/stagecraft/manifest.json",
    "receipts/hive_shards/stagecraft/records.jsonl",
    "receipts/hive_shards/sudoku/manifest.json",
    "receipts/hive_shards/sudoku/records.jsonl",
    "receipts/hive_shards/arc2/manifest.json",
    "receipts/hive_shards/arc2/records.jsonl",
    "receipts/hive_shards/arc3/manifest.json",
    "receipts/hive_shards/arc3/records.jsonl",
    "plots/zaxis_3d_surface_four_domains.png",
    "plots/zaxis_retention_curves_four_domains.png",
    "plots/blc_module_decomposition_and_codec.png",
]

FORBIDDEN_PATTERNS = [
    (r"C:\\" + r"Users\\", "local_windows_user_path"),
    (r"/Users/" + r"patri", "local_unix_user_path"),
    (r"D:\\" + r"bonsai-npu-models", "local_drive_model_path"),
    (r"pit_" + r"[A-Za-z0-9_-]{16,}", "prime_api_token"),
    (r"hf_" + r"[A-Za-z0-9]{20,}", "hf_token"),
    (r"ghp_" + r"[A-Za-z0-9]{20,}", "gh_token"),
    (r"edil" + r"medeiros", "restricted_external_contributor_mention"),
]

TEXT_EXTS = {".py", ".md", ".json", ".jsonl", ".txt", ".gitattributes"}
PATH_EXEMPT_SCRIPTS = {"generate_manifest.py"}


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    h.update(p.read_bytes())
    return h.hexdigest()


def git_blob_sha1(p: Path) -> str:
    raw = p.read_bytes()
    return hashlib.sha1(f"blob {len(raw)}\0".encode("ascii") + raw).hexdigest()


def main() -> None:
    missing = [rel for rel in REQUIRED_FILES if not (H26_DIR / rel).is_file()]
    if missing:
        print("[CB26-MOL-BLC Manifest] MISSING REQUIRED FILES:", missing)
        sys.exit(1)

    em_blob = git_blob_sha1(H26_DIR / "evalmath_preflight.py")
    assert em_blob == EXPECTED_PREFLIGHT_BLOB_SHA1, (
        f"evalmath_preflight.py blob mismatch: {em_blob} != {EXPECTED_PREFLIGHT_BLOB_SHA1}"
    )

    files = sorted(
        p for p in H26_DIR.rglob("*")
        if p.is_file()
        and "__pycache__" not in p.parts
        and "domain_checkpoints" not in p.parts
        and p.name != "SHA256SUMS.txt"
        and not p.name.endswith(".pyc")
    )
    bad_bins = [p.relative_to(H26_DIR).as_posix() for p in files if p.suffix in (".npz", ".pt", ".safetensors")]
    assert not bad_bins, f"Raw binary weight/activation files must not be committed: {bad_bins}"

    total_bytes = sum(p.stat().st_size for p in files)
    assert total_bytes <= 100 * 1024 * 1024, f"CB26-MOL-BLC exceeds 100 MB: {total_bytes}"

    violations: list[str] = []
    crlf_files: list[str] = []
    for p in files:
        if p.suffix in TEXT_EXTS or p.name == ".gitattributes":
            raw = p.read_bytes()
            if p.name != "evalmath_preflight.py" and b"\r\n" in raw:
                crlf_files.append(p.relative_to(H26_DIR).as_posix())
            txt = raw.decode("utf-8", errors="ignore")
            for pat, label in FORBIDDEN_PATTERNS:
                if p.name in PATH_EXEMPT_SCRIPTS and label.startswith("local_"):
                    continue
                if p.name == "generate_manifest.py" and label.startswith("restricted_"):
                    continue
                if re.search(pat, txt, flags=re.IGNORECASE):
                    violations.append(f"{p.relative_to(H26_DIR).as_posix()}: {label}")

    if violations or crlf_files:
        print("[CB26-MOL-BLC Hygiene] FAILED:", {"violations": violations, "crlf_files": crlf_files})
        sys.exit(1)

    lines = [f"{sha256_file(p)}  {p.relative_to(H26_DIR).as_posix()}" for p in files]
    (H26_DIR / "SHA256SUMS.txt").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    print(
        f"[CB26-MOL-BLC Manifest] {len(files)} files hashed "
        f"({total_bytes / 1024:.1f} KiB, 0 hygiene violations, 0 CRLF, evalmath_preflight={em_blob[:8]}) -> SHA256SUMS.txt"
    )


if __name__ == "__main__":
    main()
