#!/usr/bin/env python3
"""Deterministic Lean 4.34.1 formal kernel audit for DCF-25.

Runs `SpectralRegimeLocus.lean` through Lean 4.34.1 (pure `Init`, zero Mathlib),
verifies zero `sorry`/`admit`/custom axioms, checks every `#print axioms` output
against `{propext, Classical.choice, Quot.sound}`, and emits deterministic
`formal_axioms.txt` and `formal_receipt.json` (LF-only, no local paths).

Usage:
  python formal_audit.py            # run Lean audit and write receipt + axioms
  python formal_audit.py --check    # verify committed receipt + axioms match
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
LEAN_FILE = ROOT / "SpectralRegimeLocus.lean"
RECEIPT_FILE = ROOT / "formal_receipt.json"
AXIOMS_FILE = ROOT / "formal_axioms.txt"
EXPECTED_TOOLCHAIN = "leanprover/lean4:v4.34.1"
EXPECTED_VERSION_PREFIX = "4.34.1"
ALLOWED_AXIOMS = ("Classical.choice", "Quot.sound", "propext")

EXPECTED_AUDITED_THEOREMS = [
    "DCF25.SpectralRegimeLocus.weighted_one_step_contraction",
    "DCF25.SpectralRegimeLocus.unweighted_one_step_contraction",
    "DCF25.SpectralRegimeLocus.weighted_iter_contraction",
    "DCF25.SpectralRegimeLocus.fixed_point_unique",
    "DCF25.SpectralRegimeLocus.a_posteriori_fixed_point_bound",
    "DCF25.SpectralRegimeLocus.finite_step_error_bound",
    "DCF25.SpectralRegimeLocus.damped_operator_contraction",
    "DCF25.SpectralRegimeLocus.regime_patch_join_locus",
    "DCF25.SpectralRegimeLocus.regime_patch_join_comm_safe",
    "DCF25.SpectralRegimeLocus.regime_patch_join_bound_comm",
    "DCF25.SpectralRegimeLocus.regime_patch_join_assoc_safe",
    "DCF25.SpectralRegimeLocus.regime_patch_atlas_sound",
    "DCF25.SpectralRegimeLocus.safe_router_zero_false_safe",
    "DCF25.SpectralRegimeLocus.frustrated_cycle_oscillates",
    "DCF25.SpectralRegimeLocus.frustrated_cycle_no_contraction_cert",
    "DCF25.SpectralRegimeLocus.ferromagnetic_loop_three_fixed_points",
    "DCF25.SpectralRegimeLocus.ferromagnetic_loop_no_contraction_cert",
    "DCF25.SpectralRegimeLocus.weighted_cert_strictly_stronger_than_unweighted",
    "DCF25.SpectralRegimeLocus.acyclic_nonbacktracking_admits_contraction_cert",
    "DCF25.SpectralRegimeLocus.spectral_patch_join_sound",
]


def resolve_lean_cmd(explicit: str | None = None) -> list[str]:
    """Return command prefix invoking Lean 4.34.1 without hardcoding user paths."""
    if explicit:
        return [explicit]
    env_bin = os.environ.get("DCF25_LEAN_BIN")
    if env_bin:
        return [env_bin]
    elan = shutil.which("elan")
    if elan is None:
        cand = Path.home() / ".elan" / "bin" / ("elan.exe" if os.name == "nt" else "elan")
        if cand.exists():
            elan = str(cand)
    if elan is not None:
        return [elan, "run", EXPECTED_TOOLCHAIN, "lean"]
    lean = shutil.which("lean")
    if lean is not None:
        return [lean]
    raise RuntimeError("Neither `elan` nor `lean` found; install Lean 4.34.1.")


def strip_lean_comments(src: str) -> str:
    """Remove block `/- ... -/` (nested) and line `-- ...` comments."""
    out: list[str] = []
    i = 0
    n = len(src)
    depth = 0
    while i < n:
        if depth == 0 and src[i : i + 2] == "--":
            while i < n and src[i] != "\n":
                i += 1
            continue
        if src[i : i + 2] == "/-":
            depth += 1
            i += 2
            continue
        if depth > 0 and src[i : i + 2] == "-/":
            depth -= 1
            i += 2
            continue
        if depth == 0:
            out.append(src[i])
        i += 1
    return "".join(out)


def scan_source(src: str) -> dict:
    clean = strip_lean_comments(src)
    theorems = re.findall(r"^\s*theorem\s+([A-Za-z0-9_']+)", clean, flags=re.MULTILINE)
    forbidden_patterns = {
        "sorry": r"\bsorry\b",
        "admit": r"\badmit\b",
        "axiom": r"^\s*axiom\b",
        "unsafe": r"\bunsafe\b",
        "partial": r"^\s*partial\b",
        "implemented_by": r"\bimplemented_by\b",
        "extern": r"@\[[^\]]*\bextern\b",
        "mathlib_import": r"^\s*import\s+Mathlib\b",
    }
    hits = {
        name: len(re.findall(pat, clean, flags=re.MULTILINE))
        for name, pat in forbidden_patterns.items()
    }
    return {
        "all_theorems": theorems,
        "total_theorem_count": len(theorems),
        "forbidden_token_hits": hits,
    }


def parse_axioms_output(stdout: str) -> dict[str, list[str]]:
    """Parse Lean `#print axioms` output (including multi-line wrapped lists)."""
    results: dict[str, list[str]] = {}
    no_ax_re = re.compile(r"^'([^']+)' does not depend on any axioms$")
    dep_re = re.compile(r"^'([^']+)' depends on axioms: \[(.*)\]$", flags=re.DOTALL)

    blocks: list[str] = []
    cur: list[str] = []
    for raw_line in stdout.replace("\r\n", "\n").split("\n"):
        line = raw_line.strip()
        if not line:
            continue
        if line.startswith("'"):
            if cur:
                blocks.append(" ".join(cur))
            cur = [line]
        elif cur:
            cur.append(line)
    if cur:
        blocks.append(" ".join(cur))

    for blk in blocks:
        m0 = no_ax_re.match(blk)
        if m0:
            results[m0.group(1)] = []
            continue
        m1 = dep_re.match(blk)
        if m1:
            items = [tok.strip() for tok in m1.group(2).split(",") if tok.strip()]
            results[m1.group(1)] = sorted(items)
            continue
        raise ValueError(f"Unrecognized Lean axiom output line: {blk!r}")
    return results


def run_audit(lean_override: str | None = None) -> tuple[dict, str]:
    raw_bytes = LEAN_FILE.read_bytes()
    if b"\r\n" in raw_bytes:
        raise ValueError("SpectralRegimeLocus.lean contains CRLF line endings")
    src = raw_bytes.decode("utf-8")
    source_sha = hashlib.sha256(raw_bytes).hexdigest()
    scan = scan_source(src)
    bad_hits = {k: v for k, v in scan["forbidden_token_hits"].items() if v > 0}
    if bad_hits:
        raise RuntimeError(f"Forbidden Lean tokens found: {bad_hits}")

    cmd = resolve_lean_cmd(lean_override)
    ver_proc = subprocess.run(
        [*cmd, "--version"],
        capture_output=True,
        text=True,
        check=True,
    )
    ver_line = ver_proc.stdout.strip().splitlines()[0]
    m_ver = re.search(r"version\s+([0-9]+\.[0-9]+\.[0-9]+)", ver_line)
    lean_version = m_ver.group(1) if m_ver else ver_line
    if not lean_version.startswith(EXPECTED_VERSION_PREFIX):
        raise RuntimeError(
            f"Expected Lean {EXPECTED_VERSION_PREFIX}, got {lean_version!r} ({ver_line!r})"
        )

    proc = subprocess.run(
        [*cmd, LEAN_FILE.name],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"Lean verification failed (rc={proc.returncode}):\n{proc.stdout}\n{proc.stderr}"
        )
    if proc.stderr.strip():
        raise RuntimeError(f"Unexpected Lean stderr:\n{proc.stderr}")

    axioms_map = parse_axioms_output(proc.stdout)
    missing = [t for t in EXPECTED_AUDITED_THEOREMS if t not in axioms_map]
    extra = [t for t in axioms_map if t not in EXPECTED_AUDITED_THEOREMS]
    if missing or extra:
        raise RuntimeError(f"Audited theorem mismatch: missing={missing}, extra={extra}")

    observed_axioms = sorted({a for axs in axioms_map.values() for a in axs})
    disallowed = [a for a in observed_axioms if a not in ALLOWED_AXIOMS]
    if disallowed:
        raise RuntimeError(f"Disallowed axioms detected: {disallowed}")

    axiom_lines = []
    for thm in EXPECTED_AUDITED_THEOREMS:
        axs = axioms_map[thm]
        if not axs:
            axiom_lines.append(f"'{thm}' does not depend on any axioms")
        else:
            axiom_lines.append(f"'{thm}' depends on axioms: [{', '.join(axs)}]")
    axioms_text = "\n".join(axiom_lines) + "\n"
    axioms_sha = hashlib.sha256(axioms_text.encode("utf-8")).hexdigest()

    receipt = {
        "schema": "dcf25.formal_audit.v1",
        "status": "PASS",
        "lean_toolchain": EXPECTED_TOOLCHAIN,
        "lean_version": lean_version,
        "source_file": "research/dcf25_spectral_regime_locus/SpectralRegimeLocus.lean",
        "source_sha256": source_sha,
        "axioms_file": "research/dcf25_spectral_regime_locus/formal_axioms.txt",
        "axioms_sha256": axioms_sha,
        "total_theorem_count": scan["total_theorem_count"],
        "audited_theorem_count": len(EXPECTED_AUDITED_THEOREMS),
        "all_theorems": scan["all_theorems"],
        "audited_theorems": [
            {"name": thm, "axioms": axioms_map[thm]} for thm in EXPECTED_AUDITED_THEOREMS
        ],
        "allowed_axioms": list(ALLOWED_AXIOMS),
        "observed_axioms": observed_axioms,
        "forbidden_token_hits": scan["forbidden_token_hits"],
        "pure_init_no_mathlib": True,
    }
    return receipt, axioms_text


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Verify committed artifacts match")
    parser.add_argument("--lean", default=None, help="Explicit path to lean executable")
    args = parser.parse_args(argv)

    receipt, axioms_text = run_audit(args.lean)
    receipt_text = json.dumps(receipt, indent=2, sort_keys=False) + "\n"

    if args.check:
        cur_axioms = AXIOMS_FILE.read_bytes().decode("utf-8")
        cur_receipt = RECEIPT_FILE.read_bytes().decode("utf-8")
        if cur_axioms != axioms_text:
            print("FAIL: formal_axioms.txt drifted from Lean kernel output", file=sys.stderr)
            return 1
        if cur_receipt != receipt_text:
            print("FAIL: formal_receipt.json drifted from Lean kernel audit", file=sys.stderr)
            return 1
        print(
            f"PASS: Lean {receipt['lean_version']} verified "
            f"{receipt['total_theorem_count']} theorems "
            f"({receipt['audited_theorem_count']} axiom-audited, "
            f"axioms={receipt['observed_axioms']})"
        )
        return 0

    AXIOMS_FILE.write_bytes(axioms_text.encode("utf-8"))
    RECEIPT_FILE.write_bytes(receipt_text.encode("utf-8"))
    print(
        f"WROTE formal_axioms.txt & formal_receipt.json: Lean {receipt['lean_version']}, "
        f"{receipt['total_theorem_count']} total theorems, "
        f"{receipt['audited_theorem_count']} axiom-audited, "
        f"axioms={receipt['observed_axioms']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
