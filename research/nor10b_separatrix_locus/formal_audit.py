"""NOR-10B formal audit: verify SeparatrixLocus.lean under Lean 4.34.1.

Checks:
  1. Pure Lean 4.34.1 compiler version (zero Mathlib imports).
  2. Source contains zero sorry / admit / custom axiom declarations.
  3. Compilation succeeds cleanly with returncode 0 and zero errors/warnings.
  4. All 27 audited NOR10B theorems print only standard Lean axioms
     ({propext, Classical.choice, Quot.sound}).
  5. Writes OS-independent, deterministic LF-only formal_axioms.txt and
     formal_receipt.json (never recording local paths or host-specific binaries).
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

HERE = Path(__file__).resolve().parent
LEAN_FILE = HERE / "SeparatrixLocus.lean"
RECEIPT_FILE = HERE / "formal_receipt.json"
AXIOMS_FILE = HERE / "formal_axioms.txt"
EXPECTED_VERSION = "4.34.1"
ALLOWED_AXIOMS = frozenset({"propext", "Classical.choice", "Quot.sound"})

AUDITED_THEOREMS = (
    "basin_join_sound",
    "basin_join_comm_bound",
    "basin_join_assoc_bound",
    "basin_join_idem_bound",
    "basin_join_comm_region",
    "finite_join_sound",
    "finite_join_complement_sound",
    "exceptional_locus_antitone",
    "enters_and_persists",
    "block_invariant_persists",
    "disjoint_invariant_balls_disjoint_basins",
    "disjoint_block_invariant_balls_disjoint_basins",
    "discrete_intermediate_transition",
    "two_basin_separatrix_straddle",
    "two_basin_resolved_straddle",
    "bisection_bracket_invariant",
    "saddle_balls_disjoint",
    "saddle_B1_invariant",
    "saddle_B2_invariant",
    "separatrix_entry_time_diverges",
    "no_global_uniform_bound_without_tube",
    "tube_exclusion_certifies_uniform_bound",
    "contracting_ball_invariant",
    "contracting_ball_iter_bound",
    "all_depth_patch_error_bound",
    "one_bit_multi_basin_compactification",
    "zero_bit_merging_obstruction",
)


def resolve_lean_cmd(lean_arg: str | None) -> list[str]:
    if lean_arg:
        return [lean_arg]
    env_lean = os.environ.get("NOR10B_LEAN")
    if env_lean:
        return [env_lean]
    elan = shutil.which("elan")
    if elan:
        return [elan, "run", f"leanprover/lean4:v{EXPECTED_VERSION}", "lean"]
    lean = shutil.which("lean")
    if lean:
        return [lean]
    raise FileNotFoundError(
        f"Lean {EXPECTED_VERSION} executable not found; pass --lean or set NOR10B_LEAN"
    )


def strip_lean_comments(text: str) -> str:
    text = re.sub(r"/-.*?-/", "", text, flags=re.DOTALL)
    text = re.sub(r"--[^\n]*", "", text)
    return text


def scan_source(source: Path) -> dict:
    raw = source.read_bytes()
    if b"\r\n" in raw:
        raise AssertionError("SeparatrixLocus.lean must use LF line endings only")
    text = raw.decode("utf-8")
    code = strip_lean_comments(text)
    imports = re.findall(r"^\s*import\s+\S+", code, flags=re.MULTILINE)
    theorems = re.findall(r"^\s*theorem\s+([A-Za-z0-9_']+)", code, flags=re.MULTILINE)
    forbidden = {
        "sorry": bool(re.search(r"\bsorry\b", code)),
        "admit": bool(re.search(r"\badmit\b", code)),
        "axiom": bool(re.search(r"^\s*axiom\b", code, flags=re.MULTILINE)),
        "mathlib_import": any("Mathlib" in imp for imp in imports),
    }
    return {
        "source_file": source.name,
        "source_sha256": hashlib.sha256(raw).hexdigest(),
        "source_bytes": len(raw),
        "imports": imports,
        "total_theorem_declarations": len(theorems),
        "theorem_names": theorems,
        "forbidden_tokens": forbidden,
    }


def parse_axioms(stdout: str) -> dict[str, list[str]]:
    axioms: dict[str, list[str]] = {}
    dep_pat = re.compile(r"^'NOR10B\.([A-Za-z0-9_']+)' depends on axioms: \[([^]]*)\]$")
    none_pat = re.compile(r"^'NOR10B\.([A-Za-z0-9_']+)' does not depend on any axioms$")
    for raw_line in stdout.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        m_dep = dep_pat.match(line)
        if m_dep:
            name = m_dep.group(1)
            ax_list = [a.strip() for a in m_dep.group(2).split(",") if a.strip()]
            axioms[name] = ax_list
            continue
        m_none = none_pat.match(line)
        if m_none:
            axioms[m_none.group(1)] = []
    return axioms


def run_audit(lean_arg: str | None = None) -> tuple[dict, str]:
    cmd = resolve_lean_cmd(lean_arg)
    ver_proc = subprocess.run(
        [*cmd, "--version"],
        capture_output=True,
        text=True,
        check=True,
        timeout=30,
    )
    ver_out = ver_proc.stdout.strip()
    m_ver = re.search(r"version\s+(\d+\.\d+\.\d+)", ver_out)
    if not m_ver:
        raise AssertionError(f"Could not parse Lean version from: {ver_out}")
    lean_version = m_ver.group(1)
    if lean_version != EXPECTED_VERSION:
        raise AssertionError(f"Expected Lean {EXPECTED_VERSION}, got {lean_version}")

    src_info = scan_source(LEAN_FILE)
    if any(src_info["forbidden_tokens"].values()):
        raise AssertionError(f"Forbidden token found in Lean source: {src_info['forbidden_tokens']}")

    proc = subprocess.run(
        [*cmd, str(LEAN_FILE)],
        capture_output=True,
        text=True,
        timeout=120,
    )
    stdout_lf = proc.stdout.replace("\r\n", "\n")
    stderr_lf = proc.stderr.replace("\r\n", "\n")
    axioms = parse_axioms(stdout_lf)

    expected_set = set(AUDITED_THEOREMS)
    found_set = set(axioms.keys())
    all_standard = all(set(v) <= ALLOWED_AXIOMS for v in axioms.values())
    passed = (
        proc.returncode == 0
        and stderr_lf.strip() == ""
        and expected_set == found_set
        and all_standard
        and "sorryAx" not in stdout_lf
        and "error:" not in stdout_lf
        and "warning:" not in stdout_lf
    )
    if not passed:
        raise AssertionError(
            f"Lean audit failed: rc={proc.returncode}, missing={sorted(expected_set - found_set)}, "
            f"extra={sorted(found_set - expected_set)}, stderr={stderr_lf!r}"
        )

    axioms_lines = [line.strip() for line in stdout_lf.splitlines() if line.strip()]
    axioms_text = "\n".join(axioms_lines) + "\n"
    axioms_sha = hashlib.sha256(axioms_text.encode("utf-8")).hexdigest()

    receipt = {
        "schema": "nor10b.separatrix_locus.formal_audit.v1",
        "lean_version": lean_version,
        "zero_mathlib": len(src_info["imports"]) == 0,
        "source_file": src_info["source_file"],
        "source_sha256": src_info["source_sha256"],
        "source_bytes": src_info["source_bytes"],
        "total_theorem_declarations": src_info["total_theorem_declarations"],
        "audited_theorem_count": len(AUDITED_THEOREMS),
        "audited_theorems": list(AUDITED_THEOREMS),
        "axioms_by_theorem": {k: axioms[k] for k in AUDITED_THEOREMS},
        "distinct_axioms_used": sorted({a for vals in axioms.values() for a in vals}),
        "allowed_axioms": sorted(ALLOWED_AXIOMS),
        "zero_sorry_or_admit": True,
        "formal_axioms_file": AXIOMS_FILE.name,
        "formal_axioms_sha256": axioms_sha,
        "passed": True,
        "theorem_families": {
            "multi_basin_finite_join_algebra": [
                "basin_join_sound",
                "basin_join_comm_bound",
                "basin_join_assoc_bound",
                "basin_join_idem_bound",
                "basin_join_comm_region",
                "finite_join_sound",
                "finite_join_complement_sound",
                "exceptional_locus_antitone",
                "enters_and_persists",
                "block_invariant_persists",
            ],
            "disjoint_basin_obstruction_and_separatrix_straddle": [
                "disjoint_invariant_balls_disjoint_basins",
                "disjoint_block_invariant_balls_disjoint_basins",
                "discrete_intermediate_transition",
                "two_basin_separatrix_straddle",
                "two_basin_resolved_straddle",
                "bisection_bracket_invariant",
            ],
            "exact_rational_separatrix_entry_time_divergence": [
                "saddle_balls_disjoint",
                "saddle_B1_invariant",
                "saddle_B2_invariant",
                "separatrix_entry_time_diverges",
                "no_global_uniform_bound_without_tube",
                "tube_exclusion_certifies_uniform_bound",
            ],
            "all_depth_multi_basin_compactification_error": [
                "contracting_ball_invariant",
                "contracting_ball_iter_bound",
                "all_depth_patch_error_bound",
                "one_bit_multi_basin_compactification",
                "zero_bit_merging_obstruction",
            ],
        },
    }
    return receipt, axioms_text


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--lean", type=str, default=None, help="Path to Lean 4.34.1 executable")
    ap.add_argument("--write", action="store_true", help="Write formal_receipt.json and formal_axioms.txt")
    ap.add_argument("--check", action="store_true", help="Verify freshly generated output matches committed files")
    args = ap.parse_args()

    receipt, axioms_text = run_audit(args.lean)
    receipt_text = json.dumps(receipt, indent=2, sort_keys=True) + "\n"

    if args.write:
        AXIOMS_FILE.write_bytes(axioms_text.encode("utf-8"))
        RECEIPT_FILE.write_bytes(receipt_text.encode("utf-8"))

    if args.check:
        if not RECEIPT_FILE.exists() or not AXIOMS_FILE.exists():
            raise AssertionError("Committed formal_receipt.json or formal_axioms.txt missing")
        if AXIOMS_FILE.read_bytes() != axioms_text.encode("utf-8"):
            raise AssertionError("formal_axioms.txt drifted from Lean 4.34.1 audit output")
        if RECEIPT_FILE.read_bytes() != receipt_text.encode("utf-8"):
            raise AssertionError("formal_receipt.json drifted from Lean 4.34.1 audit output")

    print(
        json.dumps(
            {
                "passed": receipt["passed"],
                "lean_version": receipt["lean_version"],
                "total_theorems": receipt["total_theorem_declarations"],
                "audited_theorems": receipt["audited_theorem_count"],
                "distinct_axioms_used": receipt["distinct_axioms_used"],
            }
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
