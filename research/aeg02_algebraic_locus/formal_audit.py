#!/usr/bin/env python3
"""Compile AEG02Algebraic.lean with Lean 4.34.1 and audit all theorem axioms."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
SOURCE = HERE / "AEG02Algebraic.lean"
RECEIPT = HERE / "formal_receipt.json"
AXIOMS_TXT = HERE / "formal_axioms.txt"
ALLOWED_AXIOMS = {"propext", "Classical.choice", "Quot.sound"}

THEOREMS = [
    "AEG02.int_sq_nonneg",
    "AEG02.int_sq_le_mono",
    "AEG02.int_sq_strict_mono",
    "AEG02.nonsquare_bracket_pos",
    "AEG02.nonsquare_bracket_sound",
    "AEG02.nat_coprime_sq_dvd_one",
    "AEG02.nat_rat_sq_is_nat_sq",
    "AEG02.int_rat_sq_is_int_sq",
    "AEG02.nonsquare_bracket_blocks_rat_sq",
    "AEG02.ghz_hyperdet",
    "AEG02.hyperdet_swapUV",
    "AEG02.hyperdet_swapUW",
    "AEG02.hyperdet_gl2_u",
    "AEG02.hyperdet_gl2_v",
    "AEG02.hyperdet_gl2_w",
    "AEG02.hyperdet_scale",
    "AEG02.rank2_eq_orbit_ghz",
    "AEG02.rank2_hyperdet_formula",
    "AEG02.minorU_scale",
    "AEG02.minorV_scale",
    "AEG02.minorW_scale",
    "AEG02.rank2_all_minorU_zero",
    "AEG02.rank2_all_minorV_zero",
    "AEG02.rank2_all_minorW_zero",
    "AEG02.rank2_over_q_hyperdet_is_int_sq",
    "AEG02.obstructed_neg_det_sound",
    "AEG02.obstructed_nonsquare_sound",
    "AEG02.obstructed_vdet_minors_sound",
    "AEG02.tensor_verdicts_mutually_exclusive",
    "AEG02.cr_mul_zero",
    "AEG02.cr_zero_mul",
    "AEG02.cr_right_distrib",
    "AEG02.quotient_mul_divides",
    "AEG02.quotient_mul_nonzero_factors",
    "AEG02.quotient_mul_unique",
    "AEG02.divides_add",
    "AEG02.divides_mul_left",
    "AEG02.bezout_coprime_sound",
    "AEG02.bezout_list_coprime_sound",
    "AEG02.gcd_certificate_sound",
    "AEG02.linear_dep_implies_wronskian2_zero",
    "AEG02.linear_dep_implies_wronskian3_zero",
    "AEG02.vojta_verdicts_exclusive_r2",
    "AEG02.vojta_verdicts_exclusive_r3",
    "AEG02.two_tier_authorization_sound",
]


def resolve_lean() -> list[str]:
    explicit = os.environ.get("AEG02_LEAN_BIN")
    if explicit:
        return [explicit]
    for candidate in (Path.home() / ".elan/bin/elan.exe", Path.home() / ".elan/bin/elan"):
        if candidate.exists():
            return [str(candidate), "run", "leanprover/lean4:v4.34.1", "lean"]
    return ["lean"]


def audit() -> tuple[dict, str]:
    lean_cmd = resolve_lean()
    ver = subprocess.run(lean_cmd + ["--version"], capture_output=True, text=True, check=True).stdout.strip()
    m_ver = re.search(r"version\s+([0-9.]+)", ver)
    m_com = re.search(r"commit\s+([0-9a-f]+)", ver)
    if not m_ver or m_ver.group(1) != "4.34.1":
        raise SystemExit(f"Expected Lean 4.34.1, got: {ver}")

    raw = SOURCE.read_bytes()
    if b"\r\n" in raw:
        raw = raw.replace(b"\r\n", b"\n")
        SOURCE.write_bytes(raw)
    src_text = raw.decode("utf-8")
    for bad in ("sorry", "admit", "axiom "):
        if re.search(rf"\b{bad.strip()}\b", src_text) if bad.strip() != "axiom" else re.search(r"^\s*axiom\b", src_text, re.MULTILINE):
            raise SystemExit(f"Forbidden token {bad!r} found in {SOURCE.name}")

    with tempfile.TemporaryDirectory(prefix="aeg02-lean-") as td:
        tmp = Path(td) / "Audit.lean"
        trailer = "\n".join(f"#print axioms {t}" for t in THEOREMS) + "\n"
        tmp.write_bytes(raw + b"\n" + trailer.encode("utf-8"))
        res = subprocess.run(lean_cmd + [str(tmp)], capture_output=True, text=True)
        if res.returncode != 0:
            raise SystemExit(f"Lean compilation failed:\n{res.stdout}\n{res.stderr}")
        if res.stderr.strip():
            raise SystemExit(f"Unexpected Lean stderr:\n{res.stderr}")
        lines = [ln.strip() for ln in res.stdout.replace("\r\n", "\n").splitlines() if ln.strip()]

    if len(lines) != len(THEOREMS):
        raise SystemExit(f"Expected {len(THEOREMS)} axiom lines, got {len(lines)}:\n" + "\n".join(lines))

    parsed = []
    used: set[str] = set()
    for expected_name, line in zip(THEOREMS, lines):
        m_none = re.fullmatch(r"'([^']+)' does not depend on any axioms", line)
        m_some = re.fullmatch(r"'([^']+)' depends on axioms: \[([^\]]*)\]", line)
        if m_none:
            name, axs = m_none.group(1), []
        elif m_some:
            name = m_some.group(1)
            axs = sorted(a.strip() for a in m_some.group(2).split(",") if a.strip())
        else:
            raise SystemExit(f"Unexpected axiom output line: {line}")
        if name != expected_name:
            raise SystemExit(f"Theorem mismatch: expected {expected_name}, got {name}")
        bad_ax = set(axs) - ALLOWED_AXIOMS
        if bad_ax:
            raise SystemExit(f"Disallowed axiom(s) {sorted(bad_ax)} in {name}")
        used.update(axs)
        parsed.append({"name": name, "axioms": axs})

    receipt = {
        "schema": "aeg02.formal_audit.v1",
        "status": "AEG02_FORMAL_CORE_PASS",
        "compiler": {
            "version": m_ver.group(1),
            "commit": m_com.group(1) if m_com else "",
        },
        "source": SOURCE.name,
        "source_sha256": hashlib.sha256(raw).hexdigest(),
        "theorem_count": len(parsed),
        "axioms_used": sorted(used),
        "theorems": parsed,
        "scope": {
            "nonsquare_bracket_and_rational_square_integrality": True,
            "cayley_hyperdet_all_flattening_minors_and_rank2_exclusivity": True,
            "quotient_mul_divisibility_bezout_gcd_and_wronskian_dependence": True,
            "generic_two_tier_aeg_authorization_soundness": True,
            "python_verifier_implementation_formally_verified": False,
        },
    }
    return receipt, "\n".join(lines) + "\n"


def main() -> None:
    receipt, axioms_text = audit()
    formatted = json.dumps(receipt, indent=2, sort_keys=True, ensure_ascii=True) + "\n"
    if sys.argv[1:] == ["--write"]:
        RECEIPT.write_text(formatted, encoding="utf-8", newline="\n")
        AXIOMS_TXT.write_text(axioms_text, encoding="utf-8", newline="\n")
    elif sys.argv[1:]:
        raise SystemExit("usage: python formal_audit.py [--write]")
    sys.stdout.write(formatted)


if __name__ == "__main__":
    main()
