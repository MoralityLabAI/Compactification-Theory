#!/usr/bin/env python3
"""Compile FC14Certificates.lean with Lean 4.34.1 and audit all 52 theorem axioms."""
from __future__ import annotations

from pathlib import Path
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
SOURCE = HERE / "FC14Certificates.lean"
RECEIPT = HERE / "formal_receipt.json"
AXIOMS_TXT = HERE / "formal_axioms.txt"
ALLOWED_AXIOMS = {"propext", "Classical.choice", "Quot.sound"}

THEOREMS = [
    "FC14.join_common_witness",
    "FC14.join_list_common_witness",
    "FC14.join_preserves_holds",
    "FC14.pos_cert_sound_outside_locus",
    "FC14.bidirectional_exclusivity",
    "FC14.escapes_all_implies_no_pos_cert",
    "FC14.domain_proper_join",
    "FC14.reducible_variety_join_fails",
    "FC14.nonstandard_witness_blocks_provability",
    "FC14.fc05_saturation_upper_bound",
    "FC14.distractor_prefix_omits_target",
    "FC14.budget_below_length_leaves_unvisited",
    "FC14.guided_vs_uninformed_separation",
    "FC14.fc14_single_target_below_35pct",
    "FC14.fc14_two_target_conjunction_below_15pct",
    "FC14.mult_split",
    "FC14.truncated_le_mul_radical",
    "FC14.nsum_nil",
    "FC14.nsum_cons",
    "FC14.nsum_add",
    "FC14.nsum_le",
    "FC14.nsum_mul_left",
    "FC14.nsum_swap",
    "FC14.nsum_split_at",
    "FC14.coprime_excess_drop",
    "FC14.brownawell_masser_truncated_vojta",
    "FC14.mason_stothers_abc",
    "FC14.bm_extremal_equality",
    "FC14.bm_tighter_offset_refuted",
    "FC14.subsum_escape_unbounded",
    "FC14.char_p_frobenius_deriv_zero",
    "FC14.hyperdet_swapUV",
    "FC14.hyperdet_swapUW",
    "FC14.hyperdet_gl2_u",
    "FC14.hyperdet_gl2_v",
    "FC14.hyperdet_gl2_w",
    "FC14.ghz_hyperdet",
    "FC14.w_hyperdet",
    "FC14.rank2_eq_orbit_ghz",
    "FC14.rank2_hyperdet_formula",
    "FC14.int_sq_nonneg",
    "FC14.rank2_hyperdet_nonneg",
    "FC14.w_tensor_not_rank2_scaled",
    "FC14.neg_det_not_rank2_scaled",
    "FC14.not_two_mul_sq_eq_sq",
    "FC14.nonsquare_det_not_rank2_scaled",
    "FC14.border_rank2_tangent_family",
    "FC14.symmetric_tensor_hyperdet_eq_cubic_disc",
    "FC14.waring2_cubic_disc_formula",
    "FC14.waring2_cubic_disc_nonpos",
    "FC14.pos_disc_cubic_not_waring2_scaled",
    "FC14.cubic_tangent_border_rank2",
]


def resolve_lean() -> list[str]:
    explicit = os.environ.get("FC14_LEAN_BIN")
    if explicit:
        return [explicit]
    for candidate in (Path.home() / ".elan/bin/elan.exe", Path.home() / ".elan/bin/elan"):
        if candidate.exists():
            return [str(candidate), "run", "leanprover/lean4:v4.34.1", "lean"]
    return ["lean"]


def audit() -> tuple[dict[str, object], str]:
    lean_cmd = resolve_lean()
    ver = subprocess.run(lean_cmd + ["--version"], capture_output=True, text=True, check=True).stdout.strip()
    m_ver = re.search(r"version\s+([0-9.]+)", ver)
    m_com = re.search(r"commit\s+([0-9a-f]+)", ver)
    if not m_ver or m_ver.group(1) != "4.34.1":
        raise SystemExit(f"Expected Lean 4.34.1, got: {ver}")

    raw = SOURCE.read_bytes()
    if b"\r\n" in raw:
        raise SystemExit(f"CRLF line endings found in {SOURCE.name}; LF required")
    src_text = raw.decode("utf-8")
    for bad in ("sorry", "admit", "axiom "):
        if re.search(rf"\b{bad.strip()}\b", src_text):
            raise SystemExit(f"Forbidden token {bad!r} found in {SOURCE.name}")

    with tempfile.TemporaryDirectory(prefix="fc14-lean-") as td:
        tmp = Path(td) / "Audit.lean"
        trailer = "\n".join(f"#print axioms {t}" for t in THEOREMS) + "\n"
        tmp.write_bytes(raw + b"\n" + trailer.encode("utf-8"))
        res = subprocess.run(lean_cmd + [str(tmp)], capture_output=True, text=True)
        if res.returncode != 0:
            raise SystemExit(f"Lean compilation failed:\n{res.stdout}\n{res.stderr}")
        if res.stderr.strip():
            raise SystemExit(f"Unexpected Lean stderr:\n{res.stderr}")
        lines = [ln.strip() for ln in res.stdout.replace("\r\n", "\n").splitlines() if ln.strip()]

    parsed = []
    used: set[str] = set()
    if len(lines) != len(THEOREMS):
        raise SystemExit(f"Expected {len(THEOREMS)} axiom lines, got {len(lines)}:\n" + "\n".join(lines))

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
        "status": "FC14_FORMAL_CORE_PASS",
        "compiler": {
            "version": m_ver.group(1),
            "commit": m_com.group(1) if m_com else "",
        },
        "source": SOURCE.name,
        "sourceSha256": hashlib.sha256(raw).hexdigest(),
        "theoremCount": len(parsed),
        "axiomsUsed": sorted(used),
        "theorems": parsed,
        "scope": {
            "bidirectionalSoundnessAndExclusivity": True,
            "directedFiniteJoinPropernessAndReducibleControl": True,
            "antiSaturationSeparationAndCombinatorialBounds": True,
            "brownawellMasserTruncatedVojtaAndSharpnessAllR": True,
            "cayleyHyperdeterminantAndRationalNonSquareObstruction": True,
            "binaryCubicDiscriminantBridgeAndSylvesterWaring2": True,
            "pythonVerifierFormallyVerifiedInLean": False,
        },
    }
    return receipt, "\n".join(lines) + "\n"


def main() -> None:
    receipt, axioms_text = audit()
    if sys.argv[1:] == ["--write"]:
        RECEIPT.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8", newline="\n")
        AXIOMS_TXT.write_text(axioms_text, encoding="utf-8", newline="\n")
    elif sys.argv[1:]:
        raise SystemExit("usage: python3 formal_audit.py [--write]")
    sys.stdout.write(json.dumps(receipt, indent=2) + "\n")


if __name__ == "__main__":
    main()
