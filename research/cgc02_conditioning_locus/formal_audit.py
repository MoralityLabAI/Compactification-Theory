#!/usr/bin/env python3
"""Compile ConditioningLocus.lean with Lean 4.34.1 and audit all theorem axioms."""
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
SOURCE = HERE / "ConditioningLocus.lean"
RECEIPT = HERE / "formal_receipt.json"
AXIOMS_TXT = HERE / "formal_axioms.txt"
ALLOWED_AXIOMS = {"propext", "Classical.choice", "Quot.sound"}

THEOREMS = [
    "CGC02.int_sq_nonneg",
    "CGC02.nat_max_self",
    "CGC02.max_mul_left",
    "CGC02.nat_cube_le_of_le",
    "CGC02.nat_le_of_cube_le",
    "CGC02.nat_le_of_sq_eq",
    "CGC02.mat22_adj_mul_left",
    "CGC02.mat22_adj_mul_right",
    "CGC02.mat22_cramer_cleared",
    "CGC02.mat22_solution_height_exact",
    "CGC02.mat22_singular_unsolvable",
    "CGC02.borderMat_det",
    "CGC02.borderMat_unit_target_exact",
    "CGC02.borderMat_margin_height_lower_bound",
    "CGC02.borderMat_quant_bits_lower_bound",
    "CGC02.borderMat_quant_bits_achievable",
    "CGC02.lora_rank1_factor_quant_obstruction",
    "CGC02.cgc_jacobian_rank_drop_obstruction",
    "CGC02.cgc_singular_limit_unreachable",
    "CGC02.cgc_repair_l2_sq_exact",
    "CGC02.cgc_near_singular_repair_blowup",
    "CGC02.cgc_newton_remainder_quadratic_blowup",
    "CGC02.cgc_repair_quant_bits_lower_bound",
    "CGC02.hyperdet_eq_slice_discriminant",
    "CGC02.hyperdet_scale",
    "CGC02.hyperdet_swapUV",
    "CGC02.hyperdet_swapUW",
    "CGC02.hyperdet_gl2_u",
    "CGC02.hyperdet_gl2_v",
    "CGC02.hyperdet_gl2_w",
    "CGC02.ghz_hyperdet",
    "CGC02.w_hyperdet",
    "CGC02.rank2_eq_orbit_ghz",
    "CGC02.rank2_hyperdet_formula",
    "CGC02.rank2_slice_minor_identities",
    "CGC02.w_tensor_not_rank2_scaled",
    "CGC02.border_rank2_family_exact",
    "CGC02.border_tensor_universal_height_blowup",
    "CGC02.adj_mulVec_inf_bound",
    "CGC02.mat22_outside_tube_height_bound",
    "CGC02.mat22_outside_tube_precision_ceiling",
    "CGC02.cgc_outside_tube_repair_l2_bound",
    "CGC02.tensor_outside_tube_summand_bound",
    "CGC02.tensor_hyperdet_tube_separates_mode_det",
    "CGC02.tube_candidate_monotone",
    "CGC02.orthogonal_control_1bit_all_labels",
    "CGC02.precision_conditioning_separation",
]


def resolve_lean() -> list[str]:
    explicit = os.environ.get("CGC02_LEAN_BIN")
    if explicit:
        return [explicit]
    for candidate in (Path.home() / ".elan/bin/elan.exe", Path.home() / ".elan/bin/elan"):
        if candidate.exists():
            return [str(candidate), "run", "leanprover/lean4:v4.34.1", "lean"]
    return ["lean"]


def audit() -> tuple[dict, str]:
    lean_cmd = resolve_lean()
    ver = subprocess.run(
        lean_cmd + ["--version"], capture_output=True, text=True, check=True
    ).stdout.strip()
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
        if re.search(rf"\b{bad.strip()}\b", src_text):
            raise SystemExit(f"Forbidden token {bad!r} found in {SOURCE.name}")

    declared = [f"CGC02.{m}" for m in re.findall(r"^theorem\s+([A-Za-z0-9_]+)", src_text, re.M)]
    if declared != THEOREMS:
        raise SystemExit(
            f"THEOREMS list mismatch: declared={len(declared)}, expected={len(THEOREMS)}"
        )

    with tempfile.TemporaryDirectory(prefix="cgc02-lean-") as td:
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
        raise SystemExit(
            f"Expected {len(THEOREMS)} axiom lines, got {len(lines)}:\n" + "\n".join(lines)
        )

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
        "status": "CGC02_FORMAL_CORE_PASS",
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
            "bilinearLoraRankDropConditioningObstruction": True,
            "cgc01ProtectedKernelJacobianObstruction": True,
            "trilinear2x2x2BorderRankUniversalHeightBlowup": True,
            "explicitSingularTubePrecisionCeilings": True,
            "orthogonalWellConditionedControl": True,
            "pythonAuditFormallyVerified": False,
            "qwen3RetrainingExecuted": False,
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
    print(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    main()
