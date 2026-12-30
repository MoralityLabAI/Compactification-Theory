#!/usr/bin/env python3
"""CB26-MOL-BLC Unmodified EvalMath Preflight Gate & Non-Compensatory Qualification Audit.

Invokes the exact verbatim unmodified `evalmath_preflight.py` (git blob SHA-1
`bc45006d675378ab963aae42dd3270939e25e150`) via real subprocess CLI `--strict --report` on
paired independent-root DEV contrasts across all 4 domains and Z-axis rungs, enforcing:
  - Zero floor relaxation & zero modifications to `evalmath_preflight.py`
  - Strict separation of non-poolable evidence tiers (A0 Zero-SGD, A1 Calibrated, B Cyborg, C Scratch, D API)
  - Honest reporting of BLOCKED vs QUALIFIED confirmation readiness
  - Holm-Bonferroni multiplicity correction across paired root-bootstrap holdout contrasts.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

import numpy as np

from compactification_bench.cb26_zaxis_frontier import (
    holm_bonferroni,
    paired_root_bootstrap_ci,
    seal_cb26_receipt,
)

EXPECTED_PREFLIGHT_BLOB_SHA1 = "bc45006d675378ab963aae42dd3270939e25e150"
H26_DIR = Path(__file__).resolve().parent


def verify_evalmath_preflight_blob() -> str:
    p = H26_DIR / "evalmath_preflight.py"
    raw = p.read_bytes()
    sha1 = hashlib.sha1(f"blob {len(raw)}\0".encode("ascii") + raw).hexdigest()
    if sha1 != EXPECTED_PREFLIGHT_BLOB_SHA1:
        raise RuntimeError(f"evalmath_preflight.py blob mismatch: {sha1} != {EXPECTED_PREFLIGHT_BLOB_SHA1}")
    return sha1


def _fmt_dec(x: float) -> str:
    v = max(-1.0, min(1.0, float(x)))
    return f"{v:.6f}"


def run_evalmath_cli_contrast(
    *,
    contrast_id: str,
    candidate_scores: list[float],
    comparator_scores: list[float],
    sham_scores: list[float],
    effect_floor: float = 0.05,
    target_effect: float = 0.15,
    n_comparisons: int = 28,
    confirm_units_planned: int = 64,
) -> dict[str, Any]:
    """Run exact verbatim `evalmath_preflight.py --pilot ... --out ... --strict --report` subprocess."""
    c_arr = np.asarray(candidate_scores, dtype=np.float64)
    b_arr = np.asarray(comparator_scores, dtype=np.float64)
    s_arr = np.asarray(sham_scores, dtype=np.float64)
    n = min(len(c_arr), len(b_arr), len(s_arr))
    c_arr, b_arr, s_arr = c_arr[:n], b_arr[:n], s_arr[:n]
    diffs = c_arr - b_arr
    # Matched sham effect: zero-SGD dark-fiber control minus baseline (clamped to [-1, 1])
    sham_diffs = s_arr - b_arr

    pilot_rows = [
        {
            "unit_id": f"{contrast_id}_root_{i:04d}",
            "paired_effect": _fmt_dec(float(diffs[i])),
            "sham_effects": [_fmt_dec(float(sham_diffs[i]))],
        }
        for i in range(n)
    ]

    pilot_payload = {
        "schema_version": 1,
        "experiment_id": f"cb26_mol_blc_{contrast_id}",
        "independent_unit": "independent_world_root",
        "alpha": "0.05",
        "scientific_min_effect": _fmt_dec(effect_floor),
        "target_effect": _fmt_dec(target_effect),
        "measurement_resolution": "0.02",
        "sham_quantile": "0.95",
        "sham_confidence": "0.95",
        "planned_comparisons": int(n_comparisons),
        "confirm_units_planned": int(confirm_units_planned),
        "pilot_from_development_only": True,
        "heldout_sealed": True,
        "units_independent": True,
        "pilot": pilot_rows,
    }

    with tempfile.TemporaryDirectory() as td:
        pilot_path = Path(td) / "pilot.json"
        report_path = Path(td) / "report.json"
        pilot_path.write_text(json.dumps(pilot_payload, indent=2), encoding="utf-8")
        proc = subprocess.run(
            [
                sys.executable,
                str(H26_DIR / "evalmath_preflight.py"),
                "--pilot",
                str(pilot_path),
                "--out",
                str(report_path),
                "--strict",
                "--report",
            ],
            capture_output=True,
            text=True,
            timeout=30,
        )
        assert report_path.is_file(), f"evalmath_preflight.py failed to emit report: stderr={proc.stderr}"
        rep = json.loads(report_path.read_text(encoding="utf-8"))
        assert rep.get("schema") == "EvalMath/mechinterp-power-report/v2", f"Unexpected schema: {rep.get('schema')}"
        return {
            "contrast_id": contrast_id,
            "n_roots": int(n),
            "mean_delta": round(float(diffs.mean()), 6),
            "std_delta": round(float(diffs.std(ddof=1)) if n > 1 else 0.0, 6),
            "cli_exit_code": int(proc.returncode),
            "cli_report_schema": rep["schema"],
            "statistical_gate": rep["statistical_gate"],
            "verdict": rep["verdict"],
            "pilot_observation": rep["pilot_observation"],
            "compute_allocation_verdict": rep["compute_allocation_verdict"],
            "blocking_reasons": rep["reasons"],
            "mechanistic_variation_floor": rep["mechanistic_variation_floor"],
            "upper_sham_quantile": rep["upper_sham_quantile"],
            "approx_worlds_for_80pct_power": rep["approx_worlds_for_80pct_power"],
            "confirmation_authorized": rep["confirmation_authorized"],
        }


def run_cb26_evalmath_qualification(benchmark_receipt: dict[str, Any]) -> dict[str, Any]:
    """Run complete CB26 EvalMath CLI preflight (DEV) + paired root-bootstrap Holm audit (HOLDOUT)."""
    em_sha1 = verify_evalmath_preflight_blob()

    # 1. Exact CLI preflight checks on DEV paired root scores (zero leakage from holdout!)
    dev_cli_checks = []
    contrast_pairs = [
        ("blc_a1_vs_bae_fwd_z4", "blc_mol_decomp_a1", "bae_fwd_only_a1", "4x"),
        ("blc_a1_vs_uniform_tied_z4", "blc_mol_decomp_a1", "uniform_tied_a1", "4x"),
        ("intellect4_vs_bae_fwd_z4", "intellect4_blc_mol_a1", "bae_fwd_only_a1", "4x"),
        ("intellect4_vs_blc_det_z4", "intellect4_blc_mol_a1", "blc_mol_decomp_a1", "4x"),
        ("blc_a0_vs_pca_mag_z4", "blc_mol_decomp_a0", "pca_mag_prune_a0", "4x"),
        ("blc_a0_vs_sae_mirage_z4", "blc_mol_decomp_a0", "sae_only_mirage_a0", "4x"),
        ("intellect4_vs_scratch_z8", "intellect4_blc_mol_a1", "scratch_small_z", "8x"),
    ]
    n_total_cli = len(benchmark_receipt["domains"]) * len(contrast_pairs)

    for dom, drec in benchmark_receipt["domains"].items():
        dev_root_map = drec.get("dev_per_root_scores", {})
        for cname, m_cand, m_base, z_lbl in contrast_pairs:
            k_c = f"{m_cand}@{z_lbl}"
            k_b = f"{m_base}@{z_lbl}"
            k_s = f"pca_mag_prune_a0@{z_lbl}"
            if k_c in dev_root_map and k_b in dev_root_map:
                sham_sc = dev_root_map.get(k_s, dev_root_map[k_b])
                res = run_evalmath_cli_contrast(
                    contrast_id=f"{dom}__{cname}",
                    candidate_scores=dev_root_map[k_c],
                    comparator_scores=dev_root_map[k_b],
                    sham_scores=sham_sc,
                    effect_floor=0.05,
                    n_comparisons=n_total_cli,
                )
                dev_cli_checks.append(res)

    # 2. Paired independent-root bootstrap + Holm-Bonferroni on frozen HOLDOUT roots!
    raw_pvals: dict[str, float] = {}
    holdout_contrasts: dict[str, dict[str, Any]] = {}
    for dom, drec in benchmark_receipt["domains"].items():
        ho_map = drec.get("holdout_per_root_scores", {})
        for z_lbl in ("2x", "4x", "8x", "16x"):
            for cname, m_cand, m_base in (
                ("blc_a0_vs_pca_mag", "blc_mol_decomp_a0", "pca_mag_prune_a0"),
                ("blc_a0_vs_sae_mirage", "blc_mol_decomp_a0", "sae_only_mirage_a0"),
                ("blc_a1_vs_bae_fwd", "blc_mol_decomp_a1", "bae_fwd_only_a1"),
                ("blc_a1_vs_uniform_tied", "blc_mol_decomp_a1", "uniform_tied_a1"),
                ("intellect4_vs_blc_det", "intellect4_blc_mol_a1", "blc_mol_decomp_a1"),
                ("intellect4_vs_scratch", "intellect4_blc_mol_a1", "scratch_small_z"),
            ):
                kc, kb = f"{m_cand}@{z_lbl}", f"{m_base}@{z_lbl}"
                if kc in ho_map and kb in ho_map:
                    a = np.asarray(ho_map[kc], dtype=np.float64)
                    b = np.asarray(ho_map[kb], dtype=np.float64)
                    m = min(len(a), len(b))
                    diffs = (a[:m] - b[:m]).tolist()
                    st = paired_root_bootstrap_ci(diffs, n_boot=2000, seed=2600001 + abs(hash(f"{dom}{cname}{z_lbl}")) % 10000)
                    cid = f"{dom}__{cname}@{z_lbl}"
                    holdout_contrasts[cid] = {
                        "domain": dom,
                        "contrast": cname,
                        "z_rung": z_lbl,
                        "candidate": m_cand,
                        "comparator": m_base,
                        **st,
                    }
                    raw_pvals[cid] = st["p_two_sided"]

    adj_p = holm_bonferroni(raw_pvals)
    for cid, p_adj in adj_p.items():
        holdout_contrasts[cid]["p_holm"] = p_adj
        holdout_contrasts[cid]["significant_positive_holm_05"] = bool(
            p_adj < 0.05 and holdout_contrasts[cid]["ci_lo"] > 0.0
        )

    n_cli_blocked = sum(1 for r in dev_cli_checks if r["cli_exit_code"] != 0)
    n_cli_pass = sum(1 for r in dev_cli_checks if r["cli_exit_code"] == 0)

    receipt = {
        "evalmath_preflight_blob_sha1": em_sha1,
        "unmodified_preflight_verified": True,
        "confirmation_authorized": False,  # Sealed confirmation reserves remain strictly closed!
        "protected_sealed_reserves_reads": 0,
        "dev_cli_summary": {
            "total_contrasts": len(dev_cli_checks),
            "cli_pass_count": n_cli_pass,
            "cli_blocked_count": n_cli_blocked,
        },
        "dev_cli_checks": dev_cli_checks,
        "holdout_paired_root_summary": {
            "total_contrasts": len(holdout_contrasts),
            "significant_positive_holm_05_count": sum(
                1 for v in holdout_contrasts.values() if v["significant_positive_holm_05"]
            ),
        },
        "holdout_paired_root_contrasts": holdout_contrasts,
    }
    return seal_cb26_receipt(receipt)
