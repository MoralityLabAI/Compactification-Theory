#!/usr/bin/env python3
"""CGC-03: Unified Deterministic Empirical Precision-Conditioning & Tensor-Locus Audit.

Pure Python 3.12 standard library (zero pip dependencies) CI entrypoint combining:
1. Experiment A (`audit_qwen06b_runs.py`): Complete empirical audit of all 64 real
   frozen `Qwen3-0.6B` probe / LoRA / deep-gate runs committed in `results/*/results.jsonl`.
2. Experiment B (`train_conditioning_sweep.py`): Deterministic CPU controlled
   bilinear & SwiGLU LoRA conditioning sweep (kappa in {1..256}) plus nonlinear-escape,
   orthogonal kappa=1 capacity-scaling, and plain-GD stall controls.
3. Experiment C verification: Schema, cryptographic hash, path-scrub, and empirical
   invariant verification of the frozen real `Qwen3-4B` GPU receipt
   (`qwen4b_empirical_receipt.json`).
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import audit_qwen06b_runs as exp_a  # noqa: E402
import train_conditioning_sweep as exp_b  # noqa: E402

RECEIPT_PATH = HERE / "receipt.json"
QWEN4B_RECEIPT_PATH = HERE / "qwen4b_empirical_receipt.json"
FORBIDDEN_SUBSTRINGS = (
    "c:" + "\\",
    "d:" + "\\",
    "use" + "rs\\",
    "/ho" + "me/",
    "pa" + "tri",
    "h" + "f_",
    "gh" + "p_",
)


def verify_qwen4b_receipt(path: Path = QWEN4B_RECEIPT_PATH) -> dict[str, object]:
    raw = path.read_bytes()
    if b"\r\n" in raw:
        raise ValueError("CRLF line endings found in qwen4b_empirical_receipt.json")
    text = raw.decode("utf-8")
    lower = text.lower()
    for bad in FORBIDDEN_SUBSTRINGS:
        if bad in lower:
            raise ValueError(f"Forbidden local path or secret substring {bad!r} found in {path.name}")

    data = json.loads(text)
    if data.get("status") != "CGC03_QWEN4B_EMPIRICAL_PASS":
        raise ValueError("Unexpected status in qwen4b_empirical_receipt.json")
    if data.get("model", {}).get("model_id") != "Qwen/Qwen3-4B":
        raise ValueError("Unexpected model_id in qwen4b_empirical_receipt.json")

    c1 = data["part_c1_weight_tensor_locus"]
    layers = c1["layer_summaries"]
    if len(layers) != 5:
        raise ValueError(f"Expected 5 audited Qwen3-4B layers, got {len(layers)}")

    null_ctrl = c1["gaussian_null_control"]
    if null_ctrl["exact_rank3_strassen_max"] >= 1e-12:
        raise ValueError("Exact rank-3 Strassen commutator null check failed")

    # Verify CP rank-2 monotonic proximity-to-V(Det) blowup & De Silva-Lim Det<0 blowup
    cp = c1["cp_rank2_optimization_audit"]
    cp_checks: dict[str, dict[str, object]] = {}
    for fam in ("swiglu_trilinear_L16_L35", "gate_proj_blocks_L16_L35"):
        entry = cp[fam]
        strata = entry["strata_det_pos"]
        q1 = strata[0]
        q5 = strata[-1]
        neg = entry["det_neg_de_silva_lim"]
        sc = entry["scaling_det_pos"]
        if not (q1["exact_cp2_median_amp_ratio"] > q5["exact_cp2_median_amp_ratio"]):
            raise ValueError(f"{fam}: Q1 amp ratio did not exceed Q5")
        if not (q1["exact_cp2_mean_knee_pf_0p05"] > q5["exact_cp2_mean_knee_pf_0p05"]):
            raise ValueError(f"{fam}: Q1 quantization knee did not exceed Q5")
        if not (q1["exact_cp2_median_8bit_rel_err"] > q5["exact_cp2_median_8bit_rel_err"]):
            raise ValueError(f"{fam}: Q1 8-bit quantization error did not exceed Q5")
        if not (neg["als_cp2_median_amp_ratio"] > 3.0 and neg["als_cp2_median_rel_err"] > 0.03):
            raise ValueError(f"{fam}: De Silva-Lim Det<0 blowup invariant failed")
        cp_checks[fam] = {
            "q1_vs_q5_amp_ratio_factor": round(
                q1["exact_cp2_median_amp_ratio"] / q5["exact_cp2_median_amp_ratio"], 4
            ),
            "q1_vs_q5_8bit_err_factor": round(
                q1["exact_cp2_median_8bit_rel_err"] / q5["exact_cp2_median_8bit_rel_err"], 4
            ),
            "q1_mean_knee_bits": q1["exact_cp2_mean_knee_pf_0p05"],
            "q5_mean_knee_bits": q5["exact_cp2_mean_knee_pf_0p05"],
            "knee_pf_vs_log2_amp_slope": sc["knee_pf_vs_log2_amp_slope"],
            "knee_pf_vs_log2_amp_pearson": sc["knee_pf_vs_log2_amp_pearson"],
            "log2_amp_vs_neg_log2_det_spearman": sc["log2_amp_vs_neg_log2_det_spearman"],
            "det_neg_als_median_amp_ratio": neg["als_cp2_median_amp_ratio"],
            "det_neg_als_median_rel_err": neg["als_cp2_median_rel_err"],
            "det_neg_vs_q5_8bit_err_factor": round(
                neg["als_cp2_median_8bit_rel_err"] / q5["als_cp2_median_8bit_rel_err"], 4
            ),
        }

    # Verify Part C2 real frozen Qwen3-4B LoRA intervention invariants
    c2 = data["part_c2_frozen_qwen4b_lora_intervention"]
    c2_checks: dict[str, dict[str, object]] = {}
    for lkey in ("layer_35", "layer_16"):
        lr = c2["layers"][lkey]
        rows = lr["rows"]
        if not all(r["counting_bound_all_ok"] for r in rows):
            raise ValueError(f"{lkey}: counting bound failed")
        if not all(r["info_bits"] == 128.0 for r in rows):
            raise ValueError(f"{lkey}: expected constant 128.0 memorized bits")
        if not (rows[-1]["knee_bits"] > rows[0]["knee_bits"]):
            raise ValueError(f"{lkey}: kappa=256 knee did not exceed kappa=1 knee")
        c2_checks[lkey] = {
            "lora_params": lr["lora_params"],
            "constant_info_bits": 128.0,
            "knee_k1": rows[0]["knee_bits"],
            "knee_k256": rows[-1]["knee_bits"],
            "knee_vs_log2_kappa_slope": lr["knee_vs_log2_kappa_slope"],
            "knee_vs_log2_kappa_slope_k_ge_4": lr["knee_vs_log2_kappa_slope_k_ge_4"],
            "wq50_vs_log2_kappa_slope": lr["wq50_vs_log2_kappa_slope"],
            "hessian_top_k1": rows[0]["hessian_top"],
            "hessian_top_k256": rows[-1]["hessian_top"],
        }

    return {
        "receipt_file": path.name,
        "receipt_bytes": len(raw),
        "receipt_sha256": hashlib.sha256(raw).hexdigest(),
        "path_and_secret_scrub_ok": True,
        "model_id": data["model"]["model_id"],
        "revision": data["model"]["revision"],
        "device_name": data["execution"]["device_name"],
        "gpu_scheduled_via_vramorama": data["execution"]["gpu_scheduled_via_vramorama"],
        "layers_audited": c1["layers_audited"],
        "gaussian_null_frac_det_pos": null_ctrl["gauss_2x2x2"]["frac_det_pos"],
        "gaussian_null_median_abs_det": null_ctrl["gauss_2x2x2"]["abs_det_norm"]["median"],
        "gaussian_null_strassen_median": null_ctrl["gauss_3x3x3_strassen"]["median"],
        "exact_rank3_strassen_max": null_ctrl["exact_rank3_strassen_max"],
        "layer20_gate_proj_near_V_Det_1e3_ratio_vs_gauss": round(
            layers[1]["gate_proj_2x2x2"]["frac_near_V_Det_1e3"]
            / null_ctrl["gauss_2x2x2"]["frac_near_V_Det_1e3"],
            3,
        ),
        "layer20_gate_proj_strassen_ratio_vs_gauss": round(
            layers[1]["gate_proj_3x3x3_strassen"]["median"]
            / null_ctrl["gauss_3x3x3_strassen"]["median"],
            4,
        ),
        "cp_rank2_checks": cp_checks,
        "frozen_qwen4b_lora_checks": c2_checks,
    }


def build_receipt() -> dict[str, object]:
    res_a = exp_a.run_experiment_a()
    res_b = exp_b.run_experiment_b()
    res_c = verify_qwen4b_receipt()

    return {
        "schema_version": 1,
        "experiment": "CGC-03_EMPIRICAL_CONDITIONING_AUDIT",
        "status": "CGC03_AUDIT_PASS",
        "scope": {
            "experiment_a_live_recomputed_from_committed_qwen06b_results": True,
            "experiment_b_live_recomputed_pure_python_cpu_sweep": True,
            "experiment_c_frozen_qwen4b_gpu_receipt_verified": True,
            "zero_external_pip_dependencies_for_ci_audit": True,
        },
        "experiment_a_qwen06b_64run_audit": res_a,
        "experiment_b_controlled_cpu_sweep": res_b,
        "experiment_c_qwen4b_verification": res_c,
    }


def main() -> None:
    receipt = build_receipt()
    text = json.dumps(receipt, indent=2) + "\n"
    if sys.argv[1:] == ["--write"]:
        RECEIPT_PATH.write_text(text, encoding="utf-8", newline="\n")
    elif sys.argv[1:]:
        raise SystemExit("usage: python3 audit.py [--write]")
    else:
        sys.stdout.write(text)


if __name__ == "__main__":
    main()
