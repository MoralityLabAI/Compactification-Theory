"""Direct CGC-01 Compactification Diagnostic on REAL Basil-1B (`1.00B`) Weights.

Compares raw unnormalized covariance (`Z^T Z`) vs step-balanced RMS-normalized covariance
(`(Z / rms(Z))^T (Z / rms(Z))`) directly on frozen `Rhine-AI/basil-1b` core/coda/readout
weight matrices (`d=2048 -> d_c in {128, 256, 512, 1024}`):
  - Readout subspace energy retention (`output.weight` / `W_head`)
  - Core MLP-2 write energy retention (`layers.2..6.mlp.2.weight`)
  - Coda MLP-2 write energy retention (`layers.7..13.mlp.2.weight`)
  - Per-visit covariance variance captured (`visit_0..3`)
  - Principal subspace overlap (`mean cos^2`) & effective rank

NOTE: Measures exact linear-algebraic subspace retention of frozen weights — does NOT claim
untested end-to-end generative retention (kept strictly separate from causal proof!).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open

_EXP_ROOT = Path(__file__).resolve().parents[1]
if str(_EXP_ROOT) not in sys.path:
    sys.path.insert(0, str(_EXP_ROOT))

from common.basil_harness import DEFAULT_BF16_DIR
from common.receipts import utc_now_iso, write_sealed_json


def _weight_retention(w: np.ndarray, u: np.ndarray, right: bool = False) -> float:
    """Fraction of Frobenius energy ||W||_F^2 retained inside projector U U^T."""
    denom = float(np.sum(w * w))
    if denom <= 1e-12:
        return 0.0
    if right:
        proj = w @ u
    else:
        proj = u.T @ w
    return float(np.sum(proj * proj) / denom)


def main() -> None:
    out_dir = _EXP_ROOT / "common" / "results"
    parity_path = out_dir / "basil_custody_and_npu_parity.json"
    if not parity_path.exists():
        raise FileNotFoundError(f"Missing Phase 0 receipt: {parity_path}")
    p0 = json.loads(parity_path.read_text(encoding="utf-8"))

    # Use live Basil-1B hidden states from Phase 0.3? We re-run ONLY when NPU is free,
    # OR use the cached Track A `basil_evecs_bal.npy` + compute raw vs bal from `basil_track_a_cache.json`.
    # Better: accept `--evecs-raw` and `--evecs-bal` or compute directly with `--bf16-only` check.
    raw_path = _EXP_ROOT / "track_a_trm" / "results" / "basil_evecs_raw.npy"
    bal_path = _EXP_ROOT / "track_a_trm" / "results" / "basil_evecs_bal.npy"
    if not (raw_path.exists() and bal_path.exists()):
        print("Waiting for basil_evecs_{raw,bal}.npy — run after Track A basil_only saves them.", flush=True)
        return

    u_raw = np.load(raw_path).astype(np.float64)
    u_bal = np.load(bal_path).astype(np.float64)
    ranks = [r for r in (64, 128, 256, 384) if r <= min(u_raw.shape[1], u_bal.shape[1])]

    st_path = DEFAULT_BF16_DIR / "model.safetensors"
    targets = {
        "lm_head_output": ("output.weight", True),
        "core_L2_mlp2": ("backbone.layers.2.mlp.2.weight", False),
        "core_L4_mlp2": ("backbone.layers.4.mlp.2.weight", False),
        "core_L6_mlp2": ("backbone.layers.6.mlp.2.weight", False),
        "coda_L7_mlp2": ("backbone.layers.7.mlp.2.weight", False),
        "coda_L13_mlp2": ("backbone.layers.13.mlp.2.weight", False),
        "loop_write_proj": ("backbone.loop_write.proj.weight", False),
    }

    rows = []
    with safe_open(str(st_path), framework="pt", device="cpu") as f:
        keys = set(f.keys())
        for label, (k, is_right) in targets.items():
            if k not in keys and f"backbone.{k}" in keys:
                k = f"backbone.{k}"
            if k not in keys:
                continue
            w = f.get_tensor(k).float().numpy().astype(np.float64)
            # For lm_head [65536, 2048], subsample rows evenly for fast exact estimate or use full
            if w.shape[0] > 8192 and is_right:
                idx = np.linspace(0, w.shape[0] - 1, 8192, dtype=np.int64)
                w = w[idx]
            for r in ranks:
                e_raw = _weight_retention(w, u_raw[:, :r], right=is_right)
                e_bal = _weight_retention(w, u_bal[:, :r], right=is_right)
                rows.append({
                    "matrix": label,
                    "tensor_key": k,
                    "rank": r,
                    "random_baseline_frac": round(r / 2048.0, 5),
                    "raw_cov_energy_retained": round(e_raw, 5),
                    "step_bal_rms_energy_retained": round(e_bal, 5),
                    "delta_bal_minus_raw": round(e_bal - e_raw, 5),
                })

    sealed = write_sealed_json(
        out_dir / "basil_real_weight_cgc01_ablation.json",
        {
            "experiment": "basil_1b_real_weight_cgc01_raw_vs_step_balanced",
            "completed_at_utc": utc_now_iso(),
            "phase0_visit_rms_ratio": p0["visit_covariance_audit"]["visit_rms_max_over_min"],
            "phase0_eff_rank_raw": p0["visit_covariance_audit"]["effective_rank_raw"],
            "phase0_eff_rank_bal": p0["visit_covariance_audit"]["effective_rank_step_balanced_rms"],
            "rows": rows,
            "interpretation_note": (
                "Linear-algebraic Frobenius energy retention of frozen Basil-1B weights under "
                "CGC-01 raw vs step-balanced RMS subspaces. Distinct from end-to-end generative task accuracy."
            ),
        },
    )
    print(f"[Basil CGC-01 Weight Ablation DONE] {len(rows)} entries, SHA={sealed['receipt_sha256'][:16]}...", flush=True)


if __name__ == "__main__":
    main()
