"""Phase 0: Frozen Basil-1B custody, live XDNA2 NPU vs BF16 parity, and visit-covariance audit."""

from __future__ import annotations

import json
import sys
from pathlib import Path

_EXP_ROOT = Path(__file__).resolve().parents[1]
if str(_EXP_ROOT) not in sys.path:
    sys.path.insert(0, str(_EXP_ROOT))

from common.basil_harness import (
    collect_custody_record,
    extract_visit_covariance_stats,
    load_basil_npu_runner,
    run_live_npu_vs_bf16_parity,
)
from common.receipts import write_sealed_json


def main() -> None:
    out_dir = _EXP_ROOT / "common" / "results"
    out_dir.mkdir(parents=True, exist_ok=True)

    print("[Phase 0.1] Collecting frozen Basil-1B custody & SHA-256 hashes...", flush=True)
    custody = collect_custody_record(verify_bf16_sha=True)
    print(f"  BF16 matches expected SHA-256: {custody['bf16_checkpoint']['matches_expected_sha256']}", flush=True)

    print("[Phase 0.2] Running live AMD XDNA2 NPU vs CPU Q4_1 vs Official BF16 BasilModel parity...", flush=True)
    parity = run_live_npu_vs_bf16_parity()
    print(
        f"  NPU Q4_1 vs Official BF16 (4-loop 29-step): "
        f"cos={parity['full_forward_parity']['cos_npu_q4_vs_official_bf16_logits_4loop']:.6f}, "
        f"top1={parity['full_forward_parity']['top1_agree_npu_q4_vs_official_bf16_4loop']}, "
        f"VRAM_delta={parity['gpu_vram_delta_mib']} MiB, RSS={parity['rss_after_run_gb']:.2f} GB",
        flush=True,
    )
    print(f"  Smoke gen ({parity['generation_smoke']['tps']} tok/s, TPF={parity['generation_smoke']['tpf']}): "
          f"{parity['generation_smoke']['output_preview']!r}", flush=True)

    print("[Phase 0.3] Running Basil-1B visit-resolved raw vs step-balanced RMS covariance audit...", flush=True)
    prompts = [
        "Compute (13 * 7 + 19) mod 11. Give only the integer.",
        "If P is True and Q is False, evaluate (P AND NOT Q) OR (NOT P AND Q).",
        "A 4x4 grid row has values 1, 3, _, 4. What digit fills the blank?",
        "Start at state S0. Apply A (S0->S1), B (S1->S2), C (S2->S0), A. What is the final state?",
        "Solve for x: 5x - 12 = 33. Reply with only the integer.",
        "Given premises: all glibs are blops; no blops are zigs. Can a glib be a zig?",
        "Compute the sum of the first 6 odd positive integers.",
        "Start counter at 2. Double it, subtract 3, multiply by 4, take mod 9.",
        "In a 3-box constraint: Box A < Box B < Box C, values in {1,2,3}. What is Box B?",
        "Evaluate NOT (True OR False) AND (True OR False).",
        "If f(0)=1 and f(n)=2*f(n-1)+1, what is f(4)?",
        "Register r=4. Commands: ADD 5, SUB 2, MUL 3, MOD 7. Final value?",
    ]
    runner, backend, _ = load_basil_npu_runner(fast_mode=False)
    try:
        cov_stats, _ = extract_visit_covariance_stats(runner, prompts, n_loops=4, think=False)
    finally:
        backend.close()
    print(f"  visit_rms_mean: {cov_stats['visit_rms_mean']} (ratio max/min={cov_stats['visit_rms_max_over_min']})", flush=True)
    print(f"  eff_rank raw={cov_stats['effective_rank_raw']} vs step_balanced_rms={cov_stats['effective_rank_step_balanced_rms']}", flush=True)
    print(f"  raw_vs_bal_subspace_mean_cos2: {cov_stats['raw_vs_bal_subspace_mean_cos2']}", flush=True)

    receipt = write_sealed_json(
        out_dir / "basil_custody_and_npu_parity.json",
        {
            "experiment": "basil_tiny_modules_phase0_custody_and_parity",
            "custody": custody,
            "npu_parity": parity,
            "visit_covariance_audit": cov_stats,
        },
    )
    print(f"[Phase 0 DONE] Sealed receipt SHA-256: {receipt['receipt_sha256'][:16]}...", flush=True)


if __name__ == "__main__":
    main()
