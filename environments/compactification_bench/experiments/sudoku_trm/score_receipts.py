"""Score raw Sudoku TRM experiment measurements into canonical Compactification Bench v1.0 receipts.

Runs with canonical `zstandard` (level 19, empty dictionary) and Draft 2020-12 `jsonschema`
validation via `compactification_bench.scoring.score_compactification_run`.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

_BENCH_ROOT = Path(__file__).resolve().parents[2]
if str(_BENCH_ROOT) not in sys.path:
    sys.path.insert(0, str(_BENCH_ROOT))

from compactification_bench.scoring import (  # noqa: E402
    ALL_SLICES,
    build_byte_ledger,
    build_serving_telemetry,
    evaluate_handoff_gates,
    evaluate_track_metrics,
    score_compactification_run,
    validate_receipt_schema,
    verify_receipt_sha256,
    zstd19_byte_length,
)


def _git_head() -> str:
    try:
        out = subprocess.check_output(["git", "rev-parse", "--short=12", "HEAD"], stderr=subprocess.DEVNULL)
        return out.decode("utf-8").strip()
    except Exception:
        return "unknown"


def _total_mdl_bytes(entry: dict[str, Any]) -> tuple[int, int]:
    m = entry["mdl"]
    sym_bytes = zstd19_byte_length(m.get("symbolic_code_source", ""))
    total = (
        int(m["weights_bytes"])
        + int(m["sparse_indices_bytes"])
        + int(m["codebooks_bytes"])
        + int(m["adapters_bytes"])
        + int(sym_bytes)
    )
    return total, sym_bytes


def _is_entry_admissible(
    entry: dict[str, Any],
    teacher: dict[str, Any],
    const_cfg: dict[str, Any],
    *,
    declared_track: str,
    delta_max: float = 0.05,
    blocking_gates: bool = True,
) -> tuple[bool, dict[str, Any], dict[str, Any]]:
    _, sym_bytes = _total_mdl_bytes(entry)
    slice_scores = {s: (float(entry["slices"][s]), float(teacher["slices"][s])) for s in ALL_SLICES}
    tc = entry["track_c"]
    ttc = teacher["track_c"]
    track_metrics = evaluate_track_metrics(
        declared_track=declared_track,
        is_recurrent=True,
        symbolic_code_zstd_bytes=sym_bytes,
        slice_scores=slice_scores,
        delta_max_allowed=delta_max,
        candidate_ood_drop=float(entry["track_b_ood"]["ood_drop"])
        if declared_track == "B_VISIT_COMPILED_CYBORG"
        else None,
        teacher_ood_drop=float(teacher["track_b_ood"]["ood_drop"])
        if declared_track == "B_VISIT_COMPILED_CYBORG"
        else None,
        k_train=int(tc["k_train"]),
        k_extrap=int(tc["k_extrap"]),
        exact_solve_k_train=float(tc["exact_solve_k_train"]),
        exact_solve_k_extrap=float(tc["exact_solve_k_extrap"]),
        teacher_exact_solve_k_extrap=float(ttc["exact_solve_k_extrap"]),
        token_accuracy=float(tc["token_accuracy"]),
        teacher_endpoint_trajectory_gap=float(ttc["endpoint_trajectory_gap"]),
    )

    gpu = entry["gpu_telemetry"]
    ag = entry["agonist"]
    t_ag = teacher["agonist"]
    mcp = entry["mcp"]
    t_mcp = teacher["mcp"]

    handoff = evaluate_handoff_gates(
        agonist_blocking=blocking_gates,
        agonist_stratified_by="sudoku_hole_difficulty_family",
        agonist_margin_only_auroc=float(ag["margin_only_auroc"]),
        agonist_margin_plus_trace_auroc=float(ag["margin_plus_trace_auroc"]),
        agonist_teacher_delta_auroc=float(t_ag["delta_auroc"]),
        constellation_blocking=blocking_gates,
        target_envelope_bytes=int(const_cfg["target_envelope_bytes"]),
        runtime_reserve_bytes=int(const_cfg["runtime_reserve_bytes"]),
        min_resident_instances=int(const_cfg["min_resident_instances"]),
        candidate_peak_hbm_bytes=int(gpu["peak_hbm_bytes"]),
        host_swap_bytes=int(gpu["host_swap_bytes"]),
        constellation_aggregate_tok_per_sec=float(gpu["constellation_aggregate_tok_per_sec"]),
        candidate_b1_tok_per_sec=float(gpu["b1_tok_per_sec"]),
        mcp_blocking=blocking_gates,
        mcp_deadline_ms=50,
        mcp_schema_pass_rate=float(mcp["schema_pass_rate"]),
        mcp_teacher_schema_pass_rate=float(t_mcp["schema_pass_rate"]),
        mcp_abstention_f1=float(mcp["abstention_f1"]),
        mcp_teacher_abstention_f1=float(t_mcp["abstention_f1"]),
        mcp_latency_p99_ms=float(mcp["latency_p99_ms"]),
        mcp_timeout_rate=float(mcp["timeout_rate"]),
    )

    track_ok = (declared_track == "A_WEIGHT_OPERATOR" and track_metrics["track_a_purity"]["passed"]) or (
        declared_track == "B_VISIT_COMPILED_CYBORG" and track_metrics["track_b_cyborg"]["passed"]
    )
    ok = (
        track_ok
        and bool(track_metrics["track_c_trajectory_depth"]["passed"])
        and bool(track_metrics["track_d_slice_retention"]["passed"])
        and all(
            (not handoff[g]["blocking"]) or (handoff[g]["status"] == "PASS")
            for g in ("agonist_observer", "constellation_packing", "mcp_deadline_fidelity")
        )
    )
    return ok, track_metrics, handoff


def build_receipt_for_candidate(
    raw: dict[str, Any],
    cand_key: str,
    *,
    run_id: str,
    declared_track: str,
    interventions: list[str],
    git_commit: str,
) -> dict[str, Any]:
    teacher = raw["models"]["teacher_m0"]
    cand = raw["models"][cand_key]
    const_cfg = raw["constellation_slice"]

    teacher_mdl, _ = _total_mdl_bytes(teacher)
    teacher_hbm = int(teacher["gpu_telemetry"]["peak_hbm_bytes"])
    _cand_mdl, cand_sym = _total_mdl_bytes(cand)
    cand_hbm = int(cand["gpu_telemetry"]["peak_hbm_bytes"])

    teacher_ref = {
        "model_id": "sudoku_trm_teacher_d384_l2_k6_bf16",
        "git_commit": git_commit,
        "weights_sha256": str(teacher["weights_sha256"]),
        "mdl_bytes": int(teacher_mdl),
        "peak_hbm_bytes": int(teacher_hbm),
        "native_agg_score": float(teacher["native_agg_score"]),
    }
    candidate_ref = {
        "model_id": cand_key,
        "git_commit": git_commit,
        "weights_sha256": str(cand["weights_sha256"]),
        "declared_track": declared_track,
        "is_recurrent": True,
        "interventions": interventions,
    }

    byte_ledger = build_byte_ledger(
        context_length_tokens=81,
        weights_bytes=int(cand["mdl"]["weights_bytes"]),
        sparse_indices_bytes=int(cand["mdl"]["sparse_indices_bytes"]),
        codebooks_bytes=int(cand["mdl"]["codebooks_bytes"]),
        adapters_bytes=int(cand["mdl"]["adapters_bytes"]),
        symbolic_code_zstd_bytes=int(cand_sym),
        peak_hbm_bytes=int(cand_hbm),
        teacher_mdl_bytes=int(teacher_mdl),
        teacher_peak_hbm_bytes=int(teacher_hbm),
    )

    tg = teacher["gpu_telemetry"]
    cg = cand["gpu_telemetry"]
    serving_telemetry = build_serving_telemetry(
        b1_tok_per_sec=float(cg["b1_tok_per_sec"]),
        teacher_b1_tok_per_sec=float(tg["b1_tok_per_sec"]),
        ttft_p99_ms=float(cg["b1_p99_ms"]),
        concurrent_requests=int(cg["concurrent_requests"]),
        bn_tok_per_sec=float(cg["bn_tok_per_sec"]),
        teacher_bn_tok_per_sec=float(tg["bn_tok_per_sec"]),
        step_latency_p99_ms=float(cg["bn_p99_ms"]),
    )

    _, track_metrics, handoff_gates = _is_entry_admissible(
        cand, teacher, const_cfg, declared_track=declared_track, blocking_gates=True
    )

    # Assemble mandatory matched-budget baseline front
    baseline_map = [
        ("scratch_small", "baseline_scratch_small"),
        ("kl_distilled", "baseline_kl_distilled"),
        ("native_ptq", "baseline_native_ptq_int4"),
    ]
    baseline_entries: list[dict[str, Any]] = []
    for fam, bkey in baseline_map:
        b = raw["models"][bkey]
        b_mdl, _ = _total_mdl_bytes(b)
        b_adm, _, _ = _is_entry_admissible(
            b, teacher, const_cfg, declared_track="A_WEIGHT_OPERATOR", blocking_gates=True
        )
        baseline_entries.append(
            {
                "family": fam,
                "model_id": bkey,
                "admissible": bool(b_adm),
                "total_mdl_bytes": int(b_mdl),
                "peak_hbm_bytes": int(b["gpu_telemetry"]["peak_hbm_bytes"]),
                "native_agg_score": float(b["native_agg_score"]),
                "decode_b1_tok_per_sec": float(b["gpu_telemetry"]["b1_tok_per_sec"]),
                "decode_bn_tok_per_sec": float(b["gpu_telemetry"]["bn_tok_per_sec"]),
            }
        )

    receipt = score_compactification_run(
        run_id=run_id,
        hardware_profile=raw["hardware_profile"],
        teacher_ref=teacher_ref,
        candidate_ref=candidate_ref,
        byte_ledger=byte_ledger,
        serving_telemetry=serving_telemetry,
        track_metrics=track_metrics,
        matched_budget_baselines={"budget_tolerance_eps": 0.05, "entries": baseline_entries},
        handoff_gates=handoff_gates,
    )
    errs = validate_receipt_schema(receipt)
    assert not errs, f"Schema validation failed for {run_id}: {errs}"
    assert verify_receipt_sha256(receipt), f"SHA-256 verification failed for {run_id}"
    return receipt


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()

    raw = json.loads(args.raw.read_text(encoding="utf-8"))
    args.out_dir.mkdir(parents=True, exist_ok=True)
    git_commit = _git_head()

    targets = [
        (
            "stage2_asvd_ffn_pss01",
            "sudoku-trm-track-a-stage2-structural-bf16",
            "A_WEIGHT_OPERATOR",
            [
                "step_balanced_cgc01_residual_projection",
                "shrinkage_whitened_coupled_asvd_qk_vo",
                "activation_weighted_swiglu_pruning",
                "pss01_protected_subspace_surgery",
            ],
            "receipt_stage2_structural_compact.json",
        ),
        (
            "track_a_direct_compact_z16",
            "sudoku-trm-track-a-direct-compact-z16",
            "A_WEIGHT_OPERATOR",
            [
                "step_balanced_cgc01_residual_projection",
                "shrinkage_whitened_coupled_asvd_qk_vo",
                "activation_weighted_swiglu_pruning",
                "pss01_protected_subspace_surgery",
                "chebyshev_deg4_silu_folding",
                "z16_spherical_lattice_1stage",
                "causal_patched_z16_2stage_residual",
            ],
            "receipt_track_a_direct_compact.json",
        ),
        (
            "track_b_cyborg_compact_z16",
            "sudoku-trm-track-b-cyborg-compact-z16",
            "B_VISIT_COMPILED_CYBORG",
            [
                "step_balanced_cgc01_residual_projection",
                "shrinkage_whitened_coupled_asvd_qk_vo",
                "activation_weighted_swiglu_pruning",
                "pss01_protected_subspace_surgery",
                "chebyshev_deg4_silu_folding",
                "z16_spherical_lattice_1stage",
                "causal_patched_z16_2stage_residual",
                "visit_compiled_sudoku_peer_consistency",
            ],
            "receipt_track_b_cyborg_compact.json",
        ),
    ]

    summary: dict[str, Any] = {}
    for key, run_id, track, interventions, fname in targets:
        receipt = build_receipt_for_candidate(
            raw,
            key,
            run_id=run_id,
            declared_track=track,
            interventions=interventions,
            git_commit=git_commit,
        )
        out_path = args.out_dir / fname
        out_path.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        bl = receipt["byte_ledger"]
        st = receipt["serving_telemetry"]
        tm = receipt["track_metrics"]
        ps = receipt["pareto_scoring"]
        hg = receipt["handoff_gates"]
        summary[key] = {
            "receipt": fname,
            "receipt_sha256": receipt["receipt_sha256"],
            "verdict": receipt["verdict"],
            "mdl_bytes": bl["total_mdl_bytes"],
            "mdl_ratio": bl["mdl_compression_ratio"],
            "hbm_ratio": bl["hbm_compression_ratio"],
            "b1_speedup": st["batch_1"]["speedup_ratio"],
            "b32_speedup": st["batched_concurrency"]["speedup_ratio"],
            "native_agg": tm["track_d_slice_retention"]["native_agg_score"],
            "min_slice_delta": tm["track_d_slice_retention"]["min_slice_delta"],
            "track_c_passed": tm["track_c_trajectory_depth"]["passed"],
            "track_d_passed": tm["track_d_slice_retention"]["passed"],
            "gates": {
                k: hg[k]["status"] for k in ("agonist_observer", "constellation_packing", "mcp_deadline_fidelity")
            },
            "dens_plane": ps["density_plane"],
            "serv_plane": ps["serving_plane"],
        }
        print(
            f"[{key}] verdict={receipt['verdict']['code']} "
            f"| MDL={bl['total_mdl_bytes']:,}B ({bl['mdl_compression_ratio']:.2f}x) "
            f"| HBM={bl['hbm_compression_ratio']:.2f}x | b1={st['batch_1']['speedup_ratio']:.2f}x "
            f"| b32={st['batched_concurrency']['speedup_ratio']:.2f}x "
            f"| agg={tm['track_d_slice_retention']['native_agg_score']:.4f} "
            f"| min_d={tm['track_d_slice_retention']['min_slice_delta']:+.4f} "
            f"| gates={summary[key]['gates']} | sha={receipt['receipt_sha256'][:12]}",
            flush=True,
        )

    (args.out_dir / "scored_summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
