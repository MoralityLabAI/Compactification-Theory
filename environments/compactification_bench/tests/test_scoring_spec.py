"""Exhaustive unit and mathematical tests for Sections 1-4 of Compactification Bench."""

from __future__ import annotations

import copy
import math

import numpy as np
import pytest
from scipy.optimize import linprog

from compactification_bench.scoring import (
    ALL_SLICES,
    DEFAULT_NADIR_REF,
    build_byte_ledger,
    build_serving_telemetry,
    compute_stratified_auroc,
    evaluate_handoff_gates,
    evaluate_track_metrics,
    hypervolume_3d,
    normalized_density_vector,
    normalized_serving_vector,
    score_compactification_run,
    solve_convex_hull_lp,
    validate_receipt_schema,
    verify_receipt_sha256,
    zstd19_byte_length,
)


def _sample_hw() -> dict:
    return {
        "gpu_model": "NVIDIA GeForce RTX 5080 16GB",
        "vram_bytes": 16 * (1024**3),
        "cuda_version": "12.8",
        "serving_runtime": "vllm-0.8.4",
        "kernel_backend": "triton-flash3",
    }


def _sample_slices(delta_override: dict[str, float] | None = None) -> dict[str, tuple[float, float]]:
    base = {s: (0.85, 0.86) for s in ALL_SLICES}
    if delta_override:
        for k, d in delta_override.items():
            t = base[k][1]
            base[k] = (max(0.0, min(1.0, t + d)), t)
    return base


def _sample_baselines(
    cand_mdl: int,
    cand_hbm: int,
    *,
    drop_family: str | None = None,
    ptq_score: float = 0.82,
    ptq_mdl: int | None = None,
    ptq_b1: float = 80.0,
    ptq_bn: float = 2000.0,
) -> dict:
    entries = [
        {
            "family": "scratch_small",
            "model_id": "scratch-1",
            "admissible": False,
            "total_mdl_bytes": int(cand_mdl * 1.02),
            "peak_hbm_bytes": int(cand_hbm * 1.05),
            "native_agg_score": 0.68,
            "decode_b1_tok_per_sec": 110.0,
            "decode_bn_tok_per_sec": 2800.0,
        },
        {
            "family": "kl_distilled",
            "model_id": "kl-1",
            "admissible": False,
            "total_mdl_bytes": int(cand_mdl * 1.02),
            "peak_hbm_bytes": int(cand_hbm * 1.05),
            "native_agg_score": 0.72,
            "decode_b1_tok_per_sec": 110.0,
            "decode_bn_tok_per_sec": 2800.0,
        },
        {
            "family": "native_ptq",
            "model_id": "ptq-nvfp4",
            "admissible": True,
            "total_mdl_bytes": ptq_mdl if ptq_mdl is not None else int(cand_mdl * 1.6),
            "peak_hbm_bytes": int(ptq_mdl * 1.1) if ptq_mdl is not None else int(cand_hbm * 1.5),
            "native_agg_score": ptq_score,
            "decode_b1_tok_per_sec": ptq_b1,
            "decode_bn_tok_per_sec": ptq_bn,
        },
    ]
    if drop_family is not None:
        entries = [e for e in entries if e["family"] != drop_family]
    return {"budget_tolerance_eps": 0.05, "entries": entries}


def test_zstd19_and_mdl_byte_ledger() -> None:
    assert zstd19_byte_length(b"") == 0
    raw = "if tok in (10,11) and head < 3: route = EXAMPLES\n" * 5
    zlen = zstd19_byte_length(raw)
    assert 0 < zlen < len(raw.encode("utf-8"))

    ledger = build_byte_ledger(
        context_length_tokens=4096,
        weights_bytes=1_000_000,
        sparse_indices_bytes=200_000,
        codebooks_bytes=50_000,
        adapters_bytes=25_000,
        symbolic_code_zstd_bytes=zlen,
        peak_hbm_bytes=2_000_000_000,
        teacher_mdl_bytes=8_000_000,
        teacher_peak_hbm_bytes=8_000_000_000,
    )
    assert ledger["total_mdl_bytes"] == 1_275_000 + zlen
    assert math.isclose(ledger["hbm_compression_ratio"], 4.0)


def test_unclipped_negative_normalization_below_nadir() -> None:
    v_dens = normalized_density_vector(
        agg_score=0.80,
        mdl_bytes=2000,
        peak_hbm_bytes=4000,
        teacher_agg_score=0.80,
        teacher_mdl_bytes=1000,
        teacher_peak_hbm_bytes=2000,
    )
    assert v_dens[0] == pytest.approx(1.0)
    assert v_dens[1] < 0.0 and v_dens[2] < 0.0
    assert hypervolume_3d([v_dens], DEFAULT_NADIR_REF) == 0.0

    v_serv = normalized_serving_vector(
        agg_score=0.80,
        b1_tok_per_sec=25.0,
        bn_tok_per_sec=500.0,
        teacher_agg_score=0.80,
        teacher_b1_tok_per_sec=50.0,
        teacher_bn_tok_per_sec=1000.0,
    )
    assert v_serv[1] == pytest.approx(-1.0 / 3.0)
    assert v_serv[2] == pytest.approx(-1.0 / 3.0)


def test_exact_convex_hull_lp_matches_scipy_across_100_random_cases() -> None:
    rng = np.random.default_rng(12345)
    for _ in range(100):
        n = int(rng.integers(2, 10))
        qs = rng.uniform(0.5, 0.95, size=n)
        r1 = rng.uniform(1.0, 10.0, size=n)
        r2 = rng.uniform(1.0, 10.0, size=n)
        t1 = float(rng.uniform(0.5, 11.0))
        t2 = float(rng.uniform(0.5, 11.0))

        pts = [(float(qs[i]), float(r1[i]), float(r2[i])) for i in range(n)]
        feas_exact, val_exact = solve_convex_hull_lp(pts, t1, t2)

        res = linprog(
            c=-qs,
            A_ub=np.vstack([r1, r2]),
            b_ub=np.array([t1, t2]),
            A_eq=np.ones((1, n)),
            b_eq=np.array([1.0]),
            bounds=[(0.0, 1.0)] * n,
            method="highs",
        )
        assert feas_exact == bool(res.success)
        if res.success:
            assert val_exact is not None
            assert abs(val_exact - (-float(res.fun))) < 1e-8


def _brute_force_hv_3d(
    points: list[tuple[float, float, float]],
    nadir: tuple[float, float, float],
) -> float:
    """Independent exact 3D grid-cell decomposition verifier for hypervolume_3d."""
    rx, ry, rz = nadir
    valid = [p for p in points if p[0] > rx and p[1] > ry and p[2] > rz]
    if not valid:
        return 0.0
    xs = sorted({rx, *(p[0] for p in valid)})
    ys = sorted({ry, *(p[1] for p in valid)})
    zs = sorted({rz, *(p[2] for p in valid)})
    vol = 0.0
    for ix in range(len(xs) - 1):
        xm = 0.5 * (xs[ix] + xs[ix + 1])
        dx = xs[ix + 1] - xs[ix]
        for iy in range(len(ys) - 1):
            ym = 0.5 * (ys[iy] + ys[iy + 1])
            dy = ys[iy + 1] - ys[iy]
            for iz in range(len(zs) - 1):
                zm = 0.5 * (zs[iz] + zs[iz + 1])
                if any(p[0] >= xm and p[1] >= ym and p[2] >= zm for p in valid):
                    vol += dx * dy * (zs[iz + 1] - zs[iz])
    return vol


def test_exact_3d_hypervolume_matches_bruteforce_across_40_clouds() -> None:
    rng = np.random.default_rng(67890)
    for _ in range(40):
        n = int(rng.integers(1, 8))
        pts = [
            (float(rng.uniform(0.3, 1.2)), float(rng.uniform(-0.2, 1.0)), float(rng.uniform(-0.2, 1.0)))
            for _ in range(n)
        ]
        hv_fast = hypervolume_3d(pts, DEFAULT_NADIR_REF)
        hv_ref = _brute_force_hv_3d(pts, DEFAULT_NADIR_REF)
        assert abs(hv_fast - hv_ref) < 1e-11


def test_stratified_auroc_eliminates_allocation_confound() -> None:
    # Construct confounded dataset where raw pooling would give misleading AUROC,
    # while within-stratum scores perfectly separate y=1 from y=0.
    labels = [0, 1, 0, 1, 0, 1, 0, 1]
    strata = ["famA", "famA", "famA", "famA", "famB", "famB", "famB", "famB"]
    # famA has scores in [10, 11]; famB has scores in [0, 1]; within each fam, y=1 > y=0
    scores = [10.0, 11.0, 10.2, 11.2, 0.0, 1.0, 0.2, 1.2]
    assert compute_stratified_auroc(labels, scores, strata) == pytest.approx(1.0)


def _run_case(
    *,
    declared_track: str = "A_WEIGHT_OPERATOR",
    is_recurrent: bool = False,
    symbolic_bytes: int = 0,
    slice_overrides: dict[str, float] | None = None,
    cand_mdl: int = 2_000_000_000,
    cand_hbm: int = 2_600_000_000,
    cand_b1: float = 120.0,
    cand_bn: float = 3400.0,
    ptq_score: float = 0.82,
    ptq_mdl: int | None = None,
    ptq_b1: float = 80.0,
    ptq_bn: float = 2000.0,
    drop_family: str | None = None,
    hw_matches: bool = True,
    agonist_m_plus: float = 0.88,
    cand_ood_drop: float = 0.05,
    k_extrap_exact: float = 0.78,
    tok_acc: float = 0.91,
) -> dict:
    teacher_mdl = 8_000_000_000
    teacher_hbm = 9_000_000_000
    teacher_ref = {
        "model_id": "teacher-0",
        "git_commit": "abc1234",
        "weights_sha256": "a" * 64,
        "mdl_bytes": teacher_mdl,
        "peak_hbm_bytes": teacher_hbm,
        "native_agg_score": 0.86,
    }
    cand_ref = {
        "model_id": "cand-0",
        "git_commit": "def5678",
        "weights_sha256": "b" * 64,
        "declared_track": declared_track,
        "is_recurrent": is_recurrent,
        "interventions": ["chebyshev_fold", "lattice_z16"],
    }
    ledger = build_byte_ledger(
        context_length_tokens=4096,
        weights_bytes=max(1, cand_mdl - symbolic_bytes),
        sparse_indices_bytes=0,
        codebooks_bytes=0,
        adapters_bytes=0,
        symbolic_code_zstd_bytes=symbolic_bytes,
        peak_hbm_bytes=cand_hbm,
        teacher_mdl_bytes=teacher_mdl,
        teacher_peak_hbm_bytes=teacher_hbm,
    )
    telem = build_serving_telemetry(
        b1_tok_per_sec=cand_b1,
        teacher_b1_tok_per_sec=50.0,
        ttft_p99_ms=45.0,
        concurrent_requests=32,
        bn_tok_per_sec=cand_bn,
        teacher_bn_tok_per_sec=1500.0,
        step_latency_p99_ms=11.0,
    )
    tracks = evaluate_track_metrics(
        declared_track=declared_track,
        is_recurrent=is_recurrent,
        symbolic_code_zstd_bytes=symbolic_bytes,
        slice_scores=_sample_slices(slice_overrides),
        candidate_ood_drop=cand_ood_drop if declared_track == "B_VISIT_COMPILED_CYBORG" else None,
        teacher_ood_drop=0.04 if declared_track == "B_VISIT_COMPILED_CYBORG" else None,
        k_train=6 if is_recurrent else None,
        k_extrap=10 if is_recurrent else None,
        exact_solve_k_train=0.84 if is_recurrent else None,
        exact_solve_k_extrap=k_extrap_exact if is_recurrent else None,
        teacher_exact_solve_k_extrap=0.82 if is_recurrent else None,
        token_accuracy=tok_acc if is_recurrent else None,
        teacher_endpoint_trajectory_gap=0.12 if is_recurrent else None,
    )
    n_res = max(0, (16 * (1024**3) - 2 * (1024**3)) // cand_hbm)
    gates = evaluate_handoff_gates(
        agonist_margin_only_auroc=0.60,
        agonist_margin_plus_trace_auroc=agonist_m_plus,
        agonist_teacher_delta_auroc=0.30,
        target_envelope_bytes=16 * (1024**3),
        runtime_reserve_bytes=2 * (1024**3),
        min_resident_instances=2,
        candidate_peak_hbm_bytes=cand_hbm,
        host_swap_bytes=0,
        constellation_aggregate_tok_per_sec=float(n_res) * cand_b1 * 0.92,
        candidate_b1_tok_per_sec=cand_b1,
        mcp_schema_pass_rate=0.99,
        mcp_teacher_schema_pass_rate=0.992,
        mcp_abstention_f1=0.90,
        mcp_teacher_abstention_f1=0.91,
        mcp_latency_p99_ms=1800.0,
        mcp_timeout_rate=0.002,
    )
    baselines = _sample_baselines(
        cand_mdl,
        cand_hbm,
        drop_family=drop_family,
        ptq_score=ptq_score,
        ptq_mdl=ptq_mdl,
        ptq_b1=ptq_b1,
        ptq_bn=ptq_bn,
    )
    return score_compactification_run(
        run_id="test-run",
        hardware_profile=_sample_hw(),
        teacher_ref=teacher_ref,
        candidate_ref=cand_ref,
        byte_ledger=ledger,
        serving_telemetry=telem,
        track_metrics=tracks,
        matched_budget_baselines=baselines,
        handoff_gates=gates,
        hardware_profile_matches=hw_matches,
        timestamp_utc="2026-12-23T00:00:00Z",
    )


def test_all_six_verdicts_and_canonical_schema_sealing() -> None:
    # 1. PROMOTE_BOTH
    r_both = _run_case()
    assert r_both["verdict"]["code"] == "PROMOTE_BOTH"
    assert r_both["pareto_scoring"]["density_plane"]["extends_resource_boundary"] is True
    assert verify_receipt_sha256(r_both)
    assert validate_receipt_schema(r_both) == []

    # Tamper detection
    tampered = copy.deepcopy(r_both)
    tampered["verdict"]["reason"] = "tampered"
    assert not verify_receipt_sha256(tampered)

    # 2. PROMOTE_DENSITY (slower than teacher / PTQ on serving plane, beats on density)
    r_dens = _run_case(cand_b1=45.0, cand_bn=1400.0)
    assert r_dens["verdict"]["code"] == "PROMOTE_DENSITY"
    assert validate_receipt_schema(r_dens) == []

    # 3. PROMOTE_SPEED (larger than PTQ on density plane, beats on serving plane)
    r_spd = _run_case(
        cand_mdl=5_000_000_000,
        cand_hbm=5_200_000_000,
        ptq_mdl=3_000_000_000,
        ptq_score=0.855,
        cand_b1=150.0,
        cand_bn=4200.0,
    )
    assert r_spd["verdict"]["code"] == "PROMOTE_SPEED"
    assert validate_receipt_schema(r_spd) == []

    # 4. HOLD_GATE_FAIL — sentinel slice drops -0.08 while native slices stay high
    r_hold_d = _run_case(slice_overrides={"sentinel_oolong": -0.08})
    assert r_hold_d["verdict"]["code"] == "HOLD_GATE_FAIL"
    assert r_hold_d["track_metrics"]["track_d_slice_retention"]["passed"] is False
    assert validate_receipt_schema(r_hold_d) == []

    # 4b. HOLD_GATE_FAIL — Agonist observer gate fails
    r_hold_obs = _run_case(agonist_m_plus=0.61)
    assert r_hold_obs["verdict"]["code"] == "HOLD_GATE_FAIL"
    assert r_hold_obs["handoff_gates"]["agonist_observer"]["status"] == "FAIL"

    # 4c. HOLD_GATE_FAIL — Track A purity violated by symbolic code bytes > 0
    r_hold_a = _run_case(declared_track="A_WEIGHT_OPERATOR", symbolic_bytes=42)
    assert r_hold_a["verdict"]["code"] == "HOLD_GATE_FAIL"
    assert r_hold_a["track_metrics"]["track_a_purity"]["passed"] is False

    # 4d. Track B OOD gate pass vs fail
    r_b_pass = _run_case(declared_track="B_VISIT_COMPILED_CYBORG", symbolic_bytes=84, cand_ood_drop=0.065)
    assert r_b_pass["verdict"]["code"] == "PROMOTE_BOTH"
    r_b_fail = _run_case(declared_track="B_VISIT_COMPILED_CYBORG", symbolic_bytes=84, cand_ood_drop=0.095)
    assert r_b_fail["verdict"]["code"] == "HOLD_GATE_FAIL"

    # 4e. Track C Endpoint-Trajectory Gap G_ET failure despite high token accuracy
    r_c_fail = _run_case(is_recurrent=True, k_extrap_exact=0.60, tok_acc=0.94)
    assert r_c_fail["verdict"]["code"] == "HOLD_GATE_FAIL"
    assert r_c_fail["track_metrics"]["track_c_trajectory_depth"]["passed"] is False

    # 5. REJECT_DOMINATED (slower and larger than PTQ and lower quality)
    r_rej = _run_case(
        cand_mdl=5_500_000_000,
        cand_hbm=5_500_000_000,
        cand_b1=65.0,
        cand_bn=1600.0,
        ptq_mdl=3_000_000_000,
        ptq_score=0.855,
        ptq_b1=95.0,
        ptq_bn=2400.0,
    )
    assert r_rej["verdict"]["code"] == "REJECT_DOMINATED"
    assert validate_receipt_schema(r_rej) == []

    # 6. INVALID_RUN (missing baseline family or mismatched hardware profile)
    r_inv1 = _run_case(drop_family="kl_distilled")
    assert r_inv1["verdict"]["code"] == "INVALID_RUN"
    r_inv2 = _run_case(hw_matches=False)
    assert r_inv2["verdict"]["code"] == "INVALID_RUN"
