"""Unit tests for CB26-MOL-BLC 3D Parameter-Compactness Z-Axis Frontier Engine."""

from __future__ import annotations

from compactification_bench.cb26_zaxis_frontier import (
    build_zaxis_point,
    compute_delta_hv_3d,
    compute_mdl_bytes,
    compute_z_axis_curve_summary,
    holm_bonferroni,
    normalize_z_compactness,
    paired_root_bootstrap_ci,
    pareto_nondominated_3d,
    seal_cb26_receipt,
    verify_cb26_receipt,
)


def _make_pt(
    method: str,
    z_param: float,
    x: float,
    y: float,
    *,
    tier: str = "TIER_A1_BOUNDED_CALIBRATION_COMPACT",
    sym_bytes: int = 0,
    fc: float = 0.05,
    cos: float | None = None,
):
    p_teacher = 40000
    p_cand = max(100, round(p_teacher / z_param))
    mdl_t = p_teacher * 2
    mdl_c = p_cand * 2 + sym_bytes
    return build_zaxis_point(
        domain="sudoku",
        method=method,
        evidence_tier=tier,
        z_rung_label=f"{int(z_param)}x",
        param_count=p_cand,
        teacher_param_count=p_teacher,
        mdl_total_bytes=mdl_c,
        teacher_mdl_bytes=mdl_t,
        x_verified_utility=x,
        x_ci95=(max(0.0, x - 0.05), min(1.0, x + 0.05)),
        y_blc_causal_fidelity=y,
        y_ci95=(max(0.0, y - 0.05), min(1.0, y + 0.05)),
        ood_utility=x * 0.9,
        false_consistency_rate=fc,
        latency_ms_per_root=1.2,
        flops_per_root=1e6,
        adaptation_steps=40,
        adaptation_wall_s=2.0,
        symbolic_code_zstd_bytes=sym_bytes,
        teacher_utility=0.90,
        n_roots=64,
        n_seeds=2,
        high_activation_cos=cos,
    )


def test_z_compactness_normalization_and_anti_smuggling():
    assert normalize_z_compactness(1.0) == 0.0
    assert abs(normalize_z_compactness(8.0, r_max=64.0) - 0.5) < 1e-9
    # Non-Track-B arm smuggling symbolic code fails provenance gate!
    smuggled = _make_pt("bad_arm", 8.0, 0.92, 0.95, tier="TIER_A0_ZERO_SGD_DIRECT_COMPACT", sym_bytes=50000)
    assert smuggled.z_smuggling_flag is True
    assert smuggled.hard_gates["provenance"] is False
    assert smuggled.admissible is False
    # Track-B arm properly declaring symbolic bytes clears provenance if MDL is accounted
    cyborg = _make_pt("cyborg_b", 8.0, 0.92, 0.95, tier="TIER_B_BLC_CYBORG_HYBRID", sym_bytes=800)
    assert cyborg.z_smuggling_flag is False
    assert cyborg.hard_gates["provenance"] is True


def test_nk_gdl_mirage_detection_blocks_activation_mirage():
    mirage = _make_pt("sae_mirage", 4.0, 0.40, 0.55, cos=0.96)
    assert mirage.nk_gdl_mirage_flag is True
    assert mirage.hard_gates["nk_gdl_no_mirage"] is False
    assert mirage.admissible is False


def test_3d_hypervolume_delta_hv_and_z_axis_collapse_knee():
    blc_pts = [
        _make_pt("blc", 2.0, 0.89, 0.94),
        _make_pt("blc", 4.0, 0.87, 0.91),
        _make_pt("blc", 8.0, 0.86, 0.88),
        _make_pt("blc", 16.0, 0.72, 0.76),
    ]
    pca_pts = [
        _make_pt("pca", 2.0, 0.80, 0.82),
        _make_pt("pca", 4.0, 0.62, 0.65),
        _make_pt("pca", 8.0, 0.35, 0.42),
        _make_pt("pca", 16.0, 0.15, 0.20),
    ]
    s_blc = compute_z_axis_curve_summary(blc_pts, teacher_utility=0.90)
    s_pca = compute_z_axis_curve_summary(pca_pts, teacher_utility=0.90)
    assert s_blc["critical_collapse_knee_z"] >= 7.9
    assert s_pca["critical_collapse_knee_z"] == 1.0
    assert s_blc["auc_z_utility"] > s_pca["auc_z_utility"] + 0.25
    assert s_blc["hv3d_param_full"] > s_pca["hv3d_param_full"]

    dhv = compute_delta_hv_3d(blc_pts, pca_pts)
    assert dhv["delta_hv_3d"] > 0.05
    nd = pareto_nondominated_3d(blc_pts + pca_pts)
    assert all(p.method == "blc" for p in nd)


def test_mdl_zstd_bootstrap_holm_and_receipt_sealing():
    mdl = compute_mdl_bytes(param_count=1000, bytes_per_param=2.0, symbolic_source="def f(x): return x + 1\n" * 10)
    assert mdl["symbolic_code_zstd_bytes"] > 0
    assert mdl["total_mdl_bytes"] == 2000 + mdl["symbolic_code_zstd_bytes"]

    ci = paired_root_bootstrap_ci([0.2, 0.3, 0.25, 0.35, 0.28, 0.22, 0.31, 0.27], n_boot=1000, seed=42)
    assert ci["ci_lo"] > 0.15 and ci["p_two_sided"] < 0.05
    adj = holm_bonferroni({"a": 0.005, "b": 0.04, "c": 0.20})
    assert adj["a"] == 0.015 and adj["b"] == 0.08 and adj["c"] == 0.20

    sealed = seal_cb26_receipt({"ok": True, "val": 123})
    assert verify_cb26_receipt(sealed) is True
    sealed["val"] = 999
    assert verify_cb26_receipt(sealed) is False
