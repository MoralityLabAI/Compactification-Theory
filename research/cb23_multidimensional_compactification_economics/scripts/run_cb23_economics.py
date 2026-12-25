"""CB23 End-to-End Multidimensional Compactification Economics Runner & Frontier Visualizer.

Executes strictly CPU-only deterministic validation, non-compensatory qualification,
interval-aware 5D Pareto frontier analysis across resource-specific budget slices,
strictly unpooled replay across CB21 / CB22 / BLC21 / Mechanism-02 / Mechanism-03 frozen
receipts, exact-rational counterexample verification, and deterministic PNG/SVG frontier plots.

Zero GPU workloads, zero paid API calls, zero model training, zero pooling across
evidence tiers, and zero retroactive re-scoring of sealed claims as new confirmations.
"""

from __future__ import annotations

import hashlib
import json
import math
from fractions import Fraction
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from compactification_bench.cb23_math import (
    DEFAULT_RESOURCE_BUDGET_SLICES,
    compare_candidates_interval_pareto,
    compute_adaptation_breakeven,
    compute_interval_pareto_frontier,
    compute_lifecycle_cost,
    evaluate_resource_budget_slices,
    exact_compression_masked_regression_witness,
    exact_deployment_vs_adaptation_witness,
    exact_non_compensatory_impossibility_witness,
    qualify_non_compensatory,
)
from compactification_bench.cb23_replay import (
    FROZEN_REPLAY_TIERS,
    PINNED_INPUT_SHA256,
    TIER_BLC21_DUAL_NPU,
    TIER_BLC21_HANDOFF_V2,
    TIER_CB21_LIVE,
    TIER_CB22_FORMAT_REPAIR,
    TIER_CB22_STAGECRAFT,
    TIER_MECH02_TIER1,
    TIER_MECH02_TIER2,
    TIER_MECH02_TIER3_ABLATION,
    TIER_MECH02_TIER3_LIVE,
    TIER_MECH03_LIVE_BLC21,
    build_cb23_counterexamples,
    replay_all_frozen_tiers,
    resolve_repo_root,
)
from compactification_bench.cb23_schema import (
    SCHEMA_VERSION_CB23,
    audit_cost_provenance_integrity,
    canonical_cb23_sha256,
    validate_cb23_record,
)

FOUNDATION_PINS: dict[str, dict[str, str]] = {
    "cb21": {
        "repo": "MoralityLabAI/Compactification-Theory",
        "commit": "98967ae6deee51d5f2d49103933512a1ac38d35f",
        "path": "research/cb21_native_behavioral_retention/REPORT.md",
    },
    "cb22_blc": {
        "repo": "MoralityLabAI/Compactification-Theory",
        "commit": "1ec0f55955078d3eb97cf45dc355f952efabec69",
        "path": "research/cb22_blc_constraint_compactification/REPORT.md",
    },
    "blc21_handoff_v2": {
        "repo": "MoralityLabAI/BPD",
        "commit": "805f235debc3394838014013308c94231489cecf",
        "path": "mechinterp/bpd/experiments/blc21/receipts/e2e_eval/cb22_evalmath_handoff_v2.json",
    },
    "mechanism_02_reconciliation": {
        "repo": "MoralityLabAI/EvalMath",
        "commit": "fd2792d291ec42c91d38bb37166deb9b6a11474a",
        "path": "docs/compactrsi_mechanism_02.md",
    },
    "mechanism_03_blc21_npu_factorial": {
        "repo": "MoralityLabAI/EvalMath",
        "commit": "04005a4cdcf4b4fd7141b83dd42ffff03e76e64c",
        "path": "experiments/compactrsi_mechanism_03/mech03_summary.json",
    },
}

LIFECYCLE_HORIZONS: tuple[int, ...] = (
    100,
    1_000,
    10_000,
    100_000,
    1_000_000,
    10_000_000,
    54_000_000,
    100_000_000,
    1_000_000_000,
)

# Tier-appropriate 5D / domain objective subsets (no fabricated missing dimensions)
TIER_OBJECTIVES: dict[str, tuple[str, ...]] = {
    TIER_CB21_LIVE: (
        "verified_retained_utility",
        "semantic_fidelity",
        "deployment_cost_vector.peak_hbm_bytes",
        "deployment_cost_vector.latency_ms_per_item",
        "adaptation_cost_vector.adaptation_gpu_hours",
    ),
    TIER_CB22_FORMAT_REPAIR: (
        "verified_retained_utility",
        "semantic_fidelity",
        "deployment_cost_vector.peak_hbm_bytes",
        "deployment_cost_vector.latency_ms_per_item",
        "adaptation_cost_vector.adaptation_gpu_hours",
    ),
    TIER_CB22_STAGECRAFT: (
        "verified_retained_utility",
        "semantic_fidelity",
        "deployment_cost_vector.latency_ms_per_item",
        "deployment_cost_vector.external_symbolic_code_zstd_bytes",
        "adaptation_cost_vector.adaptation_gpu_hours",
    ),
    TIER_BLC21_HANDOFF_V2: (
        "verified_retained_utility",
        "semantic_fidelity",
        "out_of_domain_transfer",
        "deployment_cost_vector.latency_ms_per_item",
        "adaptation_cost_vector.adaptation_gpu_hours",
    ),
    TIER_BLC21_DUAL_NPU: (
        "verified_retained_utility",
        "semantic_fidelity",
        "out_of_domain_transfer",
        "deployment_cost_vector.latency_ms_per_item",
        "adaptation_cost_vector.adaptation_gpu_hours",
    ),
    TIER_MECH02_TIER1: (
        "verified_retained_utility",
        "semantic_fidelity",
        "deployment_cost_vector.latency_ms_per_item",
        "adaptation_cost_vector.adaptation_gpu_hours",
    ),
    TIER_MECH02_TIER2: (
        "verified_retained_utility",
        "semantic_fidelity",
        "deployment_cost_vector.latency_ms_per_item",
        "adaptation_cost_vector.adaptation_gpu_hours",
    ),
    TIER_MECH02_TIER3_LIVE: (
        "verified_retained_utility",
        "semantic_fidelity",
        "deployment_cost_vector.latency_ms_per_item",
        "adaptation_cost_vector.adaptation_gpu_hours",
    ),
    TIER_MECH02_TIER3_ABLATION: (
        "verified_retained_utility",
        "semantic_fidelity",
        "out_of_domain_transfer",
        "deployment_cost_vector.latency_ms_per_item",
        "adaptation_cost_vector.adaptation_gpu_hours",
    ),
    TIER_MECH03_LIVE_BLC21: (
        "verified_retained_utility",
        "semantic_fidelity",
        "out_of_domain_transfer",
        "deployment_cost_vector.latency_ms_per_item",
        "deployment_cost_vector.external_symbolic_code_zstd_bytes",
        "adaptation_cost_vector.adaptation_gpu_hours",
    ),
}


def _file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _json_safe(obj: Any) -> Any:
    if isinstance(obj, Fraction):
        return f"{obj.numerator}/{obj.denominator}" if obj.denominator != 1 else str(obj.numerator)
    if isinstance(obj, dict):
        return {str(k): _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    if isinstance(obj, float) and not math.isfinite(obj):
        return None
    return obj


def _write_json(path: Path, payload: dict[str, Any]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(_json_safe(payload), indent=2, sort_keys=True, ensure_ascii=True) + "\n"
    path.write_text(text, encoding="utf-8", newline="\n")
    return _file_sha256(path)


def _configure_matplotlib() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9.5,
            "axes.titlesize": 11,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.5,
            "axes.edgecolor": "#334155",
            "axes.linewidth": 0.9,
            "axes.grid": True,
            "grid.color": "#cbd5e1",
            "grid.linestyle": "--",
            "grid.alpha": 0.6,
            "legend.frameon": True,
            "legend.facecolor": "#ffffff",
            "legend.edgecolor": "#cbd5e1",
            "svg.hashsalt": "cb23_multidimensional_economics_v1",
            "figure.facecolor": "#ffffff",
            "axes.facecolor": "#f8fafc",
        }
    )


def _save_fig_pair(fig: plt.Figure, out_dir: Path, stem: str) -> dict[str, dict[str, Any]]:
    out_dir.mkdir(parents=True, exist_ok=True)
    png_path = out_dir / f"{stem}.png"
    svg_path = out_dir / f"{stem}.svg"
    fig.savefig(png_path, dpi=180, bbox_inches="tight", metadata={"Software": "CB23"})
    fig.savefig(svg_path, bbox_inches="tight", metadata={"Date": None, "Creator": "CB23"})
    plt.close(fig)
    return {
        "png": {"file": png_path.name, "bytes": png_path.stat().st_size, "sha256": _file_sha256(png_path)},
        "svg": {"file": svg_path.name, "bytes": svg_path.stat().st_size, "sha256": _file_sha256(svg_path)},
    }


def _plot_fig1_compression_masked_regression(
    replay_bundle: dict[str, Any],
    cex_bundle: dict[str, Any],
    figures_dir: Path,
) -> dict[str, dict[str, Any]]:
    """Fig 1: Compression-masked domain regression (Empirical CB21/22 + Exact Witness CE-CB23-1)."""
    fig, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(13.2, 5.2), gridspec_kw={"width_ratios": [1.18, 1.0]})

    cb21_recs = {r["candidate_id"]: r for r in replay_bundle["tiers"][TIER_CB21_LIVE]["records"]}
    cb22_rep = {r["candidate_id"]: r for r in replay_bundle["tiers"][TIER_CB22_FORMAT_REPAIR]["records"]}
    teacher_mdl = float(cb21_recs["NB43-BF16"]["deployment_cost_vector"]["entries"]["persistent_mdl_bytes"]["value"])

    panel_a_arms = [
        ("NB43-BF16", cb21_recs["NB43-BF16"], "#0f766e", "o", "Admissible (Teacher Anchor)"),
        ("NB43-NF4 (raw)", cb21_recs["NB43-NF4"], "#dc2626", "X", "Masked Slice Fail (-9.4pp west)"),
        ("NB43-NF4 + repair", cb22_rep["NB43-NF4+format_repair"], "#2563eb", "s", "Admissible (+2,592B wrapper)"),
        ("NB43-BF16-FullWS", cb21_recs["NB43-BF16-FullWS"], "#ea580c", "D", "Masked Slice Fail (-12.5pp west)"),
        ("NB43-NF4-FullWS", cb21_recs["NB43-NF4-FullWS"], "#9a3412", "v", "Inadmissible (-21.9pp west)"),
        ("Basil-1B-Loop4", cb21_recs["Basil-1B-Loop4"], "#7c3aed", "P", "Inadmissible (100% priv leak)"),
        ("DG-Aleph-1B-Stage2", cb21_recs["DG-Aleph-1B-Stage2"], "#64748b", "^", "Inadmissible (contract+priv)"),
    ]

    for label, rec, color, marker, _desc in panel_a_arms:
        mdl = float(rec["deployment_cost_vector"]["entries"]["persistent_mdl_bytes"]["value"])
        comp = teacher_mdl / mdl
        u = float(rec["verified_retained_utility"]["point"])
        ci_lo, ci_hi = rec["verified_retained_utility"]["ci_95"]
        wd = rec["verified_retained_utility"]["worst_slice_delta"]
        yerr = [[max(0.0, u - ci_lo)], [max(0.0, ci_hi - u)]]
        ax_l.errorbar(
            comp,
            u,
            yerr=yerr,
            fmt=marker,
            color=color,
            markersize=8.5,
            capsize=4,
            elinewidth=1.4,
            zorder=4,
        )
        dx, dy = 0.08, 0.015
        if label == "NB43-BF16":
            dx, dy = 0.14, 0.045
        elif label == "NB43-BF16-FullWS":
            dx, dy = 0.14, -0.095
        elif label == "NB43-NF4 + repair":
            dx, dy = 0.22, 0.045
        elif label == "NB43-NF4 (raw)":
            dx, dy = 0.22, -0.045
        elif label == "NB43-NF4-FullWS":
            dx, dy = 0.22, -0.145
        elif "Basil" in label:
            dx, dy = -1.25, 0.075
        elif "DG-Aleph" in label:
            dx, dy = -1.45, 0.085
        wd_txt = f"min Δ={wd:+.1%}" if wd is not None else ""
        ax_l.annotate(
            f"{label}\n({comp:.2f}x, U={u:.1%}, {wd_txt})",
            xy=(comp, u),
            xytext=(comp + dx, max(0.03, min(0.99, u + dy))),
            fontsize=7.6,
            color=color,
            fontweight="bold" if "NB43-NF4" in label else "normal",
            arrowprops={"arrowstyle": "-", "color": color, "alpha": 0.55, "lw": 0.9},
        )

    ax_l.axhspan(0.8906 - 0.05, 1.0, color="#dcfce7", alpha=0.35, label="Aggregate delta_max=5pp band")
    ax_l.axhline(0.8906 - 0.05, color="#16a34a", linestyle=":", linewidth=1.1)
    ax_l.set_title(
        "A. Empirical CB21/22 Replay: Compression vs. Utility\n(Aggregate Band Hides -9.4pp West Regression)"
    )
    ax_l.set_xlabel("MDL Compression Ratio vs. NB43-BF16 Teacher (higher = smaller)")
    ax_l.set_ylabel("Verified Retained Utility (with 95% Independent-Root CI)")
    ax_l.set_xlim(0.75, 4.85)
    ax_l.set_ylim(-0.04, 1.04)
    ax_l.legend(loc="lower right", fontsize=8.0)

    # Panel B: CE-CB23-1 Exact Counterexample per-slice breakdown
    ce1 = cex_bundle["counterexamples"]["CE-CB23-1"]
    base_r = ce1["baseline"]
    cand_r = ce1["candidate"]
    slices = ["center", "west", "south", "north", "AGGREGATE"]
    base_vals = [base_r["verified_retained_utility"]["per_slice"][s]["point"] for s in slices[:-1]] + [
        base_r["verified_retained_utility"]["point"]
    ]
    cand_vals = [cand_r["verified_retained_utility"]["per_slice"][s]["point"] for s in slices[:-1]] + [
        cand_r["verified_retained_utility"]["point"]
    ]

    x = np.arange(len(slices))
    w = 0.36
    bars_b = ax_r.bar(
        x - w / 2, base_vals, w, label="Dense Teacher (8.0 GB MDL, ADMISSIBLE)", color="#0f766e", alpha=0.88
    )
    cand_colors = ["#2563eb", "#dc2626", "#2563eb", "#2563eb", "#7c3aed"]
    bars_c = ax_r.bar(
        x + w / 2,
        cand_vals,
        w,
        label="4x Compact Candidate (2.0 GB MDL, REJECTED)",
        color=cand_colors,
        alpha=0.88,
    )
    ax_r.axhline(
        0.88 - 0.05, color="#dc2626", linestyle="--", linewidth=1.2, label="Non-compensatory slice floor (0.83)"
    )

    for bar in bars_b:
        h = bar.get_height()
        ax_r.text(bar.get_x() + bar.get_width() / 2, h + 0.012, f"{h:.2f}", ha="center", va="bottom", fontsize=7.8)
    for idx, bar in enumerate(bars_c):
        h = bar.get_height()
        weight = "bold" if idx in (1, 4) else "normal"
        col = "#dc2626" if idx == 1 else "#1e293b"
        ax_r.text(
            bar.get_x() + bar.get_width() / 2,
            h + 0.012,
            f"{h:.2f}",
            ha="center",
            va="bottom",
            fontsize=7.8,
            fontweight=weight,
            color=col,
        )

    ax_r.annotate(
        "-20pp collapse\n(FAIL correctness)",
        xy=(1 + w / 2, 0.68),
        xytext=(0.72, 0.76),
        fontsize=8.0,
        fontweight="bold",
        color="#dc2626",
        bbox={"boxstyle": "round,pad=0.22", "facecolor": "#fff1f2", "edgecolor": "#fca5a5", "alpha": 0.95},
        arrowprops={"arrowstyle": "->", "color": "#dc2626", "lw": 1.2},
    )
    ax_r.annotate(
        "+2pp mean masks\nslice failure!",
        xy=(4 + w / 2, 0.90),
        xytext=(3.15, 1.03),
        fontsize=8.0,
        fontweight="bold",
        color="#7c3aed",
        arrowprops={"arrowstyle": "->", "color": "#7c3aed", "lw": 1.1},
    )

    ax_r.set_xticks(x)
    ax_r.set_xticklabels(["Center", "West\n(Masked)", "South", "North", "Aggregate\nMean"])
    ax_r.set_ylim(0.45, 1.12)
    ax_r.set_ylabel("Verified Score")
    ax_r.set_title(
        "B. Exact Counterexample CE-CB23-1 (4x MDL Compression)\nHigher Mean (0.90 > 0.88) Rejected Fail-Closed"
    )
    ax_r.legend(loc="lower left", fontsize=7.8)

    fig.suptitle(
        "CB23 Counterexample 1: Improved Compression Masking a Non-Compensatory Domain Regression",
        fontsize=12.5,
        fontweight="bold",
        y=1.01,
    )
    fig.tight_layout()
    return _save_fig_pair(fig, figures_dir, "fig1_compression_masked_regression")


def _plot_fig2_deployment_vs_adaptation_breakeven(
    cex_bundle: dict[str, Any],
    figures_dir: Path,
) -> dict[str, dict[str, Any]]:
    """Fig 2: Low deployment cost offset by expensive adaptation cost (CE-CB23-2)."""
    ce2 = cex_bundle["counterexamples"]["CE-CB23-2"]
    base = ce2["baseline"]
    cand = ce2["candidate"]
    be = compute_adaptation_breakeven(base, cand)
    q_star = float(be["breakeven_queries"])  # 54,000,000

    fig, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(13.2, 5.1), gridspec_kw={"width_ratios": [1.25, 1.0]})

    qs = np.logspace(2, 9, 250)
    c_base = np.array([compute_lifecycle_cost(record=base, query_horizon=int(q))["total_gpu_seconds"] for q in qs])
    c_cand = np.array([compute_lifecycle_cost(record=cand, query_horizon=int(q))["total_gpu_seconds"] for q in qs])

    ax_l.loglog(qs, c_base, color="#0f766e", linewidth=2.4, label="Frozen + Wrapper (0 GPU-h adapt, 0.012 GPU-s/q)")
    ax_l.loglog(qs, c_cand, color="#dc2626", linewidth=2.4, label="Adapted Compact (120 GPU-h adapt, 0.004 GPU-s/q)")

    ax_l.fill_between(
        qs, c_base, c_cand, where=(c_cand > c_base), color="#fee2e2", alpha=0.55, label="Frozen wins total compute"
    )
    ax_l.fill_between(
        qs, c_base, c_cand, where=(c_cand <= c_base), color="#dbeafe", alpha=0.55, label="Adapted wins (Q > 54M)"
    )

    c_star = compute_lifecycle_cost(record=base, query_horizon=int(q_star))["total_gpu_seconds"]
    ax_l.scatter([q_star], [c_star], color="#1d4ed8", s=70, zorder=6)
    ax_l.axvline(q_star, color="#1d4ed8", linestyle="--", linewidth=1.2)
    ax_l.annotate(
        f"Exact Break-Even\nQ* = {int(q_star):,} queries\n({c_star / 3600:.0f} GPU-h)",
        xy=(q_star, c_star),
        xytext=(2.0e6, 3.0e6),
        fontsize=8.3,
        fontweight="bold",
        color="#1d4ed8",
        arrowprops={"arrowstyle": "->", "color": "#1d4ed8", "lw": 1.2},
    )

    c_b_10k = compute_lifecycle_cost(record=base, query_horizon=10_000)["total_gpu_seconds"]
    c_c_10k = compute_lifecycle_cost(record=cand, query_horizon=10_000)["total_gpu_seconds"]
    ax_l.annotate(
        f"At Q=10k: Adapted is\n{c_c_10k / c_b_10k:,.1f}x MORE expensive!",
        xy=(10_000, c_c_10k),
        xytext=(350, 1.4e4),
        fontsize=8.3,
        fontweight="bold",
        color="#b91c1c",
        arrowprops={"arrowstyle": "->", "color": "#b91c1c", "lw": 1.2},
    )

    ax_l.set_title("A. Lifecycle Total Compute C_total(Q) = 3600*C_adapt + Q*c_dep")
    ax_l.set_xlabel("Cumulative Deployment Query Horizon Q (log scale)")
    ax_l.set_ylabel("Total Lifecycle Compute (GPU-seconds, log scale)")
    ax_l.legend(loc="lower right", fontsize=7.8)

    # Panel B: Ratio C_total(adapted) / C_total(frozen) across key horizons & budget slice verdicts
    horizons = [1_000, 10_000, 100_000, 1_000_000, 10_000_000, 54_000_000, 100_000_000, 1_000_000_000]
    labels = ["1k", "10k\n(short)", "100k", "1M", "10M", "54M\n(Q*)", "100M\n(long)", "1B"]
    ratios = [
        compute_lifecycle_cost(record=cand, query_horizon=q)["total_gpu_seconds"]
        / compute_lifecycle_cost(record=base, query_horizon=q)["total_gpu_seconds"]
        for q in horizons
    ]
    colors = ["#dc2626" if r > 1.001 else ("#1d4ed8" if abs(r - 1.0) <= 0.001 else "#0f766e") for r in ratios]
    x = np.arange(len(horizons))
    bars = ax_r.bar(x, ratios, color=colors, alpha=0.88, width=0.62)
    ax_r.set_yscale("log")
    ax_r.axhline(1.0, color="#0f172a", linestyle="--", linewidth=1.2, label="Break-even parity (1.0x)")

    for bar, r in zip(bars, ratios, strict=True):
        txt = f"{r:,.0f}x" if r >= 10 else f"{r:.2f}x"
        ax_r.text(
            bar.get_x() + bar.get_width() / 2,
            r * 1.22,
            txt,
            ha="center",
            va="bottom",
            fontsize=7.6,
            fontweight="bold",
        )

    ax_r.set_xticks(x)
    ax_r.set_xticklabels(labels, fontsize=8.2)
    ax_r.set_ylim(0.15, 3.0e5)
    ax_r.set_xlabel("Deployment Horizon Q (queries)")
    ax_r.set_ylabel("Total Cost Ratio: Adapted / Frozen (log, >1 = Adapted Worse)")
    ax_r.set_title(
        "B. 4D Deploy-Only Illusion vs. 5D Amortized Reality\n(4D: CERTIFIED_DOMINATES | 5D: CANNOT_DOMINATE)"
    )
    ax_r.text(
        0.98,
        0.80,
        (
            "Budget Slices:\n"
            "• zero_adaptation_only -> Frozen ONLY\n"
            "• bounded_adaptation_10gpuh -> Frozen ONLY\n"
            "• short_horizon_q10k -> Frozen wins\n"
            "• long_horizon_q100m -> Adapted wins"
        ),
        transform=ax_r.transAxes,
        va="top",
        ha="right",
        fontsize=7.6,
        bbox={"boxstyle": "round,pad=0.35", "facecolor": "#ffffff", "edgecolor": "#cbd5e1", "alpha": 0.95},
    )
    ax_r.legend(loc="upper right", fontsize=7.8)

    fig.suptitle(
        "CB23 Counterexample 2: 3x Cheaper Deployment Offset by 120 GPU-h Adaptation Cost",
        fontsize=12.5,
        fontweight="bold",
        y=1.01,
    )
    fig.tight_layout()
    return _save_fig_pair(fig, figures_dir, "fig2_deployment_vs_adaptation_breakeven")


def _plot_fig3_resource_budget_sliced_frontiers(
    replay_bundle: dict[str, Any],
    figures_dir: Path,
) -> dict[str, dict[str, Any]]:
    """Fig 3: Interval-aware Pareto frontiers across HBM and Latency budget slices (CB22 Format-Repair Tier)."""
    recs = replay_bundle["tiers"][TIER_CB22_FORMAT_REPAIR]["records"]
    fig, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(13.2, 5.2))

    # Budget slice shading on Panel A (HBM in GiB)
    ax_l.axvspan(0, 4.0, color="#e0f2fe", alpha=0.40, label="Edge <= 4 GiB")
    ax_l.axvspan(4.0, 8.0, color="#dcfce7", alpha=0.35, label="Workstation <= 8 GiB (2x pack)")
    ax_l.axvspan(8.0, 16.0, color="#fef9c3", alpha=0.30, label="Workstation <= 16 GiB")
    ax_l.axvline(4.0, color="#0284c7", linestyle="--", lw=1.0)
    ax_l.axvline(8.0, color="#16a34a", linestyle="--", lw=1.0)

    ax_r.axvspan(0, 4000.0, color="#dcfce7", alpha=0.32, label="Deadline <= 4000 ms")
    ax_r.axvline(4000.0, color="#16a34a", linestyle="--", lw=1.1)

    adm_pts_hbm: list[tuple[float, float]] = []
    adm_pts_lat: list[tuple[float, float]] = []

    pos_l = {
        "NB43-NF4+format_repair": (0.85, 0.95),
        "NB43-NF4": (4.95, 0.72),
        "NB43-BF16+format_repair": (7.35, 0.98),
        "NB43-BF16": (5.20, 0.85),
        "NB43-BF16-FullWS+format_repair": (8.55, 0.65),
        "Basil-1B-Loop4+format_repair": (4.55, 0.42),
        "DG-Aleph-1B-Stage2+format_repair": (3.25, 0.07),
    }
    pos_r = {
        "NB43-BF16-FullWS+format_repair": (420, 0.75),
        "NB43-BF16": (1420, 0.66),
        "NB43-BF16+format_repair": (920, 0.97),
        "NB43-NF4+format_repair": (2980, 0.97),
        "NB43-NF4": (3020, 0.74),
        "Basil-1B-Loop4+format_repair": (850, 0.43),
        "DG-Aleph-1B-Stage2+format_repair": (2050, 0.11),
    }

    for rec in recs:
        cid = rec["candidate_id"]
        q = qualify_non_compensatory(rec)
        adm = q["admissible"]
        u = float(rec["verified_retained_utility"]["point"])
        lo, hi = rec["verified_retained_utility"]["ci_95"]
        yerr = [[max(0.0, u - lo)], [max(0.0, hi - u)]]
        hbm_gib = float(rec["deployment_cost_vector"]["entries"]["peak_hbm_bytes"]["value"]) / float(1024**3)
        lat_ms = float(rec["deployment_cost_vector"]["entries"]["latency_ms_per_item"]["value"])

        color = "#1d4ed8" if (adm and "NF4" in cid) else ("#0f766e" if adm else "#dc2626")
        marker = "s" if adm else "X"
        ms = 9.0 if adm else 8.5

        if adm:
            adm_pts_hbm.append((hbm_gib, u))
            adm_pts_lat.append((lat_ms, u))

        ax_l.errorbar(
            hbm_gib, u, yerr=yerr, fmt=marker, color=color, markersize=ms, capsize=4, elinewidth=1.4, zorder=5
        )
        ax_r.errorbar(lat_ms, u, yerr=yerr, fmt=marker, color=color, markersize=ms, capsize=4, elinewidth=1.4, zorder=5)

        short = cid.replace("+format_repair", "+rep").replace("DG-Aleph-1B-", "DG-")
        tag = "ADMISSIBLE" if adm else f"FAIL({','.join(g[:4] for g in q['failed_hard_gates'][:2])})"
        xl, yl = pos_l.get(cid, (hbm_gib + 0.3, u + 0.02))
        ax_l.annotate(
            f"{short}\n{tag}",
            xy=(hbm_gib, u),
            xytext=(xl, yl),
            fontsize=7.3,
            color=color,
            fontweight="bold" if adm else "normal",
            arrowprops={"arrowstyle": "->", "color": color, "alpha": 0.55, "lw": 0.9},
        )
        xr, yr = pos_r.get(cid, (lat_ms + 150, u + 0.02))
        ax_r.annotate(
            f"{short}\n{tag}",
            xy=(lat_ms, u),
            xytext=(xr, yr),
            fontsize=7.3,
            color=color,
            fontweight="bold" if adm else "normal",
            arrowprops={"arrowstyle": "->", "color": color, "alpha": 0.55, "lw": 0.9},
        )

    # Connect admissible frontier points
    adm_pts_hbm.sort()
    adm_pts_lat.sort()
    ax_l.plot(
        [p[0] for p in adm_pts_hbm],
        [p[1] for p in adm_pts_hbm],
        color="#0f766e",
        linestyle="-",
        lw=1.4,
        alpha=0.65,
        label="Admissible frontier",
    )
    ax_r.plot(
        [p[0] for p in adm_pts_lat],
        [p[1] for p in adm_pts_lat],
        color="#0f766e",
        linestyle="-",
        lw=1.4,
        alpha=0.65,
        label="Admissible frontier",
    )

    ax_l.set_title("A. HBM Budget Slices (CB22 Format-Repair Tier)\nNB43-NF4+rep Wins <=8 GiB; 0 Admissible in <=4 GiB")
    ax_l.set_xlabel("Peak Resident HBM (GiB, lower is better)")
    ax_l.set_ylabel("Verified Retained Utility (95% Root CI)")
    ax_l.set_xlim(0.0, 12.6)
    ax_l.set_ylim(-0.04, 1.08)
    ax_l.legend(loc="lower right", fontsize=7.6)

    ax_r.set_title(
        "B. Latency Budget Slice (CB22 Format-Repair Tier)\n"
        "BF16 & NF4+rep Both Non-Dominated (CIs Overlap, Latency Trade-off)"
    )
    ax_r.set_xlabel("Mean Wall Latency (ms / item, lower is better)")
    ax_r.set_ylabel("Verified Retained Utility (95% Root CI)")
    ax_r.set_xlim(0.0, 4450.0)
    ax_r.set_ylim(-0.04, 1.08)
    ax_r.legend(loc="lower right", fontsize=7.6)

    fig.suptitle(
        "CB23 Interval-Aware Pareto Frontiers Across Resource-Specific Budget Slices (Non-Compensatory Gating)",
        fontsize=12.3,
        fontweight="bold",
        y=1.01,
    )
    fig.tight_layout()
    return _save_fig_pair(fig, figures_dir, "fig3_resource_budget_sliced_frontiers")


def _plot_fig4_unpooled_evidence_tiers(
    replay_bundle: dict[str, Any],
    figures_dir: Path,
) -> dict[str, dict[str, Any]]:
    """Fig 4: Strictly unpooled 10-tier evidence dashboard across CB21, CB22, BLC21, Mech-02, and Mech-03."""
    panels = [
        (
            "Tier 1: CB21 Live RTX5080\n(96 roots, measured GPU)",
            TIER_CB21_LIVE,
            ["NB43-BF16", "NB43-NF4", "NB43-BF16-FullWS", "Basil-1B-Loop4", "DG-Aleph-1B-Stage2"],
        ),
        (
            "Tier 2: CB22 Stagecraft CPU\n(64 roots x 4 reg, measured CPU)",
            TIER_CB22_STAGECRAFT,
            [
                "oracle_exact_ceiling",
                "confidence_weighted_exact",
                "bounded_blc",
                "exact_solver",
                "matched_cost_prose_refinement",
            ],
        ),
        (
            "Tier 3: BLC-21 Handoff v2\n(N1-N3 vs N4 OOD=0.0, 0 MiB GPU)",
            TIER_BLC21_HANDOFF_V2,
            [
                "ORACLE_CTRL_exact",
                "nested_evid_ref_plus_exact",
                "nested_evid_ref_plus_blc_bounded",
                "ungrounded_no_void_evid_exact",
                "unstable_rewrite_sens_exact",
            ],
        ),
        (
            "Tier 4: Mechanism-02 Live NPU & Retro\n(N=24; NPU measured | review SIMULATED)",
            TIER_MECH02_TIER3_LIVE,
            ["selective_mechanism", "governed_mechanism", "fixed_workflow", "fixed_matched_budget"],
        ),
    ]

    fig, axes = plt.subplots(3, 2, figsize=(14.4, 11.4))
    for idx, (title, tier_name, cids) in enumerate(panels):
        ax = axes[idx // 2][idx % 2]
        by_id = {r["candidate_id"]: r for r in replay_bundle["tiers"][tier_name]["records"]}

        # On Panel 4 also show retrospective ablation A2 & A3 clearly separated by dashed divider
        rows: list[tuple[str, dict[str, Any], bool]] = [(cid, by_id[cid], False) for cid in cids if cid in by_id]
        if idx == 3:
            abl = {r["candidate_id"]: r for r in replay_bundle["tiers"][TIER_MECH02_TIER3_ABLATION]["records"]}
            for cid in ("A2_selective_plus_corroboration_counter", "A3_naive_occurrence_counter_control"):
                if cid in abl:
                    rows.append((cid, abl[cid], True))

        y = np.array([0.0, 1.0, 2.0, 3.0, 4.45, 5.45]) if idx == 3 else np.arange(len(rows), dtype=float)
        vals = [float(r["verified_retained_utility"]["point"]) for _, r, _ in rows]
        lo_errs = [
            max(0.0, float(r["verified_retained_utility"]["point"]) - float(r["verified_retained_utility"]["ci_95"][0]))
            for _, r, _ in rows
        ]
        hi_errs = [
            max(0.0, float(r["verified_retained_utility"]["ci_95"][1]) - float(r["verified_retained_utility"]["point"]))
            for _, r, _ in rows
        ]

        bar_colors = []
        annotations = []
        short_names = []
        for cid, rec, is_retro in rows:
            q = qualify_non_compensatory(rec)
            prov = rec["deployment_cost_vector"]["cost_provenance_summary"]
            has_sim = prov["has_simulated"]
            is_oracle = "oracle" in cid.lower()
            if is_oracle:
                bar_colors.append("#475569")
            elif is_retro and q["admissible"]:
                bar_colors.append("#d97706")
            elif q["admissible"]:
                bar_colors.append("#0f766e")
            else:
                bar_colors.append("#dc2626")

            gate_lbl = (
                "RETRO-HOLD"
                if (is_retro and q["admissible"])
                else (
                    "ORACLE-UB"
                    if is_oracle
                    else ("PASS" if q["admissible"] else "FAIL:" + ",".join(g[:4] for g in q["failed_hard_gates"][:2]))
                )
            )
            sim_tag = " [rev:SIM]" if has_sim else ""
            ood = rec["out_of_domain_transfer"]
            ood_tag = f" [N4={ood['ood_score']:.0%}]" if (idx == 2 and ood["ood_score"] is not None) else ""
            annotations.append(f"{rec['verified_retained_utility']['point']:.3f} | {gate_lbl}{ood_tag}{sim_tag}")
            short = (
                cid.replace("nested_evid_ref_plus_", "nref+")
                .replace("matched_cost_prose_refinement", "prose_ref")
                .replace("confidence_weighted_exact", "conf_exact")
                .replace("ungrounded_no_void_evid_exact", "ungrounded")
                .replace("unstable_rewrite_sens_exact", "rew_fragile")
                .replace("A2_selective_plus_corroboration_counter", "A2_corrob (RETRO)")
                .replace("A3_naive_occurrence_counter_control", "A3_naive (RETRO)")
                .replace("fixed_matched_budget", "fixed_matched")
            )
            short_names.append(short)

        ax.barh(y, vals, color=bar_colors, alpha=0.86, height=0.58)
        ax.errorbar(vals, y, xerr=[lo_errs, hi_errs], fmt="none", ecolor="#0f172a", capsize=3.5, elinewidth=1.2)
        for yi, val, hi_e, ann in zip(y, vals, hi_errs, annotations, strict=True):
            if val < 0.68:
                xpos = val + hi_e + 0.025
                tcol = "#0f172a"
            else:
                xpos = 0.025
                tcol = "#ffffff"
            ax.text(xpos, yi, ann, va="center", ha="left", fontsize=7.4, fontweight="bold", color=tcol)

        if idx == 3:
            ax.axhline(3.78, color="#b45309", linestyle="--", lw=1.2)
            ax.text(
                0.02,
                3.68,
                "Below dashed line: Retrospective post-diagnosis ablation (NEVER new confirm)",
                fontsize=7.2,
                color="#92400e",
                fontweight="bold",
                va="bottom",
                bbox={"boxstyle": "round,pad=0.14", "facecolor": "#fffbeb", "edgecolor": "none", "alpha": 0.92},
            )

        ax.set_yticks(y)
        ax.set_yticklabels(short_names, fontsize=8.0)
        ax.invert_yaxis()
        ax.set_xlim(0.0, 1.32)
        ax.set_xticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
        ax.set_xlabel("Verified Utility (95% CI) — Never Pooled Across Panels")
        ax.set_title(title)

    # Row 3 Left & Right: 10th Unpooled Tier — Mechanism-03 Live BLC-21 XDNA2 NPU Factorial (5 arms)
    m3_by_id = {r["candidate_id"]: r for r in replay_bundle["tiers"][TIER_MECH03_LIVE_BLC21]["records"]}
    m3_order = [
        ("fixed_workflow_plus_counter", "fixed+counter*"),
        ("selective_mechanism_plus_counter", "selective+counter"),
        ("fixed_workflow", "fixed_workflow"),
        ("selective_mechanism", "selective_mech"),
        ("counter_alone", "counter_alone"),
    ]
    y_m3 = np.arange(len(m3_order))
    short_m3 = [lbl for _, lbl in m3_order]

    # Panel 5 (Row 3 Left): Verified Play Utility, Joint Lift, N4 OOD & HOLD Gating
    ax_u = axes[2][0]
    u_vals = [float(m3_by_id[cid]["verified_retained_utility"]["point"]) for cid, _ in m3_order]
    u_lo = [
        max(
            0.0,
            float(m3_by_id[cid]["verified_retained_utility"]["point"])
            - float(m3_by_id[cid]["verified_retained_utility"]["ci_95"][0]),
        )
        for cid, _ in m3_order
    ]
    u_hi = [
        max(
            0.0,
            float(m3_by_id[cid]["verified_retained_utility"]["ci_95"][1])
            - float(m3_by_id[cid]["verified_retained_utility"]["point"]),
        )
        for cid, _ in m3_order
    ]
    u_colors = [
        "#2563eb" if cid == "fixed_workflow_plus_counter" else ("#94a3b8" if cid == "counter_alone" else "#dc2626")
        for cid, _ in m3_order
    ]
    ax_u.barh(y_m3, u_vals, color=u_colors, alpha=0.88, height=0.58)
    ax_u.errorbar(u_vals, y_m3, xerr=[u_lo, u_hi], fmt="none", ecolor="#0f172a", capsize=3.5, elinewidth=1.2)
    for yi, (cid, _), val, hi_e in zip(y_m3, m3_order, u_vals, u_hi, strict=True):
        rec = m3_by_id[cid]
        det = rec["non_compensatory_gates"]["correctness"]["details"]
        sym_b = int(rec["deployment_cost_vector"]["entries"]["external_symbolic_code_zstd_bytes"]["value"])
        sym_s = "3,707B" if sym_b > 0 else "0B"
        n4_pct = f"{float(rec['out_of_domain_transfer']['ood_score']):.0%}"
        star = "*" if cid == "fixed_workflow_plus_counter" else ""
        ann = f"{val:.3f} (J={det['joint_count']}) | HOLD{star} [N4={n4_pct}, {sym_s}]"
        ax_u.text(
            val + hi_e + 0.025,
            yi,
            ann,
            va="center",
            ha="left",
            fontsize=7.2,
            fontweight="bold" if cid == "fixed_workflow_plus_counter" else "normal",
            color="#1e3a8a" if cid == "fixed_workflow_plus_counter" else "#0f172a",
        )
    ax_u.set_yticks(y_m3)
    ax_u.set_yticklabels(short_m3, fontsize=8.0)
    ax_u.invert_yaxis()
    ax_u.set_xlim(0.0, 2.02)
    ax_u.set_xticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax_u.set_xlabel("Play Utility (95% CI, N=16 Quads / 64 Plays) — *Sole Exploratory Frontier")
    ax_u.set_title(
        "Tier 5 (10th): Mechanism-03 Live BLC-21 NPU Factorial\n(0/5 Admissible=HOLD | N4=100% NPU | rev:SIM)"
    )

    # Panel 6 (Row 3 Right): Mechanism-03 Measured XDNA2 NPU Wall Latency & Symbolic Billing
    ax_lat = axes[2][1]
    lat_s = [
        float(m3_by_id[cid]["deployment_cost_vector"]["entries"]["latency_ms_per_item"]["value"]) / 1000.0
        for cid, _ in m3_order
    ]
    lat_colors = [
        "#2563eb"
        if cid == "fixed_workflow_plus_counter"
        else ("#64748b" if cid == "fixed_workflow" else ("#94a3b8" if cid == "counter_alone" else "#dc2626"))
        for cid, _ in m3_order
    ]
    ax_lat.barh(y_m3, lat_s, color=lat_colors, alpha=0.88, height=0.58)
    for yi, (cid, _), ls in zip(y_m3, m3_order, lat_s, strict=True):
        rec = m3_by_id[cid]
        det = rec["non_compensatory_gates"]["correctness"]["details"]
        tok = float(det["mean_tokens_per_quad_measured"])
        sym_b = int(rec["deployment_cost_vector"]["entries"]["external_symbolic_code_zstd_bytes"]["value"])
        if cid == "fixed_workflow_plus_counter":
            delta_p = det["fixed_plus_counter_vs_fixed_npu_latency_delta_pct"]
            lbl = f"{ls:.2f}s ({delta_p:+.1f}% vs fixed, {tok:,.0f} tok) [{sym_b:,}B]"
        elif cid == "selective_mechanism_plus_counter":
            delta_p = det["selective_plus_counter_vs_selective_npu_latency_delta_pct"]
            ratio = det["selective_plus_counter_over_fixed_plus_counter_latency_ratio"]
            lbl = f"{ls:.2f}s ({delta_p:+.1f}%, {ratio:.2f}x fix+c, 0 coord) [{sym_b:,}B]"
        elif cid == "counter_alone":
            lbl = f"0.00s (CPU-only, 0 tok) [{sym_b:,}B zstd-19]"
        else:
            lbl = f"{ls:.2f}s ({tok:,.0f} tok) [0B]"
        ax_lat.text(
            ls + 2.2,
            yi,
            lbl,
            va="center",
            ha="left",
            fontsize=7.3,
            fontweight=(
                "bold" if cid in ("fixed_workflow_plus_counter", "selective_mechanism_plus_counter") else "normal"
            ),
            color="#1e293b",
        )
    ax_lat.set_yticks(y_m3)
    ax_lat.set_yticklabels(short_m3, fontsize=8.0)
    ax_lat.invert_yaxis()
    ax_lat.set_xlim(0.0, 198.0)
    ax_lat.set_xticks([0, 25, 50, 75, 100, 125])
    ax_lat.set_xlabel("Measured Live XDNA2 NPU Wall Latency (s / 4-play quad, lower is better)")
    ax_lat.set_title(
        "Tier 5 Cost-Latency Decomposition: Live XDNA2 NPU\n"
        "(0 MiB GPU VRAM | 3,707 B zstd-19 Counter | 0.000 Net Coord Lift)"
    )

    fig.suptitle(
        "CB23 Strictly Unpooled Evidence Tiers "
        "(10 Tiers: CB21, CB22, BLC-21, Mech-02, Mech-03) — Zero Cross-Tier Aggregation",
        fontsize=12.4,
        fontweight="bold",
        y=0.995,
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.98))
    return _save_fig_pair(fig, figures_dir, "fig4_unpooled_evidence_tiers_matrix")


def run_cb23_economics(repo_root: Path | None = None) -> dict[str, Any]:
    """Run full CB23 validation, unpooled replay, budget slicing, counterexamples, and plots."""
    root = resolve_repo_root() if repo_root is None else Path(repo_root)
    study_dir = root / "research" / "cb23_multidimensional_compactification_economics"
    receipts_dir = study_dir / "receipts"
    figures_dir = study_dir / "figures"
    manifests_dir = study_dir / "manifests"

    replay_bundle = replay_all_frozen_tiers(root)
    cex_bundle = build_cb23_counterexamples()

    # 1. Enforce Draft 2020-12 schema validation on EVERY record (zero bypass)
    all_records: list[dict[str, Any]] = []
    for tname in FROZEN_REPLAY_TIERS:
        all_records.extend(replay_bundle["tiers"][tname]["records"])
    all_records.extend(cex_bundle["all_records"])

    total_schema_errors = 0
    for rec in all_records:
        errs = validate_cb23_record(rec)
        if errs:
            total_schema_errors += len(errs)
            raise ValueError(f"CB23 Draft 2020-12 validation failed on {rec['record_id']}: {errs}")

    # 2. Verify cross-tier pooling is strictly blocked by cb23_math
    cross_tier_blocked = False
    try:
        compute_interval_pareto_frontier(
            [
                replay_bundle["tiers"][TIER_CB21_LIVE]["records"][0],
                replay_bundle["tiers"][TIER_BLC21_HANDOFF_V2]["records"][0],
            ]
        )
    except ValueError:
        cross_tier_blocked = True
    if not cross_tier_blocked:
        raise RuntimeError("Cross-tier Pareto pooling guard did not raise ValueError!")

    # 3. Per-tier non-compensatory qualification, provenance audit, Pareto frontier & budget slices
    tier_results: dict[str, Any] = {}
    slice_results_by_tier: dict[str, Any] = {}

    for tname in FROZEN_REPLAY_TIERS:
        tdata = replay_bundle["tiers"][tname]
        recs = tdata["records"]
        objectives = TIER_OBJECTIVES[tname]

        qual_map: dict[str, Any] = {}
        prov_map: dict[str, Any] = {}
        for rec in recs:
            cid = rec["candidate_id"]
            qual_map[cid] = qualify_non_compensatory(rec)
            prov_map[cid] = audit_cost_provenance_integrity(rec)

        frontier = compute_interval_pareto_frontier(recs, objectives=objectives, enforce_cost_provenance=True)
        budget_slices = evaluate_resource_budget_slices(
            recs,
            slices=DEFAULT_RESOURCE_BUDGET_SLICES,
            enforce_cost_provenance=True,
        )

        # Compact per-tier summary preserving zero retroactive confirmation claims
        admissible_ids = [cid for cid, q in qual_map.items() if q["admissible"]]
        inadmissible_ids = [cid for cid, q in qual_map.items() if not q["admissible"]]
        tier_results[tname] = {
            "evidence_tier": tname,
            "epistemic_scope": tdata["epistemic_scope"],
            "n_records": len(recs),
            "objectives_evaluated": list(objectives),
            "all_retrospective_replay": all(r["epistemic_custody"]["is_retrospective_replay"] for r in recs),
            "any_claims_new_confirmation": any(r["epistemic_custody"]["claims_new_confirmation"] for r in recs),
            "all_historical_verdicts_preserved": all(
                r["epistemic_custody"]["historical_verdict_preserved"] for r in recs
            ),
            "admissible_candidate_ids": admissible_ids,
            "inadmissible_candidate_ids": inadmissible_ids,
            "strictly_certified_frontier": frontier["strictly_certified_frontier"],
            "plausible_nondominated_frontier": frontier["plausible_nondominated_frontier"],
            "point_nondominated_frontier": frontier["point_nondominated_frontier"],
            "unresolved_pairs": frontier["unresolved_pairs"],
            "qualifications": qual_map,
            "cost_provenance_audits": prov_map,
            "frontier": frontier,
        }
        slice_results_by_tier[tname] = budget_slices

    # 4. Counterexamples & Exact Rational Proofs
    ce1 = cex_bundle["counterexamples"]["CE-CB23-1"]
    ce2 = cex_bundle["counterexamples"]["CE-CB23-2"]
    ce3 = cex_bundle["counterexamples"]["CE-CB23-3"]
    ce4 = cex_bundle["counterexamples"]["CE-CB23-4"]

    ce2_deploy_only_cmp = compare_candidates_interval_pareto(
        ce2["candidate"],
        ce2["baseline"],
        objectives=(
            "verified_retained_utility",
            "semantic_fidelity",
            "deployment_cost_vector.peak_hbm_bytes",
            "deployment_cost_vector.per_query_compute_gpu_sec",
        ),
    )
    ce2_deploy_only_cost_cmp = compare_candidates_interval_pareto(
        ce2["candidate"],
        ce2["baseline"],
        objectives=(
            "deployment_cost_vector.persistent_mdl_bytes",
            "deployment_cost_vector.peak_hbm_bytes",
            "deployment_cost_vector.per_query_compute_gpu_sec",
        ),
    )
    ce2_full_5d_cmp = compare_candidates_interval_pareto(
        ce2["candidate"],
        ce2["baseline"],
        objectives=(
            "verified_retained_utility",
            "semantic_fidelity",
            "deployment_cost_vector.peak_hbm_bytes",
            "deployment_cost_vector.per_query_compute_gpu_sec",
            "adaptation_cost_vector.adaptation_gpu_hours",
        ),
    )
    ce2_breakeven = compute_adaptation_breakeven(ce2["baseline"], ce2["candidate"])
    ce2_lifecycle_curve = [
        {
            "query_horizon": q,
            "frozen_total_gpu_sec": round(
                compute_lifecycle_cost(record=ce2["baseline"], query_horizon=q)["total_gpu_seconds"], 6
            ),
            "adapted_total_gpu_sec": round(
                compute_lifecycle_cost(record=ce2["candidate"], query_horizon=q)["total_gpu_seconds"], 6
            ),
            "ratio_adapted_over_frozen": round(
                compute_lifecycle_cost(record=ce2["candidate"], query_horizon=q)["total_gpu_seconds"]
                / compute_lifecycle_cost(record=ce2["baseline"], query_horizon=q)["total_gpu_seconds"],
                6,
            ),
        }
        for q in LIFECYCLE_HORIZONS
    ]
    ce2_slices = evaluate_resource_budget_slices(ce2["records"])

    ce3_provenance_cmp = compare_candidates_interval_pareto(
        ce3["candidate"],
        ce3["baseline"],
        objectives=("verified_retained_utility", "deployment_cost_vector.human_review_time_s"),
        enforce_cost_provenance=True,
    )

    exact_witnesses = {
        "non_compensatory_impossibility": exact_non_compensatory_impossibility_witness(),
        "compression_masked_regression": exact_compression_masked_regression_witness(),
        "deployment_vs_adaptation": exact_deployment_vs_adaptation_witness(),
    }

    # 5. Persist canonical receipts
    unpooled_receipt = {
        "schema_version": SCHEMA_VERSION_CB23,
        "study_id": "CB23-MULTIDIMENSIONAL-ECONOMICS",
        "execution_mode": "CPU_ONLY_DETERMINISTIC_REPLAY",
        "gpu_workloads_launched": 0,
        "paid_api_calls": 0,
        "new_training_steps": 0,
        "pooling_prohibited": True,
        "pooled_aggregate_computed": False,
        "cross_tier_pooling_guard_verified": cross_tier_blocked,
        "sealed_reserves_untouched": replay_bundle["sealed_reserves_untouched"],
        "jsonschema_validation_enforced": True,
        "total_records_validated": len(all_records),
        "total_schema_errors": total_schema_errors,
        "foundation_pins": FOUNDATION_PINS,
        "source_digests": replay_bundle["source_digests"],
        "tiers": tier_results,
    }
    unpooled_receipt = _json_safe(unpooled_receipt)
    unpooled_receipt["canonical_payload_sha256"] = canonical_cb23_sha256(unpooled_receipt)

    counterexamples_receipt = _json_safe(
        {
            "schema_version": SCHEMA_VERSION_CB23,
            "study_id": "CB23-COUNTEREXAMPLES-AND-WITNESSES",
            "counterexample_bundle_sha256": canonical_cb23_sha256(cex_bundle),
            "ce1_compression_masked_regression": {
                "baseline_qualification": qualify_non_compensatory(ce1["baseline"]),
                "candidate_qualification": qualify_non_compensatory(ce1["candidate"]),
                "pairwise_pareto": compare_candidates_interval_pareto(ce1["candidate"], ce1["baseline"]),
                "empirical_witness": ce1["empirical_witness"],
            },
            "ce2_deployment_vs_adaptation": {
                "baseline_qualification": qualify_non_compensatory(ce2["baseline"]),
                "candidate_qualification": qualify_non_compensatory(ce2["candidate"]),
                "deployment_cost_only_comparison": ce2_deploy_only_cost_cmp,
                "deployment_plus_utility_comparison": ce2_deploy_only_cmp,
                "full_5d_comparison": ce2_full_5d_cmp,
                "breakeven": ce2_breakeven,
                "lifecycle_curve": ce2_lifecycle_curve,
                "budget_slices": {
                    k: {
                        "admissible_candidates": v["admissible_candidates"],
                        "strictly_certified_winners": v["strictly_certified_winners"],
                        "plausible_nondominated_winners": v["plausible_nondominated_winners"],
                        "excluded_by_budget": v["excluded_by_budget"],
                    }
                    for k, v in ce2_slices["slices"].items()
                },
            },
            "ce3_simulated_vs_measured_cost": {
                "provenance_comparison": ce3_provenance_cmp,
                "baseline_audit": audit_cost_provenance_integrity(ce3["baseline"]),
                "candidate_audit": audit_cost_provenance_integrity(ce3["candidate"]),
            },
            "ce4_hard_gate_exclusion": {r["candidate_id"]: qualify_non_compensatory(r) for r in ce4["records"]},
            "exact_rational_witnesses": exact_witnesses,
        }
    )
    counterexamples_receipt["canonical_payload_sha256"] = canonical_cb23_sha256(counterexamples_receipt)

    slices_receipt = _json_safe(
        {
            "schema_version": SCHEMA_VERSION_CB23,
            "study_id": "CB23-RESOURCE-BUDGET-SLICES",
            "pooling_prohibited": True,
            "slice_definitions": {
                k: {
                    "slice_id": v["slice_id"],
                    "description": v["description"],
                    "predicate_kind": v["predicate_kind"],
                    "objectives": list(v["objectives"]),
                }
                for k, v in DEFAULT_RESOURCE_BUDGET_SLICES.items()
            },
            "by_tier": slice_results_by_tier,
        }
    )
    slices_receipt["canonical_payload_sha256"] = canonical_cb23_sha256(slices_receipt)

    unpooled_sha = _write_json(receipts_dir / "cb23_unpooled_replay_qualification.json", unpooled_receipt)
    cex_sha = _write_json(receipts_dir / "cb23_counterexamples_and_witnesses.json", counterexamples_receipt)
    slices_sha = _write_json(receipts_dir / "cb23_resource_budget_slices.json", slices_receipt)

    # 6. Generate 4 deterministic frontier visualizations (PNG + SVG)
    _configure_matplotlib()
    figures_meta = {
        "fig1_compression_masked_regression": _plot_fig1_compression_masked_regression(
            replay_bundle, cex_bundle, figures_dir
        ),
        "fig2_deployment_vs_adaptation_breakeven": _plot_fig2_deployment_vs_adaptation_breakeven(
            cex_bundle, figures_dir
        ),
        "fig3_resource_budget_sliced_frontiers": _plot_fig3_resource_budget_sliced_frontiers(
            replay_bundle, figures_dir
        ),
        "fig4_unpooled_evidence_tiers_matrix": _plot_fig4_unpooled_evidence_tiers(replay_bundle, figures_dir),
    }

    # 7. Write canonical manifest
    schema_path = (
        root
        / "environments"
        / "compactification_bench"
        / "compactification_bench"
        / "schemas"
        / "cb23_compactification_economics.v1.schema.json"
    )
    manifest = {
        "schema_version": "cb23.manifest.v1",
        "study_id": "CB23-MULTIDIMENSIONAL-ECONOMICS",
        "foundation_pins": FOUNDATION_PINS,
        "epistemic_policy": {
            "pooling_prohibited": True,
            "pooled_aggregate_computed": False,
            "retroactive_rescoring_as_new_confirmation_prohibited": True,
            "sealed_reserves_untouched": True,
            "gpu_workloads_launched": 0,
            "paid_api_calls": 0,
            "new_training_steps": 0,
        },
        "schema_artifact": {
            "path": (
                "environments/compactification_bench/compactification_bench/"
                "schemas/cb23_compactification_economics.v1.schema.json"
            ),
            "sha256": _file_sha256(schema_path),
        },
        "pinned_external_inputs": dict(PINNED_INPUT_SHA256),
        "receipts": {
            "cb23_unpooled_replay_qualification.json": {
                "path": (
                    "research/cb23_multidimensional_compactification_economics/"
                    "receipts/cb23_unpooled_replay_qualification.json"
                ),
                "sha256": unpooled_sha,
                "canonical_payload_sha256": unpooled_receipt["canonical_payload_sha256"],
            },
            "cb23_counterexamples_and_witnesses.json": {
                "path": (
                    "research/cb23_multidimensional_compactification_economics/"
                    "receipts/cb23_counterexamples_and_witnesses.json"
                ),
                "sha256": cex_sha,
                "canonical_payload_sha256": counterexamples_receipt["canonical_payload_sha256"],
            },
            "cb23_resource_budget_slices.json": {
                "path": (
                    "research/cb23_multidimensional_compactification_economics/"
                    "receipts/cb23_resource_budget_slices.json"
                ),
                "sha256": slices_sha,
                "canonical_payload_sha256": slices_receipt["canonical_payload_sha256"],
            },
        },
        "figures": figures_meta,
        "summary_counts": {
            "frozen_replay_tiers": len(FROZEN_REPLAY_TIERS),
            "frozen_replay_records": sum(len(replay_bundle["tiers"][t]["records"]) for t in FROZEN_REPLAY_TIERS),
            "counterexample_records": len(cex_bundle["all_records"]),
            "total_validated_records": len(all_records),
            "schema_errors": total_schema_errors,
            "resource_budget_slices": len(DEFAULT_RESOURCE_BUDGET_SLICES),
            "exact_rational_witnesses_verified": sum(1 for w in exact_witnesses.values() if w.get("verified") is True),
        },
    }
    manifest["manifest_sha256"] = canonical_cb23_sha256(manifest)
    _write_json(manifests_dir / "cb23_manifest.json", manifest)

    # Sanity check: ensure no NaN/Inf leaked
    if not math.isfinite(float(ce2_breakeven["breakeven_queries"])):
        raise RuntimeError("Unexpected non-finite CE-CB23-2 breakeven")
    return manifest


if __name__ == "__main__":
    result = run_cb23_economics()
    print(json.dumps(result["summary_counts"], indent=2, sort_keys=True))
    print("manifest_sha256:", result["manifest_sha256"])
