"""CB25-CYBORG End-to-End Verified Code-Replacement Frontier Runner & Visualizer.

Executes strictly CPU-only deterministic validation across all 3 separated evidence tiers,
runs the 9-arm finite neural circuit replacement benchmark, verifies NK-GDL-01 geometry-vs-
semantics soundness and exact rational witnesses, builds the 4-rung model-ladder inventory
and preregistered Basil-1B native replacement pilot manifest, and renders 4 deterministic
PNG + SVG frontier visualizations.

Zero GPU workloads, zero paid API calls, zero new external training, zero cross-tier pooling.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from compactification_bench.cb25_fixtures import run_cb25_cpu_benchmark
from compactification_bench.cb25_frontier import (
    PINNED_CB25_INPUT_SHA256,
    build_basil_native_pilot_manifest,
    build_model_ladder_inventory,
    evaluate_cb25_replacement_frontier,
    exact_activation_mirage_witness,
    resolve_cb25_repo_root,
)
from compactification_bench.cb25_schema import (
    CB25_EVIDENCE_TIERS,
    SCHEMA_VERSION_CB25,
    canonical_cb25_sha256,
    validate_cb25_record,
)

FOUNDATION_PINS: dict[str, dict[str, str]] = {
    "cb23": {
        "repo": "MoralityLabAI/Compactification-Theory",
        "commit": "3b2fd6208ffb8f6544c45853134034e0b45ffcc0",
        "path": "research/cb23_multidimensional_compactification_economics/REPORT.md",
    },
    "nk_gdl_01": {
        "repo": "MoralityLabAI/BPD",
        "commit": "f39f184cbb54cb77f74df74ab194dffe2a032f67",
        "path": "research/nk-gdl-01/VERDICT.md",
    },
    "bpd_cyborg_scale_conf_01": {
        "repo": "MoralityLabAI/BPD",
        "commit": "1609386fdd5fa607957306858a5eb8247603437b",
        "path": "research/bpd-cyborg-scale-conf-01/RESULTS.md",
    },
    "basil_tiny_modules": {
        "repo": "MoralityLabAI/Compactification-Theory",
        "commit": "b33865ff5b3cf1f898cb6f0e79c108472a025620",
        "path": "environments/compactification_bench/experiments/basil_tiny_modules/REPORT.md",
    },
    "mechanism_03": {
        "repo": "MoralityLabAI/EvalMath",
        "commit": "04005a4cdcf4b4fd7141b83dd42ffff03e76e64c",
        "path": "docs/compactrsi_mechanism_03.md",
    },
    "ivanitskiy_cyborg_lm": {
        "repo": "external_reference",
        "commit": "web_2026_reference",
        "path": "https://miv.name/research/",
    },
}


def _file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_json(path: Path, payload: dict[str, Any]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=True) + "\n"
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
            "svg.hashsalt": "cb25_cyborg_replacement_frontier_v1",
            "figure.facecolor": "#ffffff",
            "axes.facecolor": "#f8fafc",
        }
    )


def _save_fig_pair(fig: plt.Figure, out_dir: Path, stem: str) -> dict[str, dict[str, Any]]:
    out_dir.mkdir(parents=True, exist_ok=True)
    png_path = out_dir / f"{stem}.png"
    svg_path = out_dir / f"{stem}.svg"
    fig.savefig(png_path, dpi=180, bbox_inches="tight", metadata={"Software": "CB25-CYBORG"})
    fig.savefig(svg_path, bbox_inches="tight", metadata={"Date": None, "Creator": "CB25-CYBORG"})
    plt.close(fig)
    return {
        "png": {"file": png_path.name, "bytes": png_path.stat().st_size, "sha256": _file_sha256(png_path)},
        "svg": {"file": svg_path.name, "bytes": svg_path.stat().st_size, "sha256": _file_sha256(svg_path)},
    }


def _plot_fig1_incremental_replacement(
    bench: dict[str, Any],
    figures_dir: Path,
) -> dict[str, dict[str, Any]]:
    """Fig 1: Incremental surgical replacement frontier (0% -> 33% -> 67% -> 100%) vs MDL & Utility."""
    t3 = {r["candidate_id"]: r for r in bench["records_by_tier"]["TIER3_ISOLATED_NATIVE_REPLACEMENT"]}
    ladder_ids = [
        "tier3_stock_intact_anchor",
        "tier3_cyborg_stage1_replaced",
        "tier3_cyborg_stages12_replaced",
        "tier3_cyborg_all3_stages_replaced",
        "tier3_exact_symbolic_ceiling",
    ]
    labels = [
        "Stock\n(0%)",
        "Cyborg S1\n(33%)",
        "Cyborg S1-2\n(67%)",
        "Cyborg All3\n(100%+IO)",
        "Exact Code\n(100% pure)",
    ]
    x_rep = [t3[cid]["replaced_learned_computation"]["replaced_active_flops_fraction"] * 100.0 for cid in ladder_ids]
    u_vals = [t3[cid]["retained_verified_utility"]["point"] for cid in ladder_ids]
    mdl_kb = [t3[cid]["artifact_byte_ledger"]["total_mdl_bytes"] / 1024.0 for cid in ladder_ids]
    rem_kb = [t3[cid]["artifact_byte_ledger"]["remaining_weight_bytes"] / 1024.0 for cid in ladder_ids]

    sham = t3["tier3_sham_excised_corrupted_code"]
    sham_x = sham["replaced_learned_computation"]["replaced_active_flops_fraction"] * 100.0
    sham_u = sham["retained_verified_utility"]["point"]

    fig, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(13.2, 5.1))

    # Panel A: Replaced % vs Verified Utility
    ax_l.plot(x_rep[:4], u_vals[:4], "-o", color="#0f766e", lw=2.3, markersize=8.5, label="Verified native replacement")
    ax_l.scatter([x_rep[4]], [u_vals[4]], color="#1d4ed8", marker="*", s=180, zorder=6, label="Exact symbolic ceiling")
    ax_l.scatter([sham_x], [sham_u], color="#dc2626", marker="X", s=120, zorder=6, label="Sham excised (REJECTED)")

    ax_l.axhspan(0.95, 1.03, color="#dcfce7", alpha=0.45, label="CB23 delta_max=5pp admissible band")
    ax_l.axhline(0.95, color="#16a34a", linestyle=":", lw=1.1)

    ax_l.annotate(
        "Stock Intact (0%)\nU=1.000, Aud=0.00",
        xy=(0.0, 1.0),
        xytext=(5.0, 0.80),
        fontsize=7.8,
        color="#0f766e",
        arrowprops={"arrowstyle": "->", "color": "#0f766e", "lw": 1.0},
    )
    ax_l.annotate(
        "33% -> 67% -> 100% Excised\nU=1.000, Flip=1.00, 0 Priv Leaks",
        xy=(66.7, 1.0),
        xytext=(34.0, 0.72),
        fontsize=8.0,
        fontweight="bold",
        color="#0f766e",
        bbox={"boxstyle": "round,pad=0.25", "facecolor": "#f0fdfa", "edgecolor": "#5eead4"},
        arrowprops={"arrowstyle": "->", "color": "#0f766e", "lw": 1.1},
    )
    ax_l.annotate(
        f"Sham Excised (67%)\nU={sham_u:.3f}, Flip=0.00\nFAIL: corr/auth/prov/priv",
        xy=(sham_x, sham_u),
        xytext=(24.0, 0.28),
        fontsize=8.0,
        fontweight="bold",
        color="#dc2626",
        bbox={"boxstyle": "round,pad=0.25", "facecolor": "#fff1f2", "edgecolor": "#fca5a5"},
        arrowprops={"arrowstyle": "->", "color": "#dc2626", "lw": 1.2},
    )

    ax_l.set_title(
        "A. Retained Verified Utility Across Surgical Excision Ladder\n"
        "(48 Independent Roots / 192 Paired+Rewrite Cases)"
    )
    ax_l.set_xlabel("Replaced Learned Computation (% Active Neural FLOPs Excised)")
    ax_l.set_ylabel("Retained Verified Task Utility (3 Benign Domains)")
    ax_l.set_xlim(-6.0, 108.0)
    ax_l.set_ylim(-0.04, 1.10)
    ax_l.legend(loc="lower left", fontsize=7.6)

    # Panel B: Log-scale Total MDL vs Remaining Weight Bytes across replacement rungs
    idx = np.arange(len(ladder_ids))
    w = 0.36
    bars_mdl = ax_r.bar(idx - w / 2, mdl_kb, w, color="#2563eb", alpha=0.88, label="Total MDL (weights+code+I/O)")
    rem_plot = [max(v, 0.05) for v in rem_kb]
    bars_rem = ax_r.bar(idx + w / 2, rem_plot, w, color="#0f766e", alpha=0.82, label="Remaining Neural Weights")
    ax_r.set_yscale("log")
    ax_r.set_ylim(0.03, 7500.0)

    for i, (b, val) in enumerate(zip(bars_mdl, mdl_kb, strict=True)):
        txt = f"{val:.1f} KB" if val >= 1.0 else f"{int(val * 1024)} B"
        y_pos = val * 2.15 if i < 3 else val * 1.25
        ax_r.text(
            b.get_x() + b.get_width() / 2,
            y_pos,
            txt,
            ha="center",
            va="bottom",
            fontsize=7.5,
            fontweight="bold",
            color="#1e3a8a",
        )
    for b, raw_v, plot_v in zip(bars_rem, rem_kb, rem_plot, strict=True):
        txt = f"{raw_v:.0f} KB" if raw_v > 0 else "0 B"
        ax_r.text(
            b.get_x() + b.get_width() / 2 + 0.04,
            plot_v * 1.12,
            txt,
            ha="center",
            va="bottom",
            fontsize=7.5,
            fontweight="bold",
            color="#065f46",
        )

    ax_r.set_xticks(idx)
    ax_r.set_xticklabels(labels, fontsize=8.0)
    ax_r.set_ylabel("Artifact Size (KiB, log scale)")
    ax_r.set_title(
        "B. Physical Weight Excision & Net MDL Compression\n"
        "(800.4 KB -> 21.6 KB Cyborg-100% [37x] -> 261 B Pure [3,140x])"
    )
    ax_r.legend(loc="upper right", fontsize=7.8)

    fig.suptitle(
        "CB25-CYBORG Incremental Native Code-Replacement Frontier (Tier 3 Isolated Excision)",
        fontsize=12.4,
        fontweight="bold",
        y=1.01,
    )
    fig.tight_layout()
    return _save_fig_pair(fig, figures_dir, "fig1_incremental_replacement_frontier")


def _plot_fig2_three_tiers_and_double_dissociation(
    bench: dict[str, Any],
    figures_dir: Path,
) -> dict[str, dict[str, Any]]:
    """Fig 2: Strict 3-tier separation + NK-GDL-01 double dissociation (CKA vs Verified Utility)."""
    fig, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(13.4, 5.2), gridspec_kw={"width_ratios": [1.12, 1.0]})

    # Panel A: Strictly separated 3-tier bar chart showing replaced % and verdict
    all_recs = bench["all_records"]
    short_map = {
        "tier1_stock_plus_external_sidecar": "T1: External Sidecar",
        "tier2_observed_probe_correspondence": "T2: Read-Only Probe",
        "tier2_sham_activation_match_fail_task": "T2: Activation Mirage",
        "tier3_stock_intact_anchor": "T3: Stock Anchor",
        "tier3_cyborg_stage1_replaced": "T3: Cyborg S1 (33%)",
        "tier3_cyborg_stages12_replaced": "T3: Cyborg S1-2 (67%)",
        "tier3_cyborg_all3_stages_replaced": "T3: Cyborg All3 (100%)",
        "tier3_sham_excised_corrupted_code": "T3: Sham Excised (67%)",
        "tier3_exact_symbolic_ceiling": "T3: Exact Ceiling",
    }
    y = np.arange(len(all_recs))
    rep_pcts = [r["replaced_learned_computation"]["replaced_active_flops_fraction"] * 100.0 for r in all_recs]
    colors = []
    tags = []
    for r in all_recs:
        v = r["nk_gdl_three_layer_audit"]["decompilation_verdict"]
        if v == "VERIFIED_NATIVE_DECOMPILATION":
            colors.append("#0f766e")
            tags.append("VERIFIED DECOMP")
        elif v == "REFERENCE_EXACT_CEILING":
            colors.append("#2563eb")
            tags.append("EXACT CEILING (N4=Abst)")
        elif v == "REFERENCE_STOCK_ANCHOR":
            colors.append("#64748b")
            tags.append("STOCK ANCHOR")
        elif "HOLD_" in v:
            colors.append("#d97706")
            tags.append("HOLD (0% replaced)")
        else:
            colors.append("#dc2626")
            tags.append("REJECTED (FAIL)")

    ax_l.barh(y, rep_pcts, color=colors, alpha=0.86, height=0.62)
    for yi, pct, tag in zip(y, rep_pcts, tags, strict=True):
        xpos = pct + 2.5 if pct < 60.0 else 3.0
        col = "#0f172a" if pct < 60.0 else "#ffffff"
        ax_l.text(xpos, yi, f"{pct:.0f}% | {tag}", va="center", ha="left", fontsize=7.6, fontweight="bold", color=col)

    ax_l.axhline(0.5, color="#475569", linestyle="--", lw=1.0)
    ax_l.axhline(2.5, color="#475569", linestyle="--", lw=1.0)
    ax_l.set_yticks(y)
    ax_l.set_yticklabels([short_map[r["candidate_id"]] for r in all_recs], fontsize=8.0)
    ax_l.invert_yaxis()
    ax_l.set_xlim(0.0, 118.0)
    ax_l.set_xlabel("Verified Physically Excised Learned Computation (%)")
    ax_l.set_title("A. Three Non-Poolable Evidence Tiers\n(Only Tier 3 Excised+Verified Arms Clear Decompilation)")

    # Panel B: NK-GDL-01 Double Dissociation Scatter (Ambient CKA vs Layer 3 Verified Utility)
    pts = [
        (
            "T2 Activation Mirage\n(CKA=0.988, U=0.000)\nREJECTED!",
            "tier2_sham_activation_match_fail_task",
            "#dc2626",
            "X",
            (0.50, 0.14),
        ),
        (
            "T2 Read-Only Probe\n(CKA=1.000, 0% excised)\nHOLD",
            "tier2_observed_probe_correspondence",
            "#d97706",
            "D",
            (0.50, 0.78),
        ),
        (
            "T3 Cyborg S1 (33%)\n(CKA=0.141, U=1.000)\nVERIFIED",
            "tier3_cyborg_stage1_replaced",
            "#0f766e",
            "s",
            (0.20, 0.80),
        ),
        (
            "T3 Cyborg S1-2 / All3\n(CKA=0.069, U=1.000)\nVERIFIED (drops 56D noise)",
            "tier3_cyborg_stages12_replaced",
            "#1d4ed8",
            "o",
            (0.14, 0.52),
        ),
        (
            "T3 Sham Excised\n(CKA=0.134, U=0.469)\nREJECTED",
            "tier3_sham_excised_corrupted_code",
            "#991b1b",
            "P",
            (0.22, 0.30),
        ),
    ]
    by_id = {r["candidate_id"]: r for r in all_recs}
    for label, cid, col, marker, txt_xy in pts:
        r = by_id[cid]
        cka = float(r["nk_gdl_three_layer_audit"]["layer2_activation_correspondence"]["cka_similarity"])
        u = float(r["retained_verified_utility"]["point"])
        ax_r.scatter([cka], [u], color=col, marker=marker, s=115, zorder=5)
        ax_r.annotate(
            label,
            xy=(cka, u),
            xytext=txt_xy,
            fontsize=7.6,
            fontweight="bold",
            color=col,
            arrowprops={"arrowstyle": "->", "color": col, "lw": 1.1},
        )

    ax_r.axvline(0.90, color="#dc2626", linestyle=":", lw=1.1)
    ax_r.axhline(0.85, color="#16a34a", linestyle=":", lw=1.1)
    ax_r.fill_between(
        [0.90, 1.06], -0.05, 0.85, color="#fee2e2", alpha=0.35, label="Mirage Zone (high CKA, fails task)"
    )
    ax_r.fill_between([-0.04, 1.06], 0.85, 1.08, color="#dcfce7", alpha=0.28, label="Layer 3 Verified Semantics Zone")
    ax_r.set_xlim(-0.04, 1.06)
    ax_r.set_ylim(-0.06, 1.08)
    ax_r.set_xlabel("Ambient Hidden-State Linear CKA vs. Intact Stock (64D)")
    ax_r.set_ylabel("Layer 3 Verified Task Utility (192 Paired+Rewrite Cases)")
    ax_r.set_title("B. NK-GDL-01 Double Dissociation\n(High Activation Match Is Neither Sufficient Nor Necessary)")
    ax_r.legend(loc="lower left", fontsize=7.5)

    fig.suptitle(
        "CB25-CYBORG Tier Separation & NK-GDL-01 Geometry-vs-Semantics Double Dissociation",
        fontsize=12.4,
        fontweight="bold",
        y=1.01,
    )
    fig.tight_layout()
    return _save_fig_pair(fig, figures_dir, "fig2_three_tiers_and_nk_gdl_double_dissociation")


def _plot_fig3_bytes_runtime_auditability(
    bench: dict[str, Any],
    figures_dir: Path,
) -> dict[str, dict[str, Any]]:
    """Fig 3: Byte ledger decomposition & Runtime Latency vs AST Auditability frontier."""
    t3 = {r["candidate_id"]: r for r in bench["records_by_tier"]["TIER3_ISOLATED_NATIVE_REPLACEMENT"]}
    t1 = bench["records_by_tier"]["TIER1_EXTERNAL_SYMBOLIC_SIDECAR"][0]
    order = [
        ("T1 Sidecar", t1),
        ("T3 Stock", t3["tier3_stock_intact_anchor"]),
        ("T3 Cyborg 33%", t3["tier3_cyborg_stage1_replaced"]),
        ("T3 Cyborg 67%", t3["tier3_cyborg_stages12_replaced"]),
        ("T3 Cyborg 100%", t3["tier3_cyborg_all3_stages_replaced"]),
        ("T3 Exact Code", t3["tier3_exact_symbolic_ceiling"]),
    ]

    fig, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(13.2, 5.1))
    x = np.arange(len(order))
    rem_kb = [r["artifact_byte_ledger"]["remaining_weight_bytes"] / 1024.0 for _, r in order]
    adap_kb = [r["artifact_byte_ledger"]["io_interface_adapter_bytes"] / 1024.0 for _, r in order]
    code_kb = [r["artifact_byte_ledger"]["program_zstd19_bytes"] / 1024.0 for _, r in order]

    ax_l.bar(x, rem_kb, color="#475569", label="Remaining Weights (KiB)")
    ax_l.bar(x, adap_kb, bottom=rem_kb, color="#f59e0b", label="Calibrated I/O Bridges (KiB)")
    ax_l.bar(
        x, code_kb, bottom=np.array(rem_kb) + np.array(adap_kb), color="#0f766e", label="Audited Code zstd-19 (KiB)"
    )
    for xi, (_lbl, r) in enumerate(order):
        tot = r["artifact_byte_ledger"]["total_mdl_bytes"]
        ratio = r["artifact_byte_ledger"]["net_mdl_compression_ratio"]
        top_y = tot / 1024.0
        txt = f"{top_y:.1f} KB\n({ratio:.1f}x)" if top_y >= 1.0 else f"{tot} B\n({ratio:,.0f}x)"
        ax_l.text(xi, top_y + 18.0, txt, ha="center", va="bottom", fontsize=7.6, fontweight="bold")

    ax_l.set_xticks(x)
    ax_l.set_xticklabels([lbl for lbl, _ in order], fontsize=8.0, rotation=12)
    ax_l.set_ylim(0.0, 940.0)
    ax_l.set_ylabel("Total MDL Footprint (KiB)")
    ax_l.set_title("A. Complete Artifact Byte Ledger\n(Remaining Weights + I/O Adapters + zstd-19 Code)")
    ax_l.legend(loc="upper right", fontsize=7.8)

    # Panel B: Runtime Latency vs AST Auditability Score (dynamic xlim + relative offsets)
    lats = [float(r["complete_runtime_cost"]["total_latency_ms"]) for _, r in order]
    x_hi = max(max(lats) * 1.60, 0.095)
    offsets_pts = {
        "T1 Sidecar": (22, 16),
        "T3 Stock": (18, 18),
        "T3 Cyborg 33%": (-128, 16),
        "T3 Cyborg 67%": (18, 8),
        "T3 Cyborg 100%": (-118, -36),
        "T3 Exact Code": (12, -32),
    }
    for lbl, r in order:
        lat = float(r["complete_runtime_cost"]["total_latency_ms"])
        aud = float(r["auditability_profile"]["auditability_score"])
        verdict = r["nk_gdl_three_layer_audit"]["decompilation_verdict"]
        col = (
            "#0f766e"
            if verdict == "VERIFIED_NATIVE_DECOMPILATION"
            else (
                "#2563eb" if verdict == "REFERENCE_EXACT_CEILING" else ("#d97706" if "HOLD" in verdict else "#64748b")
            )
        )
        marker = (
            "s"
            if verdict == "VERIFIED_NATIVE_DECOMPILATION"
            else ("*" if verdict == "REFERENCE_EXACT_CEILING" else "o")
        )
        ax_r.scatter([lat], [aud], color=col, marker=marker, s=115, zorder=5)
        dx_pt, dy_pt = offsets_pts[lbl]
        ax_r.annotate(
            f"{lbl}\n({lat:.4f} ms, aud={aud:.3f})",
            xy=(lat, aud),
            xytext=(dx_pt, dy_pt),
            textcoords="offset points",
            fontsize=7.6,
            fontweight="bold" if "Cyborg" in lbl or "Exact" in lbl else "normal",
            color=col,
            arrowprops={"arrowstyle": "->", "color": col, "lw": 0.9},
        )

    ax_r.set_xlabel("Complete End-to-End CPU Latency (ms / case, lower is better)")
    ax_r.set_ylabel("Static AST Auditability Score (higher = simpler pure code)")
    ax_r.set_xlim(-x_hi * 0.06, x_hi)
    ax_r.set_ylim(-0.08, 1.12)
    ax_r.set_title(
        "B. Runtime Cost vs. Static AST Auditability\n(Cyborg-33% & Exact Ceiling Form 5D Auditability-MDL Frontier)"
    )

    fig.suptitle(
        "CB25-CYBORG Complete Byte Accounting, Runtime Cost & AST Auditability Trade-Off",
        fontsize=12.4,
        fontweight="bold",
        y=1.01,
    )
    fig.tight_layout()
    return _save_fig_pair(fig, figures_dir, "fig3_byte_runtime_auditability_tradeoff")


def _plot_fig4_model_ladder(
    ladder_inventory: dict[str, Any],
    figures_dir: Path,
) -> dict[str, dict[str, Any]]:
    """Fig 4: 4-Rung Model Ladder Capability, Access Boundary & Permitted Evidence Tier Matrix."""
    rungs = ladder_inventory["rungs"]
    row_labels = [
        "Rung 1: Helium /\nINTELLECT-4",
        "Rung 2: Inky Stock /\nAdapter",
        "Rung 3: Nanbeige\nStock / Adapter",
        "Rung 4: Basil-1B\nStock / Adapter",
    ]
    col_labels = [
        "Spec Review\n(Obs. Only)",
        "Tier 1:\nExternal Sidecar",
        "Tier 2:\nObs. Corresp.",
        "Tier 3:\nNative Splice",
        "Local Weights\nStaged",
        "Next Approved\nPilot Target",
    ]
    # 1 = Permitted / Verified Present, 0.5 = Deferred / Partial, 0 = Strictly Forbidden / Absent
    grid = np.array(
        [
            [1.0, 0.0, 0.0, 0.0, 0.0, 0.0],  # Rung 1: Spec review only, no local weights
            [1.0, 1.0, 0.0, 0.0, 1.0, 0.0],  # Rung 2: Proposal & verification, NO Tier 3 via text API
            [1.0, 1.0, 1.0, 0.5, 1.0, 0.5],  # Rung 3: Mech audit & Tier 1/2, Tier 3 deferred behind Basil
            [1.0, 1.0, 1.0, 1.0, 1.0, 1.0],  # Rung 4: Priority Tier 3 native replacement qualification target
        ],
        dtype=np.float64,
    )
    cell_text = [
        ["PERMITTED", "NO (Spec Only)", "FORBIDDEN", "FORBIDDEN\n(No Weights)", "NO\n(0 API Calls)", "NO"],
        [
            "PERMITTED",
            "PERMITTED\n(Proposal+Ver)",
            "NO\n(Text API)",
            "FORBIDDEN\n(Text API)",
            "NPU Q4_K_M\n(19.5GB HF)",
            "NO\n(Bank Det.)",
        ],
        [
            "PERMITTED",
            "VERIFIED\n(CB22 / M03)",
            "VERIFIED\n(BLC-21)",
            "DEFERRED\n(4.17B/Rew)",
            "YES\n(BF16+NPU)",
            "SECONDARY\n(Post-Basil)",
        ],
        [
            "PERMITTED",
            "VERIFIED\n(CB21 / NPU)",
            "VERIFIED\n(NK-GDL-01)",
            "ELIGIBLE*\n(*Approval)",
            "YES\n(1.0B DuoDiT)",
            "PRIORITY\nPILOT-01*",
        ],
    ]
    color_map = {1.0: "#dcfce7", 0.5: "#fef3c7", 0.0: "#fee2e2"}
    txt_color = {1.0: "#065f46", 0.5: "#92400e", 0.0: "#991b1b"}

    fig, ax = plt.subplots(figsize=(12.8, 4.9))
    ax.set_xlim(0, len(col_labels))
    ax.set_ylim(0, len(rungs))
    ax.invert_yaxis()

    for r_i in range(len(rungs)):
        for c_i in range(len(col_labels)):
            val = float(grid[r_i, c_i])
            rect = plt.Rectangle((c_i, r_i), 1.0, 1.0, facecolor=color_map[val], edgecolor="#475569", linewidth=1.1)
            ax.add_patch(rect)
            ax.text(
                c_i + 0.5,
                r_i + 0.5,
                cell_text[r_i][c_i],
                ha="center",
                va="center",
                fontsize=8.2,
                fontweight="bold",
                color=txt_color[val],
            )

    ax.set_xticks(np.arange(len(col_labels)) + 0.5)
    ax.set_xticklabels(col_labels, fontsize=9.0, fontweight="bold")
    ax.xaxis.tick_top()
    ax.set_yticks(np.arange(len(row_labels)) + 0.5)
    ax.set_yticklabels(row_labels, fontsize=9.0, fontweight="bold")
    ax.tick_params(length=0)
    ax.grid(False)
    for spine in ax.spines.values():
        spine.set_visible(False)

    fig.suptitle(
        "CB25-CYBORG Model Ladder Capability, Weight-Access & Evidence-Tier Boundary Matrix\n"
        "(*Basil-1B Native Pilot-01 is PREREGISTERED_NOT_EXECUTED and requires separate approval; 0 paid APIs / 0 GPU)",
        fontsize=11.6,
        fontweight="bold",
        y=1.06,
    )
    fig.tight_layout()
    return _save_fig_pair(fig, figures_dir, "fig4_model_ladder_readiness_matrix")


def run_cb25_cyborg(repo_root: Path | None = None) -> dict[str, Any]:
    """Run full CB25-CYBORG CPU qualification, receipts, frontier plots, and manifests."""
    root = resolve_cb25_repo_root() if repo_root is None else Path(repo_root)
    study_dir = root / "research" / "cb25_cyborg_code_replacement_frontier"
    receipts_dir = study_dir / "receipts"
    figures_dir = study_dir / "figures"
    manifests_dir = study_dir / "manifests"

    bench = run_cb25_cpu_benchmark(seed=20261225)
    ladder = build_model_ladder_inventory(root)
    pilot_manifest = build_basil_native_pilot_manifest()
    mirage_witness = exact_activation_mirage_witness()

    # 1. Validate ALL records with Draft 2020-12 JSON Schema (ZERO bypass)
    schema_errors = 0
    for rec in bench["all_records"]:
        errs = validate_cb25_record(rec)
        if errs:
            schema_errors += len(errs)
            raise ValueError(f"CB25 schema validation failed on {rec['record_id']}: {errs}")

    # 2. Verify cross-tier pooling raises ValueError
    cross_tier_blocked = False
    try:
        evaluate_cb25_replacement_frontier(
            [
                bench["records_by_tier"]["TIER1_EXTERNAL_SYMBOLIC_SIDECAR"][0],
                bench["records_by_tier"]["TIER3_ISOLATED_NATIVE_REPLACEMENT"][0],
            ]
        )
    except ValueError:
        cross_tier_blocked = True
    if not cross_tier_blocked:
        raise RuntimeError("Cross-tier CB25 pooling guard failed to raise ValueError!")

    # 3. Compute unpooled 5D frontiers separately for each of the 3 tiers
    frontiers_by_tier = {
        tier: evaluate_cb25_replacement_frontier(bench["records_by_tier"][tier]) for tier in CB25_EVIDENCE_TIERS
    }

    # 4. Write canonical receipts
    benchmark_receipt: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION_CB25,
        "study_id": "CB25-CYBORG-VERIFIED-CODE-REPLACEMENT",
        "execution_mode": "CPU_ONLY_FINITE_FIXTURES_AND_INVENTORY",
        "gpu_workloads_launched": 0,
        "paid_api_calls": 0,
        "new_training_steps": 0,
        "pooling_prohibited": True,
        "cross_tier_pooling_guard_verified": cross_tier_blocked,
        "jsonschema_validation_enforced": True,
        "total_records_validated": len(bench["all_records"]),
        "total_schema_errors": schema_errors,
        "n_independent_roots": bench["n_independent_roots"],
        "n_cases": bench["n_cases"],
        "n4_boundary_audit": bench["n4_boundary_audit"],
        "nk_gdl_01_exact_mirage_witness": mirage_witness,
        "frontiers_by_tier": frontiers_by_tier,
        "records_by_tier": bench["records_by_tier"],
    }
    benchmark_receipt["canonical_payload_sha256"] = canonical_cb25_sha256(benchmark_receipt)

    bench_sha = _write_json(receipts_dir / "cb25_cyborg_benchmark_receipt.json", benchmark_receipt)
    ladder_sha = _write_json(receipts_dir / "cb25_model_ladder_inventory.json", ladder)
    pilot_sha = _write_json(manifests_dir / "basil_native_replacement_pilot_manifest.json", pilot_manifest)

    # 5. Render 4 publication-grade deterministic PNG + SVG visualizations
    _configure_matplotlib()
    figures_meta = {
        "fig1_incremental_replacement_frontier": _plot_fig1_incremental_replacement(bench, figures_dir),
        "fig2_three_tiers_and_nk_gdl_double_dissociation": _plot_fig2_three_tiers_and_double_dissociation(
            bench, figures_dir
        ),
        "fig3_byte_runtime_auditability_tradeoff": _plot_fig3_bytes_runtime_auditability(bench, figures_dir),
        "fig4_model_ladder_readiness_matrix": _plot_fig4_model_ladder(ladder, figures_dir),
    }

    # 6. Write master manifest
    schema_path = (
        root
        / "environments"
        / "compactification_bench"
        / "compactification_bench"
        / "schemas"
        / "cb25_cyborg_replacement.v1.schema.json"
    )
    manifest: dict[str, Any] = {
        "schema_version": "cb25.manifest.v1",
        "study_id": "CB25-CYBORG-VERIFIED-CODE-REPLACEMENT",
        "foundation_pins": FOUNDATION_PINS,
        "epistemic_policy": {
            "pooling_prohibited": True,
            "pooled_aggregate_computed": False,
            "api_parameter_replacement_claims_prohibited": True,
            "activation_match_without_semantics_rejected": True,
            "sealed_reserves_untouched": True,
            "gpu_workloads_launched": 0,
            "paid_api_calls": 0,
            "new_training_steps": 0,
        },
        "schema_artifact": {
            "path": (
                "environments/compactification_bench/compactification_bench/"
                "schemas/cb25_cyborg_replacement.v1.schema.json"
            ),
            "sha256": _file_sha256(schema_path),
        },
        "pinned_inputs": dict(PINNED_CB25_INPUT_SHA256),
        "receipts": {
            "cb25_cyborg_benchmark_receipt.json": {
                "path": ("research/cb25_cyborg_code_replacement_frontier/receipts/cb25_cyborg_benchmark_receipt.json"),
                "sha256": bench_sha,
                "canonical_payload_sha256": benchmark_receipt["canonical_payload_sha256"],
            },
            "cb25_model_ladder_inventory.json": {
                "path": ("research/cb25_cyborg_code_replacement_frontier/receipts/cb25_model_ladder_inventory.json"),
                "sha256": ladder_sha,
            },
            "basil_native_replacement_pilot_manifest.json": {
                "path": (
                    "research/cb25_cyborg_code_replacement_frontier/"
                    "manifests/basil_native_replacement_pilot_manifest.json"
                ),
                "sha256": pilot_sha,
                "approval_status": pilot_manifest["approval_status"],
                "execution_status": pilot_manifest["execution_status"],
            },
        },
        "figures": figures_meta,
        "summary_counts": {
            "evidence_tiers": len(CB25_EVIDENCE_TIERS),
            "total_validated_records": len(bench["all_records"]),
            "schema_errors": schema_errors,
            "independent_roots": bench["n_independent_roots"],
            "quad_cases": bench["n_cases"],
            "n4_probes_honestly_abstained": bench["n4_boundary_audit"]["deterministic_honest_abstentions"],
            "model_ladder_rungs": len(ladder["rungs"]),
            "verified_native_decompilation_arms": len(
                frontiers_by_tier["TIER3_ISOLATED_NATIVE_REPLACEMENT"]["verified_native_decompilation_ids"]
            ),
            "rejected_activation_mirages": len(
                frontiers_by_tier["TIER2_OBSERVED_CORRESPONDENCE"]["rejected_activation_mirage_ids"]
            ),
            "exact_mirage_witness_verified": bool(mirage_witness["verified"]),
        },
    }
    manifest["manifest_sha256"] = canonical_cb25_sha256(manifest)
    _write_json(manifests_dir / "cb25_manifest.json", manifest)
    return manifest


if __name__ == "__main__":
    out = run_cb25_cyborg()
    print(json.dumps(out["summary_counts"], indent=2, sort_keys=True))
    print("manifest_sha256:", out["manifest_sha256"])
