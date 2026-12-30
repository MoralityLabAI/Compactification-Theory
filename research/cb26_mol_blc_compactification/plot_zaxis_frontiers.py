#!/usr/bin/env python3
"""Publication-grade 3D Parameter-Compactness Z-Axis & BLC Decomposition Visualizations for CB26-MOL-BLC.

Generates three deterministic PNG figures under `plots/`:
  1. `zaxis_3d_surface_four_domains.png` — 2x2 true 3D (X=Utility, Y=BLC Causal Fidelity, Z=log2 Z_param) trajectories
  2. `zaxis_retention_curves_four_domains.png` — 2x2 Z-axis retention curves with 95% CIs & collapse knees Z*
  3. `blc_module_decomposition_and_codec.png` — BLC forward/backward module decomposition + BiBAE vs SAE/PCA codec audit
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401
import numpy as np

DOMAIN_TITLES = {
    "stagecraft": "Stagecraft (Temporal Narrative CSP)",
    "sudoku": "Sudoku (4x4 Unique Constraint Grid)",
    "arc2": "ARC-2 (Compositional Rule Induction)",
    "arc3": "ARC-3 (Interactive Unknown-Rule RHAE)",
}

METHOD_STYLES = {
    "intellect4_blc_mol_a1": ("INTELLECT-4 BLC-MoL (A1)", "#0b6e4f", "o", "-", 2.4),
    "blc_mol_decomp_a1": ("BLC-MoL Decomp (A1)", "#1d4ed8", "s", "-", 2.1),
    "blc_mol_decomp_a0": ("BLC-MoL Zero-SGD (A0)", "#0284c7", "^", "--", 1.8),
    "bae_fwd_only_a1": ("BAE Forward-Only (A1)", "#d97706", "D", "-.", 1.7),
    "pca_mag_prune_a0": ("PCA/Mag Prune (A0)", "#9ca3af", "x", ":", 1.5),
    "sae_only_mirage_a0": ("SAE-Only Mirage (A0)", "#dc2626", "v", ":", 1.6),
    "uniform_tied_a1": ("Uniform Tied MoL (A1)", "#7c3aed", "P", "--", 1.6),
    "scratch_small_z": ("Scratch Small @ Z (C)", "#374151", "*", "-.", 1.7),
    "blc_cyborg_hybrid_b": ("BLC-Cyborg Hybrid (B)", "#059669", "h", ":", 1.8),
}


def render_all_plots(benchmark_receipt: dict[str, Any], out_dir: Path) -> list[str]:
    out_dir.mkdir(parents=True, exist_ok=True)
    generated: list[str] = []

    domains = list(benchmark_receipt["domains"].keys())

    # -------------------------------------------------------------------------
    # Figure 1: 2x2 True 3D (X=Verified Utility, Y=BLC Causal Fidelity, Z=Parameter Compactness)
    # -------------------------------------------------------------------------
    fig = plt.figure(figsize=(15.5, 11.5), dpi=160)
    fig.suptitle(
        "CB26-MOL-BLC: 3D Compactification Bench Frontier (X=Utility, Y=BLC Causal Fidelity, Z=Parameter Compactness)",
        fontsize=13,
        fontweight="bold",
        y=0.98,
    )
    key_3d_methods = [
        "intellect4_blc_mol_a1",
        "blc_mol_decomp_a1",
        "blc_mol_decomp_a0",
        "bae_fwd_only_a1",
        "sae_only_mirage_a0",
        "uniform_tied_a1",
        "scratch_small_z",
    ]

    for idx, dom in enumerate(domains):
        ax = fig.add_subplot(2, 2, idx + 1, projection="3d")
        drec = benchmark_receipt["domains"][dom]
        pts = drec["holdout_points"]
        t_u = drec["teacher_holdout"]["verified_utility"]

        # Plot intact MoL teacher anchor at Z=1.0x (log2 Z = 0)
        ax.scatter([t_u], [1.0], [0.0], color="#111827", s=75, marker="*", label="Intact MoL Teacher (1x)", zorder=10)

        for mkey in key_3d_methods:
            mpts = sorted([p for p in pts if p["method"] == mkey], key=lambda p: p["z_param_ratio"])
            if not mpts:
                continue
            label, col, mk, ls, lw = METHOD_STYLES[mkey]
            xs = [p["x_verified_utility"] for p in mpts]
            ys = [p["y_blc_causal_fidelity"] for p in mpts]
            zs = [math.log2(max(1.0, p["z_param_ratio"])) for p in mpts]
            ax.plot(xs, ys, zs, color=col, linestyle=ls, linewidth=lw, marker=mk, markersize=5, label=label)

        ax.set_title(DOMAIN_TITLES.get(dom, dom), fontsize=10.5, fontweight="bold", pad=8)
        ax.set_xlabel("X: Verified Utility", fontsize=8.5, labelpad=6)
        ax.set_ylabel("Y: BLC Causal Fidelity", fontsize=8.5, labelpad=6)
        ax.set_zlabel("Z: Parameter Compactness (log2 Z)", fontsize=8.5, labelpad=6)
        ax.set_xlim(0.0, 1.05)
        ax.set_ylim(0.0, 1.05)
        ax.set_zlim(0.0, 4.3)
        ax.set_zticks([0, 1, 2, 3, 4])
        ax.set_zticklabels(["1x", "2x", "4x", "8x", "16x"])
        ax.view_init(elev=22, azim=-52)
        if idx == 0:
            ax.legend(loc="upper left", fontsize=7.0, framealpha=0.88)

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    p1 = out_dir / "zaxis_3d_surface_four_domains.png"
    fig.savefig(p1, dpi=160)
    plt.close(fig)
    generated.append(p1.name)

    # -------------------------------------------------------------------------
    # Figure 2: 2x2 Parameter-Compactness Z-Axis Retention Curves + 95% CIs
    # -------------------------------------------------------------------------
    fig, axes = plt.subplots(2, 2, figsize=(15.0, 10.5), dpi=160, sharex=True)
    fig.suptitle(
        "CB26-MOL-BLC: Verified Utility vs. Parameter Compactness Z-Axis (Holdout Roots, 95% CIs)",
        fontsize=13,
        fontweight="bold",
        y=0.98,
    )
    for idx, dom in enumerate(domains):
        ax = axes[idx // 2][idx % 2]
        drec = benchmark_receipt["domains"][dom]
        pts = drec["holdout_points"]
        t_u = drec["teacher_holdout"]["verified_utility"]
        ax.axhline(t_u, color="#111827", linestyle="-", linewidth=1.2, alpha=0.7, label=f"Teacher 1x ({t_u:.3f})")
        ax.axhline(max(0.0, t_u - 0.05), color="#6b7280", linestyle=":", linewidth=1.0, alpha=0.7, label="Delta_max=-0.05 Gate")

        for mkey, (label, col, mk, ls, lw) in METHOD_STYLES.items():
            mpts = sorted([p for p in pts if p["method"] == mkey], key=lambda p: p["z_param_ratio"])
            if not mpts:
                continue
            zs = [p["z_param_ratio"] for p in mpts]
            xs = [p["x_verified_utility"] for p in mpts]
            lo = [p["x_ci95"][0] for p in mpts]
            hi = [p["x_ci95"][1] for p in mpts]
            ax.plot(zs, xs, color=col, linestyle=ls, linewidth=lw, marker=mk, markersize=5.5, label=label)
            if mkey in ("intellect4_blc_mol_a1", "blc_mol_decomp_a1", "bae_fwd_only_a1", "scratch_small_z"):
                ax.fill_between(zs, lo, hi, color=col, alpha=0.10)

        ax.set_xscale("log", base=2)
        ax.set_xticks([1, 2, 4, 8, 16])
        ax.set_xticklabels(["1x", "2x", "4x", "8x", "16x"])
        ax.set_ylim(-0.03, 1.06)
        ax.grid(True, alpha=0.25)
        ax.set_title(DOMAIN_TITLES.get(dom, dom), fontsize=10.5, fontweight="bold")
        ax.set_ylabel("X: Verified Utility (Holdout)", fontsize=9.0)
        if idx >= 2:
            ax.set_xlabel("Z-Axis: Parameter Compactness Ratio P(teacher) / P(compact)", fontsize=9.0)
        if idx == 1:
            ax.legend(loc="lower left", fontsize=7.2, ncol=2, framealpha=0.9)

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    p2 = out_dir / "zaxis_retention_curves_four_domains.png"
    fig.savefig(p2, dpi=160)
    plt.close(fig)
    generated.append(p2.name)

    # -------------------------------------------------------------------------
    # Figure 3: BLC Module Forward vs Backward Decomposition + BiBAE vs SAE/PCA Codec
    # -------------------------------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.0, 5.8), dpi=160)
    fig.suptitle(
        "CB26-MOL-BLC: Mixture-of-Loops BLC Forward/Backward Role Decomposition & Dark-Fiber Codec Audit",
        fontsize=12.5,
        fontweight="bold",
        y=0.98,
    )

    # Left panel: 4 domains x 4 modules BLC backward ratio beta_k heatmap
    mat = np.zeros((len(domains), 4), dtype=np.float64)
    ann = []
    for r, dom in enumerate(domains):
        profs = benchmark_receipt["domains"][dom]["blc_decomposition"]["module_profiles"]
        row_ann = []
        for p in profs:
            k = p["module_idx"]
            mat[r, k] = p["blc_backward_ratio_beta"]
            short_role = {
                "BACKWARD_CONSTRAINT_GUARD": "BWD",
                "FORWARD_PROPAGATOR": "FWD",
                "DUAL_CORE": "DUAL",
                "DARK_REDUNDANT": "DARK",
            }.get(p["role"], p["role"][:4])
            row_ann.append(f"{short_role}\nb={p['blc_backward_ratio_beta']:.2f}\nab={p['ablation_util_drop']:+.2f}")
        ann.append(row_ann)

    im = ax1.imshow(mat, cmap="coolwarm", vmin=0.2, vmax=0.8, aspect="auto")
    ax1.set_xticks([0, 1, 2, 3])
    ax1.set_xticklabels(["Module 0", "Module 1", "Module 2", "Module 3"])
    ax1.set_yticks(range(len(domains)))
    ax1.set_yticklabels([d.upper() for d in domains])
    ax1.set_title("Per-Module BLC Backward Share beta_k & Ablation Drop", fontsize=10.5, fontweight="bold")
    for r in range(len(domains)):
        for c in range(4):
            ax1.text(c, r, ann[r][c], ha="center", va="center", fontsize=8.0, color="#111827", fontweight="bold")
    fig.colorbar(im, ax=ax1, fraction=0.046, pad=0.04, label="BLC Backward Ratio beta_k")

    # Right panel: Grouped bar chart of F_causal across BiBAE_Positron, BAE_fwd, SAE_topk, PCA
    x_pos = np.arange(len(domains))
    w = 0.19
    codec_specs = [
        ("BiBAE_Positron", "#0b6e4f"),
        ("BAE_fwd", "#d97706"),
        ("SAE_topk", "#dc2626"),
        ("PCA", "#6b7280"),
    ]
    for ci, (cname, col) in enumerate(codec_specs):
        vals = [benchmark_receipt["domains"][dom]["codec_audit"]["codecs"][cname]["f_causal"] for dom in domains]
        ax2.bar(x_pos + (ci - 1.5) * w, vals, width=w, color=col, label=cname)

    ax2.set_xticks(x_pos)
    ax2.set_xticklabels([d.upper() for d in domains])
    ax2.set_ylim(0.0, 1.12)
    ax2.set_ylabel("Held-Out Readout Causal Fidelity F_causal", fontsize=9.5)
    ax2.set_title("MoL Dark-Fiber Codec Audit (BiBAE_Positron vs SAE_topk / PCA)", fontsize=10.5, fontweight="bold")
    ax2.grid(True, axis="y", alpha=0.25)
    ax2.legend(loc="lower right", fontsize=8.5)

    plt.tight_layout(rect=[0, 0, 1, 0.94])
    p3 = out_dir / "blc_module_decomposition_and_codec.png"
    fig.savefig(p3, dpi=160)
    plt.close(fig)
    generated.append(p3.name)
    return generated
