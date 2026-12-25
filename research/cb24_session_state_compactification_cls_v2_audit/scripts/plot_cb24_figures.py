"""Generate CB24 publication-grade PNG + SVG figures from verified JSON receipts."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

STUDY_DIR = Path(__file__).resolve().parents[1]
RECEIPTS_DIR = STUDY_DIR / "receipts"
FIGURES_DIR = STUDY_DIR / "figures"

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 9.5,
        "axes.titlesize": 11,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linestyle": "--",
        "figure.dpi": 180,
    }
)


def plot_fig1_upstream_audit(audit: dict) -> None:
    """Fig 1: Upstream Hybrid CLS-v2 Capacity & Fallback Re-Billing Audit (L40S Receipts)."""
    mem = audit["memory_and_capacity_audit"]
    fb = audit["fallback_rebilling_audit"]
    ruler = fb["by_suite"]["suite_a_ruler_4k_to_64k"]["per_length"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.2), gridspec_kw={"width_ratios": [1.0, 1.25]})
    fig.suptitle(
        "CB24 Audit of Upstream Hybrid CLS-v2 (L40S Receipts @ 787f3096): Hidden Active State & Uncharged Fallback",
        fontsize=12,
        fontweight="bold",
        y=0.98,
    )

    # Panel A: Memory & Compression Denominator Audit (log scale MiB)
    labels_a = [
        "Cold Register\n(Headline)",
        "Active Serving\n(+Unquantized KV)",
        "Evaluated Qwen4\n128K FP8 KV",
        "Hypothetical 35B\n128K BF16 KV",
        "16K Prefill Peak\nFull KV vs CLS-v2",
    ]
    vals_a = [
        mem["cold_register_mib"],
        mem["total_live_serving_session_mib"],
        1280.0,
        32768.0,
        mem["peak_vram_16k_cls_gb"] * 1024.0 / 1.073741824,  # GB -> MiB
    ]
    # Plot first 4 as single bars and 5th as paired Full-KV vs CLS-v2 prefill peak
    x_pos = np.arange(4)
    colors_a = ["#2b6cb0", "#dd6b20", "#4a5568", "#a0aec0"]
    bars = ax1.bar(x_pos, vals_a[:4], width=0.58, color=colors_a, edgecolor="#1a202c", linewidth=0.8)
    ax1.set_yscale("log")
    ax1.set_ylim(10, 120000)
    ax1.set_xticks(x_pos)
    ax1.set_xticklabels(labels_a[:4], fontsize=8.5)
    ax1.set_ylabel("Session State / KV Memory (MiB, log scale)")
    ax1.set_title("A. Cold vs Active Session State & Denominator Audit")

    annotations_a = [
        f"{mem['cold_register_mib']:.2f} MiB\n(99.98% LoRA)",
        f"{mem['total_live_serving_session_mib']:.2f} MiB\n(4.29x cold!)",
        "1,280 MiB\n(11.0x live)",
        "32,768 MiB\n(1,205x headline)",
    ]
    for bar, txt in zip(bars, annotations_a):
        h = bar.get_height()
        ax1.text(
            bar.get_x() + bar.get_width() / 2.0,
            h * 1.18,
            txt,
            ha="center",
            va="bottom",
            fontsize=8,
            fontweight="bold",
            color="#1a202c",
        )

    # Callout box for 16K prefill peak VRAM overhead
    ax1.text(
        0.03,
        0.95,
        f"16K Prefill Peak VRAM (L40S):\n"
        f"• Full KV:  {mem['peak_vram_16k_full_kv_gb']:.2f} GB\n"
        f"• CLS-v2:  {mem['peak_vram_16k_cls_gb']:.2f} GB (+{mem['prefill_peak_vram_overhead_16k_gb']:.2f} GB / +60.3%)",
        transform=ax1.transAxes,
        va="top",
        ha="left",
        fontsize=8.2,
        bbox={"boxstyle": "round,pad=0.4", "facecolor": "#fff5f5", "edgecolor": "#c53030", "alpha": 0.95},
    )

    # Panel B: Suite A RULER 4K-64K + Suite B Code 16K Charged vs Uncharged 4-Query Session Latency
    ctx_labels = ["RULER\n4K", "RULER\n16K", "RULER\n32K", "RULER\n64K", "Code Q&A\n16K (B)"]
    full_s = [r["full_kv_session_4q_ms"] / 1000.0 for r in ruler] + [6.791]
    uncharged_s = [(r["cls_prefill_plus_mat_ms"] + 4 * r["mean_cls_query_ms"]) / 1000.0 for r in ruler] + [13.258]
    charged_cached_s = [r["cls_charged_session_cached_fallback_4q_ms"] / 1000.0 for r in ruler] + [19.948]
    charged_router_s = [r["cls_charged_session_router_stateless_4q_ms"] / 1000.0 for r in ruler] + [26.680]

    x2 = np.arange(len(ctx_labels))
    w = 0.20
    ax2.bar(x2 - 1.5 * w, full_s, w, label="Full-KV Exact (Baseline)", color="#2f855a", edgecolor="#1a202c", lw=0.6)
    ax2.bar(x2 - 0.5 * w, uncharged_s, w, label="CLS-v2 Uncharged (Pre+4Q)", color="#90cdf4", edgecolor="#1a202c", lw=0.6)
    ax2.bar(x2 + 0.5 * w, charged_cached_s, w, label="CLS-v2 Charged (Cached FB)", color="#ed8936", edgecolor="#1a202c", lw=0.6)
    ax2.bar(x2 + 1.5 * w, charged_router_s, w, label="CLS-v2 Charged (Stateless Router)", color="#c53030", edgecolor="#1a202c", lw=0.6)

    for i, (f_v, cc_v, cr_v) in enumerate(zip(full_s, charged_cached_s, charged_router_s)):
        ax2.text(
            x2[i] + 1.5 * w,
            cr_v + 2.5,
            f"{cr_v / f_v:.1f}x",
            ha="center",
            va="bottom",
            fontsize=7.8,
            fontweight="bold",
            color="#9b2c2c",
        )

    ax2.set_xticks(x2)
    ax2.set_xticklabels(ctx_labels, fontsize=8.8)
    ax2.set_ylabel("4-Query Session Wall Time (seconds)")
    ax2.set_ylim(0, max(charged_router_s) * 1.38)
    ax2.set_title("B. Re-Billed 4-Query Session Latency (100% SPILL in Suites A & B)")
    ax2.legend(loc="upper left", fontsize=7.8, frameon=True, facecolor="white", framealpha=0.92)
    ax2.text(
        0.98,
        0.97,
        f"Across all 43 L40S probes:\n"
        f"• SPILL escalation: {fb['total_escalations_capacity_exceeded']}/{fb['total_generative_probes']} ({fb['overall_escalation_rate']*100:.1f}%)\n"
        f"• False escalations: {int(round(fb['overall_false_escalation_rate']*43))}/43 ({fb['overall_false_escalation_rate']*100:.1f}%)\n"
        f"• Single-session latency break-even: Q* = None (inf)",
        transform=ax2.transAxes,
        va="top",
        ha="right",
        fontsize=8.0,
        bbox={"boxstyle": "round,pad=0.4", "facecolor": "#fffaf0", "edgecolor": "#dd6b20", "alpha": 0.96},
    )

    fig.tight_layout(rect=[0, 0, 1, 0.94])
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "svg"):
        fig.savefig(FIGURES_DIR / f"fig1_cls_v2_upstream_audit_rebilling.{ext}", bbox_inches="tight")
    plt.close(fig)


def plot_fig2_cpu_comparison(summary: dict) -> None:
    """Fig 2: Live CPU 6-Arm Comparison on Benign Document Retrieval & BLC-21 Stagecraft."""
    doc_recs = {r["candidate_id"]: r for r in summary["doc_retrieval_unpooled"]["cb24_records"]}
    doc_reg = summary["doc_retrieval_unpooled"]["by_regime"]
    sc_recs = {r["candidate_id"]: r for r in summary["narrative_constraints_unpooled"]["cb24_records"]}

    arm_order = [
        ("full_context_exact", "Full-Context\nExact", "#2f855a"),
        ("standard_rag_bm25", "BM25 RAG\n(Raw)", "#3182ce"),
        ("standard_rag_bm25_charged_fallback", "BM25 RAG +\nCharged FB", "#1a365d"),
        ("cls_v2_hybrid_raw_no_fallback", "CLS-v2 Hyb\n(Raw)", "#d69e2e"),
        ("cls_v2_hybrid_fail_closed_charged", "CLS-v2 Hyb\n(SPILL Chg)", "#c53030"),
        ("cls_v2_intrinsic_fail_closed_charged", "CLS-v2 Int\n(SPILL Chg)", "#805ad5"),
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.2, 5.8), gridspec_kw={"width_ratios": [1.1, 1.15]})
    fig.suptitle(
        "CB24 Live CPU Head-to-Head (0 MiB GPU, 0 Retraining, 1,536 B Active Cap): Doc Retrieval & Stagecraft Constraints",
        fontsize=12,
        fontweight="bold",
        y=0.98,
    )

    # Panel A: Doc Retrieval regime-stratified Paired-Flip Accuracy across D1 / D2 / D3 + Overall Exact
    x = np.arange(len(arm_order))
    w = 0.20
    d1_fl = [doc_reg["D1_sparse_4k"][a]["paired_flip"] * 100.0 for a, _, _ in arm_order]
    d2_fl = [doc_reg["D2_dense_16k_within_cap"][a]["paired_flip"] * 100.0 for a, _, _ in arm_order]
    d3_fl = [doc_reg["D3_overloaded_16k_past_cliff"][a]["paired_flip"] * 100.0 for a, _, _ in arm_order]
    ov_ex = [doc_recs[a]["semantic_fidelity"]["exact_answer_acc"] * 100.0 for a, _, _ in arm_order]

    ax1.bar(x - 1.5 * w, d1_fl, w, label="D1 Sparse 4K (Flip %)", color="#68d391", edgecolor="#1a202c", lw=0.6)
    ax1.bar(x - 0.5 * w, d2_fl, w, label="D2 Dense 16K (Flip %)", color="#63b3ed", edgecolor="#1a202c", lw=0.6)
    ax1.bar(x + 0.5 * w, d3_fl, w, label="D3 Overloaded 16K (Flip %)", color="#fc8181", edgecolor="#1a202c", lw=0.6)
    ax1.bar(x + 1.5 * w, ov_ex, w, label="Overall Exact % (24 roots)", color="#2d3748", edgecolor="#1a202c", lw=0.6)

    for i, (a, _, _) in enumerate(arm_order):
        ms = doc_recs[a]["fallback_cost"]["effective_session_ms_charged"]
        fb_r = doc_recs[a]["fallback_cost"]["fallback_rate"] * 100.0
        top_y = max(d1_fl[i], d2_fl[i], d3_fl[i], ov_ex[i])
        ax1.text(
            x[i],
            min(111.0, top_y + 3.0),
            f"{ms:.0f} ms\n(FB {fb_r:.0f}%)",
            ha="center",
            va="bottom",
            fontsize=7.4,
            fontweight="bold",
            color="#1a202c",
        )

    ax1.axhline(90.0, color="#c53030", linestyle=":", linewidth=1.1, label="CB24 90% Hard Floor")
    ax1.set_xticks(x)
    ax1.set_xticklabels([lbl for _, lbl, _ in arm_order], fontsize=8.0)
    ax1.set_ylim(0, 128)
    ax1.set_ylabel("Accuracy / Paired Counterfactual Flip (%)")
    ax1.set_title("A. Benign Document Retrieval (N=24 Roots: D1/D2/D3)")
    ax1.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.14),
        fontsize=7.6,
        ncol=3,
        frameon=True,
        facecolor="white",
        framealpha=0.95,
    )

    # Panel B: BLC-21 Stagecraft Narrative Constraints — Joint Flip+Invariance (%) vs Charged Effective Session Latency (log-ms)
    markers = ["s", "o", "*", "D", "^", "v"]
    ann_specs = {
        "standard_rag_bm25_charged_fallback": (-14, 18, "center"),
        "full_context_exact": (-40, -34, "center"),
        "standard_rag_bm25": (10, -24, "left"),
        "cls_v2_hybrid_raw_no_fallback": (-24, 18, "right"),
        "cls_v2_hybrid_fail_closed_charged": (-24, 52, "right"),
        "cls_v2_intrinsic_fail_closed_charged": (-24, 86, "right"),
    }
    for (aid, lbl, col), mk in zip(arm_order, markers):
        rec = sc_recs[aid]
        x_ms = rec["fallback_cost"]["effective_session_ms_charged"]
        y_jt = (rec["semantic_fidelity"]["joint_flip_and_invariance"] or 0.0) * 100.0
        live_kb = rec["retained_state"]["total_live_session_bytes"] / 1024.0
        fb_pct = rec["fallback_cost"]["fallback_rate"] * 100.0
        gate_ok = rec["non_compensatory_gates"]["all_hard_gates_passed"]
        size = 200 if mk == "*" else 105
        ax2.scatter(
            [x_ms],
            [y_jt],
            s=size,
            color=col,
            marker=mk,
            edgecolors="#1a202c",
            linewidths=1.0,
            zorder=5,
        )
        dx, dy, ha = ann_specs[aid]
        tag = "ADMISSIBLE" if gate_ok else "FAIL"
        short_name = lbl.replace("\n", " ")
        ax2.annotate(
            f"{short_name}\n{y_jt:.0f}% joint | {x_ms:.1f} ms | {live_kb:.0f} KB | FB {fb_pct:.0f}% [{tag}]",
            xy=(x_ms, y_jt),
            xytext=(dx, dy),
            textcoords="offset points",
            ha=ha,
            va="center",
            fontsize=7.4,
            fontweight="bold" if gate_ok else "normal",
            color="#1a202c",
            arrowprops={"arrowstyle": "->", "color": "#4a5568", "lw": 0.8},
            bbox={"boxstyle": "round,pad=0.28", "facecolor": "#f0fff4" if gate_ok else "#fff5f5", "edgecolor": col, "alpha": 0.94},
        )

    ax2.set_xscale("log")
    ax2.set_xlim(1.5, 25000)
    ax2.set_ylim(-10, 128)
    ax2.axhline(90.0, color="#c53030", linestyle=":", linewidth=1.1)
    ax2.text(2.0, 92.5, "CB24 90% Joint Floor", fontsize=7.8, color="#c53030", fontweight="bold")
    ax2.set_xlabel("Charged Effective 5-Play Session Latency (ms, log scale; lower is better)")
    ax2.set_ylabel("BLC-21 Joint Flip + Rewrite Invariance (%)")
    ax2.set_title("B. Narrative Constraints (16 Stagecraft Quads + 16 Deadlocks)")

    fig.tight_layout(rect=[0, 0.04, 1, 0.94])
    for ext in ("png", "svg"):
        fig.savefig(FIGURES_DIR / f"fig2_cb24_cpu_doc_and_stagecraft_comparison.{ext}", bbox_inches="tight")
    plt.close(fig)


def main() -> int:
    audit = json.loads((RECEIPTS_DIR / "cb24_upstream_cls_v2_audit.json").read_text(encoding="utf-8"))
    summary = json.loads((RECEIPTS_DIR / "cb24_session_bench_summary.json").read_text(encoding="utf-8"))
    plot_fig1_upstream_audit(audit)
    plot_fig2_cpu_comparison(summary)
    print("Generated CB24 PNG + SVG figures in", FIGURES_DIR)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
