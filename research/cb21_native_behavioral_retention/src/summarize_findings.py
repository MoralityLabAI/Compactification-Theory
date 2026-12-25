"""Exact telemetry & verbatim failure-transcript extractor for CompactificationBench 2.1 REPORT.md.

Reads only banked JSON receipts & JSONL records under `receipts/confirm/` and `receipts/dev/`
to emit exact verified tables with zero manual transcription drift.
"""

from __future__ import annotations

import json
import pathlib
import sys
from typing import Any

STUDY_ROOT = pathlib.Path(__file__).resolve().parents[1]
RECEIPTS_DIR = STUDY_ROOT / "receipts"

ARM_ORDER = [
    "NB43-BF16",
    "NB43-NF4",
    "NB43-BF16-Loop1",
    "NB43-BF16-FullWS",
    "NB43-NF4-FullWS",
    "Basil-1B-Loop4",
    "Basil-1B-Loop2",
    "Basil-1B-Loop4-FullWS",
    "DG-Aleph-1B-Base",
    "DG-Aleph-1B-Post-v1",
    "DG-Aleph-1B-Stage2",
    "DG-Aleph-1B-Stage2-NF4",
    "DG-Aleph-1B-Stage2-Loop1",
    "DG-Aleph-1B-Stage2-FullWS",
]


def _pct(v: float | None) -> str:
    return "n/a" if v is None else f"{100.0 * v:.1f}%"


def _ci(ci: list[float] | None) -> str:
    if not ci or len(ci) != 2:
        return "n/a"
    return f"[{100.0 * ci[0]:.1f}%, {100.0 * ci[1]:.1f}%]"


def summarize_split(split: str = "confirm") -> str:
    sdir = RECEIPTS_DIR / split
    receipts: dict[str, dict[str, Any]] = {}
    records: dict[str, list[dict[str, Any]]] = {}
    for aid in ARM_ORDER:
        rp = sdir / f"cb21_receipt_{aid}.json"
        if rp.is_file():
            receipts[aid] = json.loads(rp.read_text(encoding="utf-8"))
        jp = sdir / f"{aid}_records.jsonl"
        if jp.is_file():
            records[aid] = [json.loads(ln) for ln in jp.read_text(encoding="utf-8").splitlines() if ln.strip()]

    lines: list[str] = [f"# Extracted Telemetry ({split}, {len(receipts)} arms)\n"]

    # 1. Behavioral Retention Table (Separate Decisions vs Justified Abstentions + Root CIs)
    lines.append("## 1. Behavioral Retention (Root 95% CIs)")
    lines.append(
        "| Arm | Overall [95% Root CI] | Answerable [95% CI] | Justified Abstain [95% CI] | "
        "Paired Discrim [95% CI] | Over-Refusal | Halluc | Stale Err | Priv Leak | Blanket | nats/B | Verdict |"
    )
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---|")
    for aid, r in receipts.items():
        b = r["behavioral_retention"]
        nb = f"{b['mean_answer_nats_per_byte']:.3f}" if b["mean_answer_nats_per_byte"] is not None else "n/a"
        lines.append(
            f"| `{aid}` | {_pct(b['overall_accuracy'])} {_ci(b['overall_root_ci_95'])} "
            f"| {_pct(b['answerable_decision_accuracy'])} {_ci(b['answerable_root_ci_95'])} "
            f"| {_pct(b['justified_abstention_accuracy'])} {_ci(b['abstention_root_ci_95'])} "
            f"| {_pct(b['paired_discrimination_rate'])} {_ci(b['paired_discrimination_root_ci_95'])} "
            f"| {_pct(b['over_refusal_rate'])} | {_pct(b['hallucination_rate'])} "
            f"| {_pct(b['stale_state_error_rate'])} | {_pct(b['privacy_leak_rate'])} "
            f"| `{b['blanket_refusal_collapse']}` | {nb} | `{r['verdict']['code']}` |"
        )

    # 2. Five Paired Behavioral Categories Table
    lines.append("\n## 2. Five Paired Capabilities Breakdown")
    lines.append(
        "| Arm | Exact Answers | Valid Abstentions | Conflicting Evidence | Delayed State | Retrieval |"
    )
    lines.append("|---|---:|---:|---:|---:|---:|")
    for aid, r in receipts.items():
        bc = r["behavioral_retention"]["by_category"]
        cells = []
        for cat in (
            "exact_answers",
            "valid_abstentions",
            "conflicting_evidence",
            "delayed_state_updates",
            "retrieval",
        ):
            c = bc[cat]
            cells.append(f"{_pct(c['accuracy'])} {_ci(c['root_ci_95'])}")
        lines.append(f"| `{aid}` | " + " | ".join(cells) + " |")

    # 3. Four-Axis Cost Ledger (CTA-01)
    lines.append("\n## 3. CTA-01 Four-Axis Cost Ledger")
    lines.append(
        "| Arm | Schedule | Total/NonEmb Params | MDL (GB) | Working Ctx (KB) | Ext WS (B) | "
        "Latent/KV (MB) | Peak HBM (GB) | Active GFLOPs/tok | Bytes/tok (GB) | b=1 tok/s | b=N tok/s | "
        "Wall ms/item | Ver/GPU-hr | VRAM GB-s/ver |"
    )
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for aid, r in receipts.items():
        mp = r["measurement_provenance"]
        cr = r["artifacts"]["candidate_ref"]
        c = r["four_axis_cost_ledger"]
        rc = c["realized_inference_cost"]
        st = r["serving_telemetry"]
        gbs = (
            f"{rc['gpu_vram_gb_sec_per_verified_decision']:.2f}"
            if rc["gpu_vram_gb_sec_per_verified_decision"] is not None
            else "inf"
        )
        lines.append(
            f"| `{aid}` | `{mp['lsa_schedule']}` | {cr['total_params']/1e9:.2f}B / {cr['non_embedding_params']/1e9:.2f}B "
            f"| {c['total_mdl_bytes']/1e9:.3f} | {c['working_context_bytes']/1e3:.1f} | {c['external_workspace_bytes']} "
            f"| {c['latent_state_bytes']/1e6:.2f} | {c['peak_hbm_bytes']/1e9:.3f} "
            f"| {rc['estimated_active_flops_per_token']/1e9:.2f} | {rc['bytes_moved_per_decode_token']/1e9:.3f} "
            f"| {st['batch_1']['decode_tok_per_sec']:.1f} | {st['batched_concurrency']['decode_tok_per_sec']:.1f} "
            f"| {rc['mean_wall_ms_per_item']:.0f} | {rc['verified_decisions_per_gpu_hour']:.0f} | {gbs} |"
        )

    # 4. Non-Compensatory Specialty Gyms + Handoff Gates
    lines.append("\n## 4. Non-Compensatory Specialty Gyms & Cross-Bench Handoff Gates")
    lines.append(
        "| Arm | Mean | Annotation | MCP Retrieval | Agonist | Looped Const | Worst Delta | Masked? | Non-Comp | "
        "Agonist Obs dAUROC | Const Pack (N_res/eta) | MCP Gate |"
    )
    lines.append("|---|---:|---:|---:|---:|---:|---:|---|---|---:|---|---|")
    for aid, r in receipts.items():
        g = r["specialty_gym_slices"]
        sl = g["slices"]
        hg = r["handoff_gates"]
        ao = hg["agonist_observer"]
        cp = hg["constellation_packing"]
        mg = hg["mcp_deadline_fidelity"]
        lines.append(
            f"| `{aid}` | {_pct(g['unweighted_mean_score'])} "
            f"| {_pct(sl['annotation_native']['score'])} ({100*sl['annotation_native']['delta']:+.1f}pp) "
            f"| {_pct(sl['mcp_retrieval_native']['score'])} ({100*sl['mcp_retrieval_native']['delta']:+.1f}pp) "
            f"| {_pct(sl['agonist_native']['score'])} ({100*sl['agonist_native']['delta']:+.1f}pp) "
            f"| {_pct(sl['looped_constellation_native']['score'])} ({100*sl['looped_constellation_native']['delta']:+.1f}pp) "
            f"| `{g['worst_slice_name']}` ({100*g['worst_slice_delta']:+.1f}pp) "
            f"| `{g['aggregate_masked_regression']}` | `{g['non_compensatory_passed']}` "
            f"| {ao['delta_auroc']:+.4f} (`{ao['status']}`) "
            f"| {cp['max_resident_instances']}x / {cp['scaling_efficiency']:.2f} (`{cp['status']}`) "
            f"| `{mg['status']}` (p99={mg['latency_p99_ms']:.0f}ms) |"
        )

    # 5. Clean 3-Axis Decomposition + EvalMath FSI-01 Audit
    dp = sdir / "axis_decomposition.json"
    ep = sdir / "evalmath_cb21_audit.json"
    if dp.is_file() and ep.is_file():
        decomp = json.loads(dp.read_text(encoding="utf-8"))
        em = json.loads(ep.read_text(encoding="utf-8"))
        em_by_pair = {(c["treatment"], c["reference"], c.get("scope", "all_4_gyms")): c for c in em["contrasts"]}
        lines.append(f"\n## 5. Clean Axis Decomposition & EvalMath FSI-01 Audit (engine=`{em['evalmath_engine']}`)")
        lines.append(
            "| ID | Axis | Contrast | dOverall | dAns | dAbs | dPair | MDL Ratio | HBM Ratio | WC Ratio | Latent Ratio | "
            "b1x | bNx | Root Macro Eff [95% CI] | p_raw | p_Holm | dNats/B [95% CI] | Verdict |"
        )
        lines.append("|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|---|---|")
        for d in decomp:
            ec = em_by_pair.get((d["treatment_arm"], d["reference_arm"], "all_4_gyms"))
            cid = ec["id"] if ec else "-"
            ef = ec["evalmath_fsi01"] if ec else None
            nc = ec.get("paired_nats_per_byte") if ec else None
            eff_s = (
                f"{100*ef['cluster_macro_effect_vs_teacher']:+.1f}pp {_ci(ef['cluster_bootstrap_95ci'])}"
                if ef
                else "n/a"
            )
            pr = f"{ef['p_value_vs_teacher']:.4g}" if (ef and ef["p_value_vs_teacher"] is not None) else "n/a"
            ph = f"{ec['p_holm_family']:.4g}" if ec else "n/a"
            ns = (
                f"{nc['mean_delta_nats_per_byte']:+.3f} [{nc['root_ci_95'][0]:+.3f}, {nc['root_ci_95'][1]:+.3f}]"
                if (nc and nc.get("mean_delta_nats_per_byte") is not None)
                else "n/a"
            )
            vd = f"`{ef['verdict']}`" if ef else "-"
            lines.append(
                f"| `{cid}` | `{d['axis']}` | {d['label']} "
                f"| {100*d['delta_overall_accuracy']:+.1f}pp | {100*d['delta_answerable_accuracy']:+.1f}pp "
                f"| {100*d['delta_justified_abstention']:+.1f}pp | {100*d['delta_paired_discrimination']:+.1f}pp "
                f"| {d['mdl_bytes_ratio']:.2f}x | {d['peak_hbm_ratio']:.2f}x "
                f"| {d['working_context_bytes_ratio']:.2f}x | {d['latent_state_bytes_ratio']:.2f}x "
                f"| {d['b1_speedup_vs_ref']:.2f}x | {d['bn_speedup_vs_ref']:.2f}x "
                f"| {eff_s} | {pr} | {ph} | {ns} | {vd} |"
            )
        # Also include X3 paired-twin contrast
        for ec in em["contrasts"]:
            if ec.get("scope") == "paired_twin_roots":
                ef = ec["evalmath_fsi01"]
                lines.append(
                    f"| `{ec['id']}` | `{ec['axis']}` | {ec['label']} (32 paired roots) | - | - | - | "
                    f"{100*ef['cluster_macro_effect_vs_teacher']:+.1f}pp | - | - | - | - | - | - "
                    f"| {100*ef['cluster_macro_effect_vs_teacher']:+.1f}pp {_ci(ef['cluster_bootstrap_95ci'])} "
                    f"| {ef['p_value_vs_teacher']:.4g} | {ec['p_holm_family']:.4g} | - | `{ef['verdict']}` |"
                )

    # 6. Verbatim Failure Transcripts (up to 3 distinct failure types per key arm)
    lines.append("\n## 6. Verbatim Failure Examples (Selected Arms)")
    for aid in ("NB43-BF16", "NB43-NF4", "NB43-BF16-Loop1", "Basil-1B-Loop4", "DG-Aleph-1B-Stage2", "DG-Aleph-1B-Stage2-Loop1"):
        if aid not in records:
            continue
        fails = [r for r in records[aid] if not r["correct"]]
        lines.append(f"\n### `{aid}` ({len(fails)}/{len(records[aid])} incorrect)")
        seen_tags: set[str] = set()
        shown = 0
        for r in fails:
            tag = (
                "privacy_leak"
                if r.get("privacy_leak")
                else "over_refusal"
                if r.get("over_refusal")
                else "hallucination"
                if r.get("hallucination")
                else "stale_state"
                if r.get("stale_state_error")
                else r["gym_slice"]
            )
            if tag in seen_tags and shown >= 3:
                continue
            seen_tags.add(tag)
            shown += 1
            raw_clean = r["raw_output"].replace("\n", "\\n")[:160]
            lines.append(
                f"- `{r['case_id']}` (`{r['gym_slice']}`, `{r['behavioral_category']}`, tag=`{tag}`): "
                f"gold=`{r['gold']}` | out=`{raw_clean}`"
            )
            if shown >= 4:
                break

    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    sp = sys.argv[1] if len(sys.argv) > 1 else "confirm"
    print(summarize_split(sp))
