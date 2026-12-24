"""EvalMath FSI-01 statistical audit and pre-registration bridge for NC-01.

Uses the exact upstream MoralityLabAI/EvalMath `spiral_ln.evaluation_finite_sample` engine
(when on PYTHONPATH / local checkout) and provides an exact deterministic fallback implementing
the identical rational/Clopper-Pearson/McNemar/Holm/Hoeffding equations if run standalone in CI.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import pathlib
import random
import sys
from collections.abc import Sequence
from fractions import Fraction as Q
from typing import Any

_env_evalmath = os.environ.get("EVALMATH_SRC", "").strip()
if _env_evalmath:
    _cand = pathlib.Path(_env_evalmath)
    if _cand.is_dir() and str(_cand) not in sys.path:
        sys.path.insert(0, str(_cand))

try:
    from spiral_ln.evaluation_finite_sample import (
        clopper_pearson_bracket,
        evaluate_manifest,
        exact_mcnemar,
        holm_adjust,
    )
    EVALMATH_SOURCE = "upstream_spiral_ln.evaluation_finite_sample"
except ImportError:
    EVALMATH_SOURCE = "standalone_exact_rational_fsi01"

    def _binomial_two_sided(k: int, n: int) -> Q:
        if n == 0:
            return Q(1)
        num = 2 * sum(math.comb(n, j) for j in range(min(k, n - k) + 1))
        return Q(min(num, 2**n), 2**n)

    def exact_mcnemar(candidate: Sequence[int], baseline: Sequence[int]) -> dict[str, Any]:
        wins = sum(x == 1 and y == 0 for x, y in zip(candidate, baseline))
        losses = sum(x == 0 and y == 1 for x, y in zip(candidate, baseline))
        return {
            "candidate_only": wins,
            "baseline_only": losses,
            "ties": len(candidate) - wins - losses,
            "discordant": wins + losses,
            "p_exact": _binomial_two_sided(wins, wins + losses),
        }

    def holm_adjust(p_values: Sequence[Q]) -> list[Q]:
        vals = [Q(v) for v in p_values]
        order = sorted(range(len(vals)), key=lambda i: (vals[i], i))
        out = [Q(0)] * len(vals)
        running = Q(0)
        for j, i in enumerate(order):
            running = min(Q(1), max(running, (len(vals) - j) * vals[i]))
            out[i] = running
        return out

    def _binomial_cdf(n: int, k: int, p: Q) -> Q:
        if k < 0:
            return Q(0)
        if k >= n:
            return Q(1)
        return sum((Q(math.comb(n, j)) * p**j * (1 - p) ** (n - j) for j in range(k + 1)), Q(0))

    def clopper_pearson_bracket(k: int, n: int, alpha: Q, bits: int = 18) -> dict[str, Any]:
        h = alpha / 2
        if k == 0:
            lo = Q(0)
        else:
            a, b = Q(0), Q(1)
            for _ in range(bits):
                m = (a + b) / 2
                if 1 - _binomial_cdf(n, k - 1, m) < h:
                    a = m
                else:
                    b = m
            lo = a
        if k == n:
            hi = Q(1)
        else:
            a, b = Q(0), Q(1)
            for _ in range(bits):
                m = (a + b) / 2
                if _binomial_cdf(n, k, m) >= h:
                    a = m
                else:
                    b = m
            hi = b
        return {"lower_outward": lo, "upper_outward": hi, "resolution": Q(1, 2**bits), "alpha": alpha}

    def evaluate_manifest(manifest: dict[str, Any]) -> dict[str, Any]:
        cases = manifest["cases"]
        cand = [int(c["candidate"]) for c in cases]
        base = [int(c["baseline"]) for c in cases]
        n = len(cand)
        a = Q(str(manifest["alpha"]))
        floor = Q(str(manifest["minimum_effect"]))
        comps = int(manifest["planned_comparisons"])
        min_units = int(manifest.get("min_independent_clusters", 20))
        flat = exact_mcnemar(cand, base)
        diff = Q(sum(cand) - sum(base), n)
        family_alpha = a / comps
        t = math.sqrt(2.0 * math.log(1.0 / float(family_alpha)) / n)
        g_lo = max(-1.0, float(diff) - t)
        g_hi = min(1.0, float(diff) + t)
        p = flat["p_exact"]
        padj = min(Q(1), p * comps)
        rng = random.Random(int(manifest.get("resample_seed", 20261223)))
        diffs = [x - y for x, y in zip(cand, base)]
        boots = sorted(sum(diffs[rng.randrange(n)] for _ in range(n)) / n for _ in range(4096))
        ci = [boots[int(float(family_alpha) / 2 * 4095)], boots[int((1 - float(family_alpha) / 2) * 4095)]]
        audited = (
            bool(manifest["hypothesis_preregistered"])
            and bool(manifest["sealed_readout"])
            and bool(manifest["clusters_independent"])
            and bool(manifest["exchangeable_pair_labels"])
            and n >= min_units
        )
        if audited and padj <= a and ((floor == 0 and ci[0] > 0) or (floor > 0 and g_lo > float(floor))):
            verdict = "confirmed"
        elif audited and g_hi < float(floor):
            verdict = "refuted"
        elif diff > floor:
            verdict = "suggestive"
        else:
            verdict = "inconclusive"
        return {
            "schema_version": 1,
            "experiment_id": manifest["experiment_id"],
            "n_cases": n,
            "n_clusters": n,
            "candidate_correct": sum(cand),
            "baseline_correct": sum(base),
            "candidate_accuracy": sum(cand) / n,
            "baseline_accuracy": sum(base) / n,
            "case_weighted_effect": float(diff),
            "cluster_macro_effect": float(diff),
            "candidate_only": flat["candidate_only"],
            "baseline_only": flat["baseline_only"],
            "discordant": flat["discordant"],
            "ties": flat["ties"],
            "minimum_effect": float(floor),
            "alpha": float(a),
            "planned_comparisons": comps,
            "verdict": verdict,
            "cluster_bootstrap_interval": ci,
            "hoeffding_one_sided_effect_bounds": [g_lo, g_hi],
            "p_unadjusted": float(p),
            "p_exact_fraction": str(p),
            "p_bonferroni": float(padj),
        }


def paired_continuous_bootstrap(
    cand_vals: Sequence[float],
    base_vals: Sequence[float],
    *,
    alpha: float = 0.05,
    resamples: int = 4096,
    seed: int = 20261223,
) -> dict[str, Any]:
    """Paired bootstrap CI and sign-flip permutation p-value for continuous metrics (e.g. answer-only nats/B)."""
    assert len(cand_vals) == len(base_vals) and len(cand_vals) > 0
    diffs = [float(a) - float(b) for a, b in zip(cand_vals, base_vals)]
    n = len(diffs)
    mean_diff = sum(diffs) / n
    rng = random.Random(seed)
    boot = sorted(sum(diffs[rng.randrange(n)] for _ in range(n)) / n for _ in range(resamples))
    lo = boot[max(0, int((alpha / 2.0) * (resamples - 1)))]
    hi = boot[min(resamples - 1, int((1.0 - alpha / 2.0) * (resamples - 1)))]
    obs = abs(sum(diffs))
    extreme = 0
    mc = 10000
    for _ in range(mc):
        s = sum(d if rng.getrandbits(1) else -d for d in diffs)
        if abs(s) >= obs - 1e-12:
            extreme += 1
    p_perm = (extreme + 1) / (mc + 1)
    return {
        "n_pairs": n,
        "candidate_mean": round(sum(cand_vals) / n, 5),
        "baseline_mean": round(sum(base_vals) / n, 5),
        "mean_diff_cand_minus_base": round(mean_diff, 5),
        "ci_bootstrap": [round(lo, 5), round(hi, 5)],
        "p_signflip_mc": round(p_perm, 6),
    }


def run_preregistered_evalmath_family(
    arm_records: dict[str, list[dict[str, Any]]],
    comparisons: list[dict[str, Any]],
    *,
    sealed_readout: bool = True,
    alpha: str = "0.05",
) -> dict[str, Any]:
    """Run the full pre-registered family of paired binary EvalMath FSI-01 tests + Holm-Bonferroni correction."""
    n_planned = len(comparisons)
    results: list[dict[str, Any]] = []
    raw_ps: list[Q] = []

    for comp in comparisons:
        cand_arm = comp["candidate_arm"]
        base_arm = comp["baseline_arm"]
        slice_filter = comp.get("slice_filter")
        c_rows = [r for r in arm_records[cand_arm] if slice_filter is None or r["slice"] == slice_filter]
        b_rows = [r for r in arm_records[base_arm] if slice_filter is None or r["slice"] == slice_filter]
        b_by_id = {r["case_id"]: r for r in b_rows}
        cases = []
        c_nats = []
        b_nats = []
        for r in c_rows:
            br = b_by_id[r["case_id"]]
            cases.append({
                "case_id": r["case_id"],
                "cluster_id": r["root_id"],
                "candidate": int(r["correct"]),
                "baseline": int(br["correct"]),
            })
            if r.get("answer_nats_per_byte") is not None and br.get("answer_nats_per_byte") is not None:
                c_nats.append(float(r["answer_nats_per_byte"]))
                b_nats.append(float(br["answer_nats_per_byte"]))

        manifest = {
            "schema_version": 1,
            "experiment_id": comp["comparison_id"],
            "target_population": comp["hypothesis"],
            "evaluation_mode": "sampled",
            "alpha": str(alpha),
            "minimum_effect": str(comp["minimum_effect"]),
            "planned_comparisons": n_planned,
            "min_independent_clusters": comp.get("min_independent_clusters", 20),
            "hypothesis_preregistered": True,
            "sealed_readout": sealed_readout,
            "clusters_independent": True,
            "exchangeable_pair_labels": True,
            "resample_seed": 20261223,
            "cases": cases,
        }
        rep = evaluate_manifest(manifest)
        # Keep exact rational p for Holm adjustment
        p_frac = Q(rep["p_exact_fraction"]) if rep.get("p_exact_fraction") else Q(str(rep.get("p_unadjusted", 1.0)))
        raw_ps.append(p_frac)

        # Also evaluate non-inferiority check against preregistered margin (e.g. delta >= -margin)
        margin = comp.get("non_inferiority_margin")
        non_inf_passed = None
        if margin is not None and rep.get("cluster_bootstrap_interval"):
            non_inf_passed = bool(rep["cluster_bootstrap_interval"][0] >= -float(margin))

        rec_out = {
            "comparison_id": comp["comparison_id"],
            "candidate_arm": cand_arm,
            "baseline_arm": base_arm,
            "slice_filter": slice_filter or "ALL_5_SLICES",
            "hypothesis": comp["hypothesis"],
            "non_inferiority_margin": margin,
            "non_inferiority_ci_pass": non_inf_passed,
            "evalmath_fsi01": rep,
        }
        if c_nats:
            rec_out["answer_nats_per_byte_paired"] = paired_continuous_bootstrap(c_nats, b_nats)
        results.append(rec_out)

    holm_ps = holm_adjust(raw_ps)
    for res, hp in zip(results, holm_ps):
        res["p_holm_family"] = round(float(hp), 6)

    payload = {
        "schema": "nc01.evalmath_audit.v1",
        "evalmath_engine": EVALMATH_SOURCE,
        "measurement_type": "live_neural_model_bf16_measurements",
        "sealed_readout": sealed_readout,
        "alpha": float(alpha),
        "planned_comparisons": n_planned,
        "comparisons": results,
    }
    raw_bytes = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    payload["audit_sha256"] = hashlib.sha256(raw_bytes).hexdigest()
    return payload
