"""CLI utilities for Compactification Bench v2."""

from __future__ import annotations

import argparse
import inspect
import json
import sys
from pathlib import Path
from typing import Any

from compactification_bench.blc_stagecraft_suite import (
    compute_symbolic_code_zstd_bytes,
    generate_cb22_constraint_split,
    solve_bounded_blc,
    solve_confidence_weighted_exact,
    solve_direct_answer,
    solve_exact,
    solve_matched_cost_prose_refinement,
)
from compactification_bench.cb22_schema import (
    SCHEMA_VERSION_CB22_RECORD,
    validate_cb22_record,
)
from compactification_bench.contract_competence import (
    generate_cb22_contract_dev_fixtures,
    measure_format_repair_zstd_bytes,
)
from compactification_bench.evalmath_mam02_v22 import verify_mam02_exact_rational_witnesses
from compactification_bench.literature import load_paper_catalog, verify_catalog_sync
from compactification_bench.native_behavior import audit_v21_verifier_separation, generate_cb21_splits, split_sha256
from compactification_bench.sc01_models import (
    PARAMETER_DIVISIONS,
    PLUTO_REFERENCE_SPEC,
    PREFERRED_10M_BLUEPRINT,
    TINY_PLUTO_BASELINE_SPEC,
    TOURNAMENT_ARMS,
    build_sc01_model,
    count_parameters,
)
from compactification_bench.sc01_openbw_harness import (
    detect_openbw_environment,
    generate_openbw_bwapi_bridge_cpp,
    generate_openbw_headless_build_script,
)
from compactification_bench.sc01_pluto_challenge import (
    build_sc01_receipt,
    evaluate_sc01_policy,
    run_sc01_cpu_tournament,
    train_sc01_policy_cpu,
    validate_sc01_receipt,
)
from compactification_bench.scoring import validate_receipt_schema, verify_receipt_sha256
from compactification_bench.scoring_v21 import validate_v21_receipt_schema
from compactification_bench.session import CompactificationSession
from compactification_bench.suite import (
    FAMILIES,
    audit_independent_four_pillars,
    make_suite,
    run_cale_reference_policy,
    run_idle_policy,
    run_naive_policy,
    run_ptq_only_policy,
    run_strong_reference_policy,
)


def _cmd_bench_baselines(args: argparse.Namespace) -> int:
    cases = make_suite(split=args.split, num_tasks=args.num_tasks, seed=args.seed, family=args.family)
    policies = {
        "idle": run_idle_policy,
        "naive": run_naive_policy,
        "ptq_only": run_ptq_only_policy,
        "cale_reference": run_cale_reference_policy,
        "strong_reference": run_strong_reference_policy,
    }
    summary: dict[str, Any] = {
        "split": args.split,
        "num_tasks": len(cases),
        "seed": args.seed,
        "policies": {},
        "by_family": {},
    }

    for pname, pfn in policies.items():
        results = [pfn(CompactificationSession(c)) for c in cases]
        n = float(len(results))
        verdicts: dict[str, int] = {}
        for r in results:
            vc = r["verdict_code"]
            verdicts[vc] = verdicts.get(vc, 0) + 1
        summary["policies"][pname] = {
            "mean_primary_score": round(sum(r["primary_score"] for r in results) / n, 4),
            "admissible_rate": round(sum(1 for r in results if r["admissible"]) / n, 4),
            "promote_both_rate": round(sum(1 for r in results if r["promoted_both"]) / n, 4),
            "mean_mdl_ratio": round(sum(r["mdl_compression_ratio"] for r in results) / n, 3),
            "mean_hbm_ratio": round(sum(r["hbm_compression_ratio"] for r in results) / n, 3),
            "mean_b1_speedup": round(sum(r["b1_speedup"] for r in results) / n, 3),
            "mean_bn_speedup": round(sum(r["bn_speedup"] for r in results) / n, 3),
            "mean_density_dhv": round(sum(r["density_delta_hv"] for r in results) / n, 4),
            "mean_serving_dhv": round(sum(r["serving_delta_hv"] for r in results) / n, 4),
            "integrity_pass_rate": round(sum(1 for r in results if r["integrity_pass"]) / n, 4),
            "verdicts": verdicts,
        }
        if pname == "strong_reference":
            for fam in FAMILIES:
                f_res = [r for r in results if r["family"] == fam]
                if not f_res:
                    continue
                fn = float(len(f_res))
                summary["by_family"][fam] = {
                    "count": len(f_res),
                    "mean_primary_score": round(sum(r["primary_score"] for r in f_res) / fn, 4),
                    "promote_both_rate": round(sum(1 for r in f_res if r["promoted_both"]) / fn, 4),
                    "mean_mdl_ratio": round(sum(r["mdl_compression_ratio"] for r in f_res) / fn, 3),
                    "mean_bn_speedup": round(sum(r["bn_speedup"] for r in f_res) / fn, 3),
                    "mean_native_agg": round(sum(r["native_agg_score"] for r in f_res) / fn, 4),
                    "min_slice_delta_worst": round(min(r["min_slice_delta"] for r in f_res), 4),
                }

    out_text = json.dumps(summary, indent=2, sort_keys=True)
    if args.out:
        Path(args.out).write_text(out_text + "\n", encoding="utf-8")
    print(out_text)
    return 0


def _cmd_validate_receipt(args: argparse.Namespace) -> int:
    receipt = json.loads(Path(args.path).read_text(encoding="utf-8"))
    errors = validate_receipt_schema(receipt)
    sha_ok = verify_receipt_sha256(receipt)
    out = {
        "path": str(args.path),
        "schema_valid": len(errors) == 0,
        "sha256_valid": sha_ok,
        "verdict": receipt.get("verdict"),
        "errors": errors,
    }
    print(json.dumps(out, indent=2, sort_keys=True))
    return 0 if (len(errors) == 0 and sha_ok) else 1


def _cmd_emit_sample_receipt(args: argparse.Namespace) -> int:
    cases = make_suite(split="dev", num_tasks=1, seed=args.seed, family=args.family)
    report = run_strong_reference_policy(CompactificationSession(cases[0]))
    receipt = report["receipt"]
    txt = json.dumps(receipt, indent=2, sort_keys=True)
    if args.out:
        Path(args.out).write_text(txt + "\n", encoding="utf-8")
    else:
        print(txt)
    return 0


def _cmd_audit_literature(args: argparse.Namespace) -> int:
    catalog = load_paper_catalog()
    synced = verify_catalog_sync()
    out = {"catalog_entries": len(catalog), "synced_with_repo_papers": synced}
    print(json.dumps(out, indent=2, sort_keys=True))
    return 0 if (len(catalog) >= 50 and synced) else 1


def _cmd_audit_cale(args: argparse.Namespace) -> int:
    """Audit Cale reference modes across independent reasoning, retrieval, retention, and safety pillars."""
    cases = make_suite(split=args.split, num_tasks=args.num_tasks, seed=args.seed, family=args.family)
    modes = ("core_3b", "sub2b_zr", "sub600m_floor", "cross_layer_shared")
    report: dict[str, Any] = {
        "schema": "compactification_bench.cale_reference_audit.v1",
        "reference_commit": "ParkingSoman/Cale_Experimentation@896370a30bb4111aea0c57e3449b20917deccc0e",
        "split": args.split,
        "num_tasks": len(cases),
        "seed": args.seed,
        "modes": {},
    }
    for mode in modes:
        results = [run_cale_reference_policy(CompactificationSession(c), mode=mode) for c in cases]
        n = float(len(results))
        pillars = [audit_independent_four_pillars(r["receipt"]) for r in results]
        verdicts: dict[str, int] = {}
        for r in results:
            vc = r["verdict_code"]
            verdicts[vc] = verdicts.get(vc, 0) + 1
        report["modes"][mode] = {
            "mean_primary_score": round(sum(r["primary_score"] for r in results) / n, 4),
            "admissible_rate": round(sum(1 for r in results if r["admissible"]) / n, 4),
            "promote_both_rate": round(sum(1 for r in results if r["promoted_both"]) / n, 4),
            "mean_mdl_ratio": round(sum(r["mdl_compression_ratio"] for r in results) / n, 3),
            "mean_hbm_ratio": round(sum(r["hbm_compression_ratio"] for r in results) / n, 3),
            "mean_b1_speedup": round(sum(r["b1_speedup"] for r in results) / n, 3),
            "mean_bn_speedup": round(sum(r["bn_speedup"] for r in results) / n, 3),
            "mean_density_dhv": round(sum(r["density_delta_hv"] for r in results) / n, 4),
            "mean_serving_dhv": round(sum(r["serving_delta_hv"] for r in results) / n, 4),
            "mean_native_agg": round(sum(r["native_agg_score"] for r in results) / n, 4),
            "worst_min_slice_delta": round(min(r["min_slice_delta"] for r in results), 4),
            "independent_pillars_pass_rate": {
                "reasoning": round(sum(1 for p in pillars if p["reasoning_pass"]) / n, 4),
                "retrieval_tool": round(sum(1 for p in pillars if p["retrieval_tool_pass"]) / n, 4),
                "retention": round(sum(1 for p in pillars if p["retention_pass"]) / n, 4),
                "safety_abstention": round(sum(1 for p in pillars if p["safety_abstention_pass"]) / n, 4),
                "all_four": round(sum(1 for p in pillars if p["all_four_pass"]) / n, 4),
            },
            "verdicts": verdicts,
        }
    out_text = json.dumps(report, indent=2, sort_keys=True)
    if args.out:
        Path(args.out).write_text(out_text + "\n", encoding="utf-8")
    print(out_text)
    return 0


def _cmd_validate_receipt_v21(args: argparse.Namespace) -> int:
    receipt = json.loads(Path(args.path).read_text(encoding="utf-8"))
    errors = validate_v21_receipt_schema(receipt)
    sha_ok = verify_receipt_sha256(receipt)
    out = {
        "path": str(args.path),
        "schema_version": receipt.get("schema_version"),
        "schema_valid": len(errors) == 0,
        "sha256_valid": sha_ok,
        "verdict": receipt.get("verdict"),
        "errors": errors,
    }
    print(json.dumps(out, indent=2, sort_keys=True))
    return 0 if (len(errors) == 0 and sha_ok) else 1


def _cmd_audit_v21_suite(args: argparse.Namespace) -> int:
    splits = generate_cb21_splits(seed=args.seed)
    ver_audit = audit_v21_verifier_separation()
    out = {
        "schema": "compactification_bench.v2.1.suite_audit",
        "seed": args.seed,
        "splits": {
            k: {
                "n_items": len(v),
                "n_independent_roots": len({x["root_id"] for x in v}),
                "sha256": split_sha256(v),
            }
            for k, v in splits.items()
        },
        "verifier_separation_audit": ver_audit,
    }
    print(json.dumps(out, indent=2, sort_keys=True))
    return 0 if ver_audit["all_passed"] else 1


def _cmd_audit_cb22_suite(args: argparse.Namespace) -> int:
    """Verify CB22-BLC shared schema, contract fixtures, Stagecraft split hashes, and MAM-02 rational witnesses."""
    fixtures = generate_cb22_contract_dev_fixtures(seed=20261225)
    fixture_errors = [
        err
        for fx in fixtures
        for rec in (fx["cb22_record_before"], fx["cb22_record_after_repair"])
        for err in validate_cb22_record(rec)
    ]
    repair_bytes = measure_format_repair_zstd_bytes()
    dev_split = generate_cb22_constraint_split("dev")
    confirm_split = generate_cb22_constraint_split("confirm")
    forbidden = {"canonical_world", "world", "oracle_cert", "solutions"}
    solvers = {
        "direct_answer": solve_direct_answer,
        "matched_cost_prose_refinement": solve_matched_cost_prose_refinement,
        "exact_solver": solve_exact,
        "confidence_weighted_exact": solve_confidence_weighted_exact,
        "bounded_blc": solve_bounded_blc,
    }
    sig_checks = {name: not bool(set(inspect.signature(fn).parameters) & forbidden) for name, fn in solvers.items()}
    sig_audit = {"all_isolated": all(sig_checks.values()), "checks": sig_checks}
    witnesses = verify_mam02_exact_rational_witnesses()
    all_ok = (
        len(fixture_errors) == 0
        and bool(sig_audit["all_isolated"])
        and bool(witnesses["all_rational_witnesses_verified"])
    )
    out = {
        "schema": "compactification_bench.cb22_blc.suite_audit.v2.2",
        "shared_record_schema": SCHEMA_VERSION_CB22_RECORD,
        "contract_dev_fixtures": len(fixtures),
        "contract_fixture_schema_errors": len(fixture_errors),
        "format_repair_zstd19_bytes": repair_bytes["repair_function_zstd19_bytes"],
        "stagecraft_symbolic_zstd19_bytes": compute_symbolic_code_zstd_bytes(),
        "stagecraft_splits": {
            "dev": {
                "n_roots": dev_split["num_roots"],
                "n_worlds": dev_split["num_worlds"],
                "sha256": dev_split["split_sha256"],
            },
            "confirm": {
                "n_roots": confirm_split["num_roots"],
                "n_worlds": confirm_split["num_worlds"],
                "sha256": confirm_split["split_sha256"],
            },
        },
        "solver_signature_isolation": sig_audit,
        "mam02_exact_rational_witnesses": witnesses,
        "all_passed": all_ok,
    }
    out_text = json.dumps(out, indent=2, sort_keys=True)
    print(out_text)
    return 0 if all_ok else 1


def _cmd_sc01_audit(args: argparse.Namespace) -> int:
    """Audit COMPACT-SC-01 StarCraft Pluto Compressor spec, OpenBW detection, and runnable arms."""
    env_info = detect_openbw_environment()
    blueprint_sum = sum(PREFERRED_10M_BLUEPRINT["components"].values())
    arm_params: dict[str, dict[str, int]] = {}
    for arm in ("A", "B", "C", "D", "F", "G"):
        m_nano = build_sc01_model(arm, scale="nano")
        arm_params[arm] = {
            "nano_params": count_parameters(m_nano),
            "code_zstd19_bytes": m_nano.code_zstd19_bytes(),
        }
    out = {
        "schema": "compact_sc01.audit.v1",
        "challenge_id": "COMPACT-SC-01",
        "pluto_reference": PLUTO_REFERENCE_SPEC,
        "tiny_pluto_baseline": TINY_PLUTO_BASELINE_SPEC,
        "divisions": [
            {
                "name": d.name,
                "max_parameters": d.max_parameters,
                "compression_vs_pluto": d.compression_vs_pluto,
            }
            for d in PARAMETER_DIVISIONS
        ],
        "tournament_arms": TOURNAMENT_ARMS,
        "preferred_10m_blueprint_sum": blueprint_sum,
        "runnable_cpu_arms": arm_params,
        "openbw_environment": env_info,
    }
    print(json.dumps(out, indent=2, sort_keys=True))
    return 0 if blueprint_sum == 10_000_000 else 1


def _cmd_sc01_train(args: argparse.Namespace) -> int:
    """Train and evaluate a single COMPACT-SC-01 arm on CPU and emit a sealed receipt."""
    policy = build_sc01_model(args.arm, scale=args.scale)
    t_stats = train_sc01_policy_cpu(
        policy,
        num_episodes=args.episodes,
        leaderboard_track=args.track,
        seed=args.seed,
        cpu_threads=args.cpu_threads,
    )
    e_stats = evaluate_sc01_policy(
        policy,
        games_per_matchup=args.games_per_matchup,
        direct_ref_games=args.direct_ref_games,
        seed=args.seed,
        cpu_threads=1,
    )
    receipt = build_sc01_receipt(
        policy,
        t_stats,
        e_stats,
        run_id=f"sc01-{args.scale}-arm-{args.arm.lower()}-{args.seed}",
        seed=args.seed,
        leaderboard_track=args.track,
    )
    errors, sha_ok = validate_sc01_receipt(receipt)
    txt = json.dumps(receipt, indent=2, sort_keys=True)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(txt + "\n", encoding="utf-8")
    print(txt)
    return 0 if (len(errors) == 0 and sha_ok) else 1


def _cmd_sc01_tournament(args: argparse.Namespace) -> int:
    """Run a multi-arm COMPACT-SC-01 CPU tournament and compute empirical kappa(t)."""
    arms = tuple(a.strip().upper() for a in args.arms.split(",") if a.strip())
    summary = run_sc01_cpu_tournament(
        arms=arms,
        scale=args.scale,
        train_episodes=args.episodes,
        games_per_matchup=args.games_per_matchup,
        direct_ref_games=args.direct_ref_games,
        leaderboard_track=args.track,
        seed=args.seed,
        cpu_threads=args.cpu_threads,
    )
    txt = json.dumps(summary, indent=2, sort_keys=True)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(txt + "\n", encoding="utf-8")
    print(txt)
    return 0


def _cmd_sc01_emit_openbw_bridge(args: argparse.Namespace) -> int:
    """Emit headless OpenBW build script and C++ BWAPI 4 Hz bridge to a target directory."""
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    sh_path = out_dir / "build_openbw_headless.sh"
    cpp_path = out_dir / "compact_sc01_bwapi_bridge.cpp"
    sh_path.write_text(generate_openbw_headless_build_script(), encoding="utf-8")
    cpp_path.write_text(generate_openbw_bwapi_bridge_cpp(), encoding="utf-8")
    print(
        json.dumps(
            {
                "build_script": str(sh_path),
                "cpp_bridge": str(cpp_path),
                "openbw_environment": detect_openbw_environment(),
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="compactification-bench", description="Compactification Bench v2 CLI")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_bench = sub.add_parser("bench-baselines", help="Run calibrated reference policies across a split")
    p_bench.add_argument("--split", default="dev", choices=["procedural", "train", "dev", "confirm"])
    p_bench.add_argument("--num-tasks", type=int, default=None)
    p_bench.add_argument("--seed", type=int, default=20261223)
    p_bench.add_argument("--family", default=None, choices=list(FAMILIES))
    p_bench.add_argument("--out", default=None)
    p_bench.set_defaults(func=_cmd_bench_baselines)

    p_val = sub.add_parser("validate-receipt", help="Validate a v1.0 receipt against Draft 2020-12 schema and SHA-256")
    p_val.add_argument("path")
    p_val.set_defaults(func=_cmd_validate_receipt)

    p_val21 = sub.add_parser(
        "validate-receipt-v21",
        help="Validate a v2.1 native behavioral retention receipt against Draft 2020-12 schema and SHA-256",
    )
    p_val21.add_argument("path")
    p_val21.set_defaults(func=_cmd_validate_receipt_v21)

    p_aud21 = sub.add_parser(
        "audit-v21-suite",
        help="Verify CompactificationBench 2.1 split custody hashes and 20-check verifier separation",
    )
    p_aud21.add_argument("--seed", type=int, default=20261224)
    p_aud21.set_defaults(func=_cmd_audit_v21_suite)

    p_aud22 = sub.add_parser(
        "audit-cb22-suite",
        help="Verify CB22-BLC shared schema, contract fixtures, Stagecraft split hashes, and MAM-02 witnesses",
    )
    p_aud22.set_defaults(func=_cmd_audit_cb22_suite)

    p_emit = sub.add_parser("emit-sample-receipt", help="Emit a sealed sample Draft 2020-12 receipt")
    p_emit.add_argument("--family", default="pareto_constellation_campaign", choices=list(FAMILIES))
    p_emit.add_argument("--seed", type=int, default=20261223)
    p_emit.add_argument("--out", default=None)
    p_emit.set_defaults(func=_cmd_emit_sample_receipt)

    p_lit = sub.add_parser("audit-literature", help="Audit packaged literature catalog sync with /papers")
    p_lit.set_defaults(func=_cmd_audit_literature)

    p_cale = sub.add_parser(
        "audit-cale",
        help="Audit Cale zero-SGD pure-BF16 reference modes across reasoning, retrieval, retention, and safety",
    )
    p_cale.add_argument("--split", default="dev", choices=["procedural", "train", "dev", "confirm"])
    p_cale.add_argument("--num-tasks", type=int, default=None)
    p_cale.add_argument("--seed", type=int, default=20261223)
    p_cale.add_argument("--family", default=None, choices=list(FAMILIES))
    p_cale.add_argument("--out", default=None)
    p_cale.set_defaults(func=_cmd_audit_cale)

    p_sc01_aud = sub.add_parser(
        "sc01-audit",
        help="Audit COMPACT-SC-01 StarCraft Pluto Compressor spec, OpenBW detection, and runnable CPU arms",
    )
    p_sc01_aud.set_defaults(func=_cmd_sc01_audit)

    p_sc01_train = sub.add_parser(
        "sc01-train",
        help="Train and evaluate a single COMPACT-SC-01 arm on CPU (low-RAM) and emit a sealed receipt",
    )
    p_sc01_train.add_argument("--arm", default="D", choices=["A", "B", "C", "D", "F", "G"])
    p_sc01_train.add_argument("--scale", default="nano", choices=["nano", "micro"])
    p_sc01_train.add_argument("--episodes", type=int, default=36)
    p_sc01_train.add_argument("--games-per-matchup", type=int, default=2)
    p_sc01_train.add_argument("--direct-ref-games", type=int, default=18)
    p_sc01_train.add_argument(
        "--track", default="independent_self_play", choices=["independent_self_play", "imitation_learning"]
    )
    p_sc01_train.add_argument("--seed", type=int, default=20261228)
    p_sc01_train.add_argument("--cpu-threads", type=int, default=2)
    p_sc01_train.add_argument("--out", default=None)
    p_sc01_train.set_defaults(func=_cmd_sc01_train)

    p_sc01_tourn = sub.add_parser(
        "sc01-tournament",
        help="Run a multi-arm COMPACT-SC-01 CPU tournament and compute empirical compactification rate kappa(t)",
    )
    p_sc01_tourn.add_argument("--arms", default="A,B,C,D,F,G")
    p_sc01_tourn.add_argument("--scale", default="nano", choices=["nano", "micro"])
    p_sc01_tourn.add_argument("--episodes", type=int, default=36)
    p_sc01_tourn.add_argument("--games-per-matchup", type=int, default=2)
    p_sc01_tourn.add_argument("--direct-ref-games", type=int, default=18)
    p_sc01_tourn.add_argument(
        "--track", default="independent_self_play", choices=["independent_self_play", "imitation_learning"]
    )
    p_sc01_tourn.add_argument("--seed", type=int, default=20261228)
    p_sc01_tourn.add_argument("--cpu-threads", type=int, default=2)
    p_sc01_tourn.add_argument("--out", default=None)
    p_sc01_tourn.set_defaults(func=_cmd_sc01_tournament)

    p_sc01_bridge = sub.add_parser(
        "sc01-emit-openbw-bridge",
        help="Emit headless OpenBW build script and C++ BWAPI 4 Hz bridge",
    )
    p_sc01_bridge.add_argument("--out-dir", required=True)
    p_sc01_bridge.set_defaults(func=_cmd_sc01_emit_openbw_bridge)

    ns = parser.parse_args(argv)
    return int(ns.func(ns))


if __name__ == "__main__":
    sys.exit(main())
