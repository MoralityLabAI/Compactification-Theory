"""Stateful multi-turn CompactificationSession with environment-owned scoring and receipt sealing.

Every turn accepts a single JSON action object directing a mechanistic inspection, literature/
theorem lookup, direct model compactification operator, dev preview, or final candidate
submission. All MDL byte billing (including canonical zstd -19 symbolic code length),
forward evaluations, 8-slice Track D retention, Track C extrapolation, cross-bench handoff
gates, matched-budget baselines, dual-plane Pareto dominance, and Draft 2020-12 receipt
sealing are strictly environment-owned.
"""

from __future__ import annotations

import json
from typing import Any

from compactification_bench.literature import query_literature
from compactification_bench.operators import (
    CandidateState,
    TeacherBundle,
    build_teacher_bundle,
    evaluate_candidate_artifact,
    make_initial_candidate,
    op_activation_patch,
    op_cale_moe_backbone_carve,
    op_compact_expert_bank,
    op_compile_cyborg_primitive,
    op_encode_attention_codes,
    op_exact_token_factorize,
    op_inspect_dynamics_and_switches,
    op_inspect_spectrum_and_conditioning,
    op_protected_subspace_surgery,
    op_protected_svd_truncate,
    op_prune_and_chebyshev_outer_ffn,
    op_recurrent_quotient_reduce,
    op_set_conditioning_and_depth_precision,
    op_smt_compile_switch,
    op_sparsify_and_milp_inner_ffn,
)
from compactification_bench.scoring import (
    validate_receipt_schema,
    verify_receipt_sha256,
)

PROTOCOL_ID = "compactification-bench-v2.0"
REPORT_KEY = "compactification_bench"
DEFAULT_MAX_TURNS = 14
MAX_ACTION_BYTES = 16_384


def parse_json_action(raw: str) -> dict[str, Any] | None:
    """Parse a JSON object from model text (tolerating fenced ```json blocks)."""
    text = (raw or "").strip()
    if not text:
        return None
    if text.startswith("```"):
        lines = text.splitlines()
        if len(lines) >= 3 and lines[-1].strip().startswith("```"):
            text = "\n".join(lines[1:-1]).strip()
    try:
        obj = json.loads(text)
        return obj if isinstance(obj, dict) else None
    except json.JSONDecodeError:
        start = text.find("{")
        end = text.rfind("}")
        if 0 <= start < end:
            try:
                obj = json.loads(text[start : end + 1])
                return obj if isinstance(obj, dict) else None
            except json.JSONDecodeError:
                return None
        return None


def compute_rl_reward(receipt: dict[str, Any], interventions: list[str]) -> float:
    """Compute bounded [0.0, 1.0] RL reward strictly aligned with the Section 2.4 Verdict State Machine."""
    if not interventions or interventions == ["identity_uncompressed"]:
        return 0.0
    verdict = receipt["verdict"]["code"]
    if verdict == "INVALID_RUN":
        return 0.0

    dens = receipt["pareto_scoring"]["density_plane"]
    serv = receipt["pareto_scoring"]["serving_plane"]
    dhv_d = float(dens["delta_hypervolume"])
    dhv_s = float(serv["delta_hypervolume"])

    # Count passed blocking gates for smooth non-gaming diagnostics on failures
    tm = receipt["track_metrics"]
    hg = receipt["handoff_gates"]
    checks: list[bool] = [bool(tm["track_d_slice_retention"]["passed"])]
    if tm["track_a_purity"]["applicable"]:
        checks.append(bool(tm["track_a_purity"]["passed"]))
    if tm["track_b_cyborg"]["applicable"]:
        checks.append(bool(tm["track_b_cyborg"]["passed"]))
    if tm["track_c_trajectory_depth"]["applicable"]:
        checks.append(bool(tm["track_c_trajectory_depth"]["passed"]))
    for gname in ("agonist_observer", "constellation_packing", "mcp_deadline_fidelity"):
        if hg[gname]["blocking"]:
            checks.append(hg[gname]["status"] == "PASS")
    gate_frac = sum(1 for c in checks if c) / float(max(1, len(checks)))

    if verdict == "PROMOTE_BOTH":
        hv_bonus = min(1.0, (dhv_d + dhv_s) / 0.40)
        return round(min(1.0, 0.75 + 0.25 * hv_bonus), 6)
    if verdict in ("PROMOTE_DENSITY", "PROMOTE_SPEED"):
        hv_bonus = min(1.0, max(dhv_d, dhv_s) / 0.22)
        return round(min(0.73, 0.55 + 0.18 * hv_bonus), 6)
    if verdict == "HOLD_GATE_FAIL":
        return round(min(0.39, 0.22 + 0.16 * gate_frac), 6)
    # REJECT_DOMINATED
    mdl_ratio = float(receipt["byte_ledger"]["mdl_compression_ratio"])
    comp_prog = min(1.0, max(0.0, (mdl_ratio - 1.0) / 4.0))
    return round(min(0.14, 0.14 * gate_frac * comp_prog), 6)


class CompactificationSession:
    """Evaluator-owned episode state machine for one Compactification Bench research task."""

    def __init__(self, case: dict[str, Any]) -> None:
        self.case = dict(case)
        self.case_id = str(case["id"])
        self.family = str(case["family"])
        self.split = str(case["split"])
        self.seed = int(case["seed"])
        self.profile_name = str(case.get("profile_name", "workstation_16g"))
        self.max_turns = int(case.get("max_turns", DEFAULT_MAX_TURNS))

        self.bundle: TeacherBundle = build_teacher_bundle(
            task_id=self.case_id,
            family=self.family,
            seed=self.seed,
            profile_name=self.profile_name,
        )
        self.candidate: CandidateState = make_initial_candidate(self.bundle)

        self.turns_taken = 0
        self.done = False
        self.stop_reason = "running"
        self.invalid_actions = 0
        self.literature_queries = 0
        self.inspections_run = 0
        self.dev_evals_run = 0
        self.history: list[dict[str, Any]] = []
        self._final_receipt: dict[str, Any] | None = None

    def _compact_state(self) -> dict[str, Any]:
        return {
            "turn": self.turns_taken,
            "turns_remaining": max(0, self.max_turns - self.turns_taken),
            "declared_track": self.candidate.declared_track,
            "is_recurrent": self.bundle.is_recurrent,
            "interventions_applied": list(self.candidate.interventions),
            "inspections_run": self.inspections_run,
            "literature_queries": self.literature_queries,
            "done": self.done,
        }

    def step_json(self, raw_text: str) -> dict[str, Any]:
        """Execute one JSON action turn and return structured observation."""
        if self.done:
            return {"ok": False, "error": "session already finished", "state": self._compact_state()}

        self.turns_taken += 1
        action_obj = parse_json_action(raw_text)
        if action_obj is None or "action" not in action_obj:
            self.invalid_actions += 1
            obs = {
                "ok": False,
                "error": "invalid JSON action; expected object with 'action' key",
                "state": self._compact_state(),
            }
            if self.turns_taken >= self.max_turns:
                self.done = True
                self.stop_reason = "turn_limit"
            self.history.append({"turn": self.turns_taken, "action": None, "ok": False})
            return obs

        act = str(action_obj["action"]).strip()
        try:
            payload = self._dispatch(act, action_obj)
            ok = True
            err = None
        except Exception as ex:
            self.invalid_actions += 1
            payload = {}
            ok = False
            err = f"{type(ex).__name__}: {ex}"

        if not self.done and self.turns_taken >= self.max_turns:
            self.done = True
            self.stop_reason = "turn_limit"

        self.history.append({"turn": self.turns_taken, "action": act, "ok": ok})
        obs = {
            "ok": ok,
            "action": act,
            "result": payload,
            "state": self._compact_state(),
        }
        if err is not None:
            obs["error"] = err
        return obs

    def _dispatch(self, act: str, args: dict[str, Any]) -> dict[str, Any]:
        if act == "consult_theory_ledger":
            self.literature_queries += 1
            return query_literature(
                topic=args.get("topic"),
                track=args.get("track"),
                bridge=args.get("bridge"),
                limit=int(args.get("limit", 6)),
            )

        if act == "inspect_spectrum_and_conditioning":
            self.inspections_run += 1
            return op_inspect_spectrum_and_conditioning(self.bundle, self.candidate)

        if act == "inspect_dynamics_and_switches":
            self.inspections_run += 1
            return op_inspect_dynamics_and_switches(self.bundle, self.candidate)

        if act == "set_declared_track":
            tr = str(args.get("declared_track", ""))
            if tr not in ("A_WEIGHT_OPERATOR", "B_VISIT_COMPILED_CYBORG"):
                raise ValueError("declared_track must be A_WEIGHT_OPERATOR or B_VISIT_COMPILED_CYBORG")
            self.candidate.declared_track = tr
            return {"declared_track": tr}

        if act == "exact_token_factorize":
            return op_exact_token_factorize(
                self.bundle,
                self.candidate,
                fold_histogram=bool(args.get("fold_histogram", True)),
            )

        if act == "protected_svd_truncate":
            return op_protected_svd_truncate(
                self.bundle,
                self.candidate,
                rank_r=int(args.get("rank_r", 16)),
                method=str(args.get("method", "cgc01_protected_svd")),
            )

        if act == "protected_subspace_surgery":
            return op_protected_subspace_surgery(
                self.bundle,
                self.candidate,
                alpha=float(args.get("alpha", 1.0)),
            )

        if act == "prune_and_chebyshev_outer_ffn":
            return op_prune_and_chebyshev_outer_ffn(
                self.bundle,
                self.candidate,
                keep_units=int(args.get("keep_units", 24)),
                fold_chebyshev=bool(args.get("fold_chebyshev", True)),
                cheb_bound_r=float(args.get("cheb_bound_r", 4.0)),
            )

        if act == "sparsify_and_milp_inner_ffn":
            return op_sparsify_and_milp_inner_ffn(
                self.bundle,
                self.candidate,
                sparsity=float(args.get("sparsity", 0.80)),
                run_milp=bool(args.get("run_milp", True)),
                milp_error_budget=float(args.get("milp_error_budget", 0.08)),
            )

        if act == "encode_attention_codes":
            return op_encode_attention_codes(
                self.bundle,
                self.candidate,
                scheme=str(args.get("scheme", "lattice_2stage_early")),
            )

        if act == "activation_patch":
            self.inspections_run += 1
            return op_activation_patch(self.bundle, self.candidate)

        if act == "set_precision_schedule":
            return op_set_conditioning_and_depth_precision(
                self.bundle,
                self.candidate,
                early_bits=int(args.get("early_bits", 8)),
                late_bits=int(args.get("late_bits", 4)),
                recurrent_bits=int(args["recurrent_bits"]) if args.get("recurrent_bits") is not None else None,
                preserve_basin_bits=int(args["preserve_basin_bits"])
                if args.get("preserve_basin_bits") is not None
                else None,
            )

        if act == "recurrent_quotient_reduce":
            return op_recurrent_quotient_reduce(
                self.bundle,
                self.candidate,
                target_rank=int(args["target_rank"]) if args.get("target_rank") is not None else None,
            )

        if act == "compact_expert_bank":
            return op_compact_expert_bank(
                self.bundle,
                self.candidate,
                capacity_k=int(args["capacity_k"]) if args.get("capacity_k") is not None else None,
                method=str(args.get("method", "ebc01_hypergraph")),
            )

        if act == "cale_moe_backbone_carve":
            return op_cale_moe_backbone_carve(
                self.bundle,
                self.candidate,
                mode=str(args.get("mode", "core_3b")),
                ridge_frac=float(args.get("ridge_frac", 0.05)),
                enable_cross_layer_sharing=bool(args.get("enable_cross_layer_sharing", False)),
            )

        if act == "smt_compile_switch":
            return op_smt_compile_switch(self.bundle, self.candidate)

        if act == "compile_cyborg_primitive":
            return op_compile_cyborg_primitive(
                self.bundle,
                self.candidate,
                primitive_name=str(args.get("primitive_name", "")),
            )

        if act == "eval_dev":
            self.dev_evals_run += 1
            preview = evaluate_candidate_artifact(
                self.bundle,
                self.candidate,
                run_id=f"dev-{self.case_id}-t{self.turns_taken}",
                timestamp_utc="2026-12-23T00:00:00Z",
            )
            # Leak-free dev summary: do NOT reveal unexposed external sentinel individual scores before submit
            return {
                "mdl_compression_ratio": round(preview["byte_ledger"]["mdl_compression_ratio"], 3),
                "hbm_compression_ratio": round(preview["byte_ledger"]["hbm_compression_ratio"], 3),
                "symbolic_code_zstd_bytes": preview["byte_ledger"]["symbolic_code_zstd_bytes"],
                "b1_speedup": round(preview["serving_telemetry"]["batch_1"]["speedup_ratio"], 3),
                "bn_speedup": round(preview["serving_telemetry"]["batched_concurrency"]["speedup_ratio"], 3),
                "native_agg_score": round(preview["track_metrics"]["track_d_slice_retention"]["native_agg_score"], 4),
                "track_a_passed": preview["track_metrics"]["track_a_purity"]["passed"],
                "track_b_passed": preview["track_metrics"]["track_b_cyborg"]["passed"],
                "track_c_passed": preview["track_metrics"]["track_c_trajectory_depth"]["passed"],
                "agonist_gate": preview["handoff_gates"]["agonist_observer"]["status"],
                "constellation_gate": preview["handoff_gates"]["constellation_packing"]["status"],
                "mcp_gate": preview["handoff_gates"]["mcp_deadline_fidelity"]["status"],
            }

        if act == "submit_candidate":
            self._final_receipt = evaluate_candidate_artifact(
                self.bundle,
                self.candidate,
                run_id=f"cb-{self.case_id}-s{self.seed}",
                timestamp_utc="2026-12-23T00:00:00Z",
            )
            self.done = True
            self.stop_reason = "submitted"
            return {
                "verdict": self._final_receipt["verdict"],
                "admissible": self._final_receipt["pareto_scoring"]["admissible"],
                "receipt_sha256": self._final_receipt["receipt_sha256"],
                "mdl_compression_ratio": round(self._final_receipt["byte_ledger"]["mdl_compression_ratio"], 3),
                "hbm_compression_ratio": round(self._final_receipt["byte_ledger"]["hbm_compression_ratio"], 3),
                "b1_speedup": round(self._final_receipt["serving_telemetry"]["batch_1"]["speedup_ratio"], 3),
                "bn_speedup": round(
                    self._final_receipt["serving_telemetry"]["batched_concurrency"]["speedup_ratio"], 3
                ),
            }

        raise ValueError(f"unknown action: {act}")

    def result(self) -> dict[str, Any]:
        """Finalize and return complete evaluator-owned report including Draft 2020-12 receipt."""
        if self._final_receipt is None:
            self._final_receipt = evaluate_candidate_artifact(
                self.bundle,
                self.candidate,
                run_id=f"cb-{self.case_id}-s{self.seed}",
                timestamp_utc="2026-12-23T00:00:00Z",
            )
        receipt = self._final_receipt
        schema_errors = validate_receipt_schema(receipt)
        sha_ok = verify_receipt_sha256(receipt)
        integrity_pass = len(schema_errors) == 0 and sha_ok and receipt["verdict"]["code"] != "INVALID_RUN"
        primary_score = compute_rl_reward(receipt, self.candidate.interventions) if integrity_pass else 0.0

        verdict_code = receipt["verdict"]["code"]
        dens = receipt["pareto_scoring"]["density_plane"]
        serv = receipt["pareto_scoring"]["serving_plane"]
        tm = receipt["track_metrics"]
        hg = receipt["handoff_gates"]

        return {
            "protocol_id": PROTOCOL_ID,
            "case_id": self.case_id,
            "family": self.family,
            "split": self.split,
            "seed": self.seed,
            "primary_score": float(primary_score),
            "verdict_code": verdict_code,
            "verdict_reason": receipt["verdict"]["reason"],
            "admissible": bool(receipt["pareto_scoring"]["admissible"]),
            "integrity_pass": bool(integrity_pass),
            "schema_errors": schema_errors,
            "receipt_sha256_verified": bool(sha_ok),
            "promoted_both": verdict_code == "PROMOTE_BOTH",
            "promoted_any": verdict_code in ("PROMOTE_BOTH", "PROMOTE_DENSITY", "PROMOTE_SPEED"),
            "turns_taken": self.turns_taken,
            "invalid_actions": self.invalid_actions,
            "inspections_run": self.inspections_run,
            "literature_queries": self.literature_queries,
            "stop_reason": self.stop_reason,
            "mdl_compression_ratio": float(receipt["byte_ledger"]["mdl_compression_ratio"]),
            "hbm_compression_ratio": float(receipt["byte_ledger"]["hbm_compression_ratio"]),
            "symbolic_code_zstd_bytes": int(receipt["byte_ledger"]["symbolic_code_zstd_bytes"]),
            "b1_speedup": float(receipt["serving_telemetry"]["batch_1"]["speedup_ratio"]),
            "bn_speedup": float(receipt["serving_telemetry"]["batched_concurrency"]["speedup_ratio"]),
            "native_agg_score": float(tm["track_d_slice_retention"]["native_agg_score"]),
            "min_slice_delta": float(tm["track_d_slice_retention"]["min_slice_delta"]),
            "density_hull_margin": float(dens["convex_hull_margin"]),
            "density_delta_hv": float(dens["delta_hypervolume"]),
            "serving_hull_margin": float(serv["convex_hull_margin"]),
            "serving_delta_hv": float(serv["delta_hypervolume"]),
            "track_c_extrap_ratio": (
                float(tm["track_c_trajectory_depth"]["extrap_retention_ratio"])
                if tm["track_c_trajectory_depth"]["applicable"]
                else 1.0
            ),
            "agonist_delta_auroc": float(hg["agonist_observer"]["delta_auroc"]),
            "constellation_n_res": int(hg["constellation_packing"]["max_resident_instances"]),
            "constellation_scaling_eff": float(hg["constellation_packing"]["scaling_efficiency"]),
            "mcp_schema_pass_rate": float(hg["mcp_deadline_fidelity"]["schema_pass_rate"]),
            "receipt": receipt,
        }
