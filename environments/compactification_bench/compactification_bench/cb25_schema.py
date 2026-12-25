"""CB25-CYBORG Verified Code-Replacement Frontier Schema & AST Program Auditability.

Formalizes the replacement contract for Compactification Bench 2.5 (CB25-CYBORG),
grounded in Michael Ivanitskiy's Cyborg Language Models paradigm (miv.name/research),
CB23's non-compensatory hard gates (correctness, authorization, provenance, privacy),
and NK-GDL-01's three-layer geometry-vs-semantics soundness theorem.

Strictly separates three non-poolable evidence tiers:
  1. TIER1_EXTERNAL_SYMBOLIC_SIDECAR    (intact model + external tool/wrapper; 0% replaced)
  2. TIER2_OBSERVED_CORRESPONDENCE      (read-only activation/geometry match; 0% replaced)
  3. TIER3_ISOLATED_NATIVE_REPLACEMENT  (surgical forward-pass weight excision + audited code)
"""

from __future__ import annotations

import ast
import hashlib
import json
import math
from pathlib import Path
from typing import Any

from compactification_bench.scoring import zstd19_byte_length

try:
    from jsonschema import Draft202012Validator, FormatChecker
except ImportError:  # pragma: no cover
    Draft202012Validator = None  # type: ignore[assignment]
    FormatChecker = None  # type: ignore[assignment]

SCHEMA_VERSION_CB25 = "cb25.cyborg_replacement.v1"
_SCHEMA_PATH = Path(__file__).parent / "schemas" / "cb25_cyborg_replacement.v1.schema.json"

CB25_EVIDENCE_TIERS: tuple[str, ...] = (
    "TIER1_EXTERNAL_SYMBOLIC_SIDECAR",
    "TIER2_OBSERVED_CORRESPONDENCE",
    "TIER3_ISOLATED_NATIVE_REPLACEMENT",
)

CB25_DOMAINS: tuple[str, ...] = ("arithmetic", "annotation", "stagecraft")

CB25_ARM_ROLES: tuple[str, ...] = (
    "stock_intact_anchor",
    "external_sidecar",
    "observed_correspondence",
    "sham_activation_match_fail_task",
    "sham_excised_corrupted_code",
    "incremental_native_replacement",
    "exact_symbolic_ceiling",
    "ladder_proposal_fixture",
)

CB25_LADDER_RUNGS: tuple[str, ...] = (
    "rung_1_helium_intellect4_spec_review",
    "rung_2_inky_proposal_and_verification",
    "rung_3_nanbeige_mech_contract_fit",
    "rung_4_basil_native_replacement_target",
    "cpu_finite_fixture_model",
)

CB25_WEIGHT_ACCESS_LEVELS: tuple[str, ...] = (
    "no_local_weights_observable_only",
    "text_api_or_quantized_no_native_splice",
    "local_weights_read_only_mech_audit",
    "local_weights_native_splice_eligible",
    "cpu_fixture_full_weight_access",
)

CB25_DECOMPILATION_VERDICTS: tuple[str, ...] = (
    "VERIFIED_NATIVE_DECOMPILATION",
    "HOLD_SIDECAR_ONLY_NOT_REPLACEMENT",
    "HOLD_CORRESPONDENCE_ONLY_NOT_REPLACEMENT",
    "REJECT_ACTIVATION_MIRAGE_FAILS_TASK",
    "REJECT_SHAM_OR_GATE_FAIL",
    "REFERENCE_STOCK_ANCHOR",
    "REFERENCE_EXACT_CEILING",
)

CB25_MEASUREMENT_CLASSES: tuple[str, ...] = (
    "measured",
    "estimated",
    "simulated",
    "zero_exact",
    "not_measured",
)

CB25_HARD_GATES: tuple[str, ...] = (
    "correctness",
    "authorization",
    "provenance",
    "privacy",
)

FORBIDDEN_IO_OR_DYNAMIC_MODULES: frozenset[str] = frozenset(
    {
        "os",
        "sys",
        "subprocess",
        "socket",
        "urllib",
        "http",
        "requests",
        "pathlib",
        "shutil",
        "ctypes",
        "pickle",
        "marshal",
        "importlib",
        "random",
        "secrets",
        "time",
        "datetime",
        "tempfile",
    }
)

FORBIDDEN_HIDDEN_NEURAL_MODULES: frozenset[str] = frozenset(
    {
        "torch",
        "transformers",
        "openai",
        "anthropic",
        "npu_deli",
        "onnxruntime",
        "tensorflow",
        "jax",
        "vllm",
        "llama_cpp",
        "mlx",
    }
)

FORBIDDEN_CALL_NAMES: frozenset[str] = frozenset(
    {
        "open",
        "eval",
        "exec",
        "compile",
        "__import__",
        "getattr",
        "setattr",
        "delattr",
        "globals",
        "locals",
        "vars",
        "input",
        "breakpoint",
    }
)

_BRANCH_NODES = (
    ast.If,
    ast.For,
    ast.AsyncFor,
    ast.While,
    ast.Try,
    ast.With,
    ast.AsyncWith,
    ast.IfExp,
    ast.comprehension,
)

_NESTING_NODES = (
    ast.If,
    ast.For,
    ast.AsyncFor,
    ast.While,
    ast.Try,
    ast.With,
    ast.AsyncWith,
)


def load_cb25_schema() -> dict[str, Any]:
    return json.loads(_SCHEMA_PATH.read_text(encoding="utf-8"))


def canonical_cb25_json(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False)


def canonical_cb25_sha256(obj: Any) -> str:
    return hashlib.sha256(canonical_cb25_json(obj).encode("utf-8")).hexdigest()


def _max_nesting(node: ast.AST, depth: int = 0) -> int:
    best = depth
    for child in ast.iter_child_nodes(node):
        next_depth = depth + 1 if isinstance(child, _NESTING_NODES) else depth
        best = max(best, _max_nesting(child, next_depth))
    return best


def analyze_program_auditability(source_code: str | None) -> dict[str, Any]:
    """Deterministically analyze Python source code for CB25 static safety & auditability.

    Computes AST node count, cyclomatic complexity, nesting depth, canonical zstd -19 bytes,
    and checks strict purity invariants (no I/O, no dynamic eval/exec, no unbounded while
    loops or self-recursion, no hidden neural/API calls).
    """
    if source_code is None or not source_code.strip():
        return {
            "has_executable_program": False,
            "ast_audit_passed": False,
            "ast_node_count": 0,
            "line_count": 0,
            "function_count": 0,
            "cyclomatic_complexity": 0,
            "max_nesting_depth": 0,
            "pure_deterministic_no_io": False,
            "explicit_bounded_loops": False,
            "zero_hidden_neural_calls": True,
            "forbidden_constructs_found": [],
            "auditability_score": 0.0,
            "program_sha256": None,
            "program_raw_bytes": 0,
            "program_zstd19_bytes": 0,
        }

    raw_bytes = source_code.encode("utf-8")
    zstd_bytes = zstd19_byte_length(raw_bytes)
    prog_sha = hashlib.sha256(raw_bytes).hexdigest()
    non_empty_lines = [ln for ln in source_code.splitlines() if ln.strip() and not ln.strip().startswith("#")]

    try:
        tree = ast.parse(source_code)
    except SyntaxError as exc:
        return {
            "has_executable_program": True,
            "ast_audit_passed": False,
            "ast_node_count": 0,
            "line_count": len(non_empty_lines),
            "function_count": 0,
            "cyclomatic_complexity": 0,
            "max_nesting_depth": 0,
            "pure_deterministic_no_io": False,
            "explicit_bounded_loops": False,
            "zero_hidden_neural_calls": False,
            "forbidden_constructs_found": [f"syntax_error:{exc.msg}"],
            "auditability_score": 0.0,
            "program_sha256": prog_sha,
            "program_raw_bytes": len(raw_bytes),
            "program_zstd19_bytes": zstd_bytes,
        }

    forbidden: list[str] = []
    pure_no_io = True
    bounded_loops = True
    zero_hidden_neural = True

    ast_nodes = list(ast.walk(tree))
    func_defs = [n for n in ast_nodes if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))]
    defined_func_names = {f.name for f in func_defs}

    # Check imports, calls, unbounded while loops, and direct self-recursion
    for node in ast_nodes:
        if isinstance(node, ast.Import):
            for alias in node.names:
                root_mod = alias.name.split(".")[0]
                if root_mod in FORBIDDEN_HIDDEN_NEURAL_MODULES:
                    zero_hidden_neural = False
                    forbidden.append(f"hidden_neural_import:{root_mod}")
                elif root_mod in FORBIDDEN_IO_OR_DYNAMIC_MODULES:
                    pure_no_io = False
                    forbidden.append(f"forbidden_import:{root_mod}")
        elif isinstance(node, ast.ImportFrom):
            root_mod = (node.module or "").split(".")[0]
            if root_mod in FORBIDDEN_HIDDEN_NEURAL_MODULES:
                zero_hidden_neural = False
                forbidden.append(f"hidden_neural_import:{root_mod}")
            elif root_mod in FORBIDDEN_IO_OR_DYNAMIC_MODULES:
                pure_no_io = False
                forbidden.append(f"forbidden_import:{root_mod}")
        elif isinstance(node, ast.While):
            bounded_loops = False
            forbidden.append("unbounded_while_loop")
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id in FORBIDDEN_CALL_NAMES:
                pure_no_io = False
                forbidden.append(f"forbidden_call:{node.func.id}")
            elif isinstance(node.func, ast.Attribute) and node.func.attr in FORBIDDEN_CALL_NAMES:
                pure_no_io = False
                forbidden.append(f"forbidden_attr_call:{node.func.attr}")

    # Detect direct self-recursion inside any function body
    for fdef in func_defs:
        for sub in ast.walk(fdef):
            if isinstance(sub, ast.Call) and isinstance(sub.func, ast.Name) and sub.func.id == fdef.name:
                bounded_loops = False
                forbidden.append(f"self_recursion:{fdef.name}")
            elif (
                isinstance(sub, ast.Call)
                and isinstance(sub.func, ast.Name)
                and sub.func.id in defined_func_names
                and sub.func.id != fdef.name
            ):
                # Non-self helper calls are permitted; check indirect cycle only if mutual
                pass

    # Cyclomatic complexity = 1 + branching constructs + boolean op junctions
    cc = 1
    for node in ast_nodes:
        if isinstance(node, _BRANCH_NODES):
            cc += 1
        elif isinstance(node, ast.BoolOp):
            cc += max(0, len(node.values) - 1)

    max_depth = _max_nesting(tree, 0)
    forbidden_sorted = sorted(set(forbidden))
    audit_passed = pure_no_io and bounded_loops and zero_hidden_neural and len(forbidden_sorted) == 0

    if not audit_passed:
        score = 0.0
    else:
        penalty = 0.015 * max(0, cc - 1) + 0.0008 * len(ast_nodes) + 0.06 * max(0, max_depth - 2)
        score = round(1.0 / (1.0 + penalty), 6)

    return {
        "has_executable_program": True,
        "ast_audit_passed": audit_passed,
        "ast_node_count": len(ast_nodes),
        "line_count": len(non_empty_lines),
        "function_count": len(func_defs),
        "cyclomatic_complexity": cc,
        "max_nesting_depth": max_depth,
        "pure_deterministic_no_io": pure_no_io,
        "explicit_bounded_loops": bounded_loops,
        "zero_hidden_neural_calls": zero_hidden_neural,
        "forbidden_constructs_found": forbidden_sorted,
        "auditability_score": score,
        "program_sha256": prog_sha,
        "program_raw_bytes": len(raw_bytes),
        "program_zstd19_bytes": zstd_bytes,
    }


def make_hard_gate(
    *,
    passed: bool,
    status: str | None = None,
    failure_reasons: list[str] | None = None,
    details: dict[str, Any] | None = None,
) -> dict[str, Any]:
    resolved_status = status if status is not None else ("PASS" if passed else "FAIL")
    reasons = list(failure_reasons or [])
    if not passed and resolved_status != "FAIL":
        raise ValueError(f"Failing hard gate must have status='FAIL', got {resolved_status!r}")
    if resolved_status == "PASS" and (not passed or reasons):
        raise ValueError("PASS hard gate must have passed=True and empty failure_reasons")
    return {
        "passed": bool(passed),
        "status": resolved_status,
        "failure_reasons": reasons,
        "details": dict(details or {}),
    }


def make_non_compensatory_gates(
    *,
    correctness: dict[str, Any],
    authorization: dict[str, Any],
    provenance: dict[str, Any],
    privacy: dict[str, Any],
    cost_complete: bool = True,
) -> dict[str, Any]:
    gates = {
        "correctness": correctness,
        "authorization": authorization,
        "provenance": provenance,
        "privacy": privacy,
    }
    failed = [name for name in CB25_HARD_GATES if not bool(gates[name]["passed"])]
    all_passed = len(failed) == 0
    if not all_passed:
        label = "INADMISSIBLE_GATE_FAIL"
    elif not cost_complete:
        label = "INADMISSIBLE_INCOMPLETE_COST"
    else:
        label = "ADMISSIBLE"
    return {
        **gates,
        "cost_complete": bool(cost_complete),
        "all_hard_gates_passed": all_passed,
        "failed_hard_gates": failed,
        "admissibility_label": label,
    }


def _find_non_finite(obj: Any, path: str = "") -> list[str]:
    errs: list[str] = []
    if isinstance(obj, bool):
        return errs
    if isinstance(obj, float) and not math.isfinite(obj):
        errs.append(f"{path or '<root>'}: non-finite float {obj!r}")
    elif isinstance(obj, dict):
        for k, v in obj.items():
            errs.extend(_find_non_finite(v, f"{path}/{k}" if path else str(k)))
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            errs.extend(_find_non_finite(v, f"{path}/{i}" if path else str(i)))
    return errs


def validate_cb25_record(record: dict[str, Any]) -> list[str]:
    """Validate a CB25-CYBORG record with Draft 2020-12 JSON Schema + semantic conservation checks.

    Never bypasses jsonschema validation: raises RuntimeError if Draft202012Validator is unavailable.
    """
    if Draft202012Validator is None:  # pragma: no cover
        raise RuntimeError("jsonschema>=4.21 is required to validate CB25 records (bypass forbidden)")

    errors = _find_non_finite(record)
    validator = Draft202012Validator(load_cb25_schema(), format_checker=FormatChecker())
    for err in sorted(validator.iter_errors(record), key=lambda e: list(e.path)):
        path_str = "/".join(str(p) for p in err.path) or "<root>"
        errors.append(f"{path_str}: {err.message}")
    if errors:
        return errors

    # Semantic cross-field conservation & soundness checks
    u = record["retained_verified_utility"]
    lo, hi = float(u["ci_95"][0]), float(u["ci_95"][1])
    pt = float(u["point"])
    if lo > hi or pt < lo - 1e-9 or pt > hi + 1e-9:
        errors.append(f"retained_verified_utility: point {pt} outside ci_95 [{lo}, {hi}]")
    for dom in CB25_DOMAINS:
        dm = u["per_domain"][dom]
        dlo, dhi = float(dm["ci_95"][0]), float(dm["ci_95"][1])
        dpt = float(dm["point"])
        if dlo > dhi or dpt < dlo - 1e-9 or dpt > dhi + 1e-9:
            errors.append(f"per_domain/{dom}: point {dpt} outside ci_95 [{dlo}, {dhi}]")

    # Byte conservation
    bl = record["artifact_byte_ledger"]
    if bl["stock_weight_bytes"] > 0 and (
        bl["remaining_weight_bytes"] + bl["weight_bytes_eliminated"] != bl["stock_weight_bytes"]
    ):
        errors.append("artifact_byte_ledger: remaining_weight_bytes + weight_bytes_eliminated != stock_weight_bytes")
    expected_mdl = bl["remaining_weight_bytes"] + bl["program_zstd19_bytes"] + bl["io_interface_adapter_bytes"]
    if bl["total_mdl_bytes"] != expected_mdl:
        errors.append(
            f"artifact_byte_ledger: total_mdl_bytes ({bl['total_mdl_bytes']}) != "
            f"remaining+program_zstd19+adapter ({expected_mdl})"
        )

    # Runtime conservation
    rt = record["complete_runtime_cost"]
    parts_ms = rt["remaining_neural_latency_ms"] + rt["replacement_program_latency_ms"] + rt["io_bridge_latency_ms"]
    if rt["total_latency_ms"] + 1e-6 < parts_ms:
        errors.append(f"complete_runtime_cost: total_latency_ms ({rt['total_latency_ms']}) < sum(parts) ({parts_ms})")

    # Non-compensatory gate rollup consistency
    nc = record["non_compensatory_gates"]
    expected_failed = [g for g in CB25_HARD_GATES if not bool(nc[g]["passed"])]
    if nc["failed_hard_gates"] != expected_failed:
        errors.append(f"non_compensatory_gates: failed_hard_gates {nc['failed_hard_gates']} != {expected_failed}")
    if nc["all_hard_gates_passed"] != (len(expected_failed) == 0):
        errors.append("non_compensatory_gates: all_hard_gates_passed inconsistent with individual hard gates")
    expected_label = (
        "INADMISSIBLE_GATE_FAIL"
        if expected_failed
        else ("INADMISSIBLE_INCOMPLETE_COST" if not nc["cost_complete"] else "ADMISSIBLE")
    )
    if nc["admissibility_label"] != expected_label:
        errors.append(f"non_compensatory_gates: admissibility_label {nc['admissibility_label']} != {expected_label}")

    # Tier 3 native decompilation soundness checks
    rep = record["replaced_learned_computation"]
    aud = record["auditability_profile"]
    nk = record["nk_gdl_three_layer_audit"]
    if rep["decompilation_claim_valid"]:
        if record["evidence_tier"] != "TIER3_ISOLATED_NATIVE_REPLACEMENT":
            errors.append("decompilation_claim_valid requires TIER3_ISOLATED_NATIVE_REPLACEMENT")
        if not rep["weights_physically_excised"] or not rep["bypass_verification_passed"]:
            errors.append("decompilation_claim_valid requires weights_physically_excised & bypass_verification_passed")
        if rep["replaced_active_flops_fraction"] <= 0.0:
            errors.append("decompilation_claim_valid requires replaced_active_flops_fraction > 0")
        if not aud["ast_audit_passed"]:
            errors.append("decompilation_claim_valid requires auditability_profile.ast_audit_passed == True")
        if not nk["layer3_behavioral_semantics_verified"] or nk["geometry_without_semantics_mirage"]:
            errors.append("decompilation_claim_valid forbidden when Layer 3 semantics unverified or mirage detected")

    # NK-GDL-01 mirage consistency: high activation match + Layer 3 fail MUST flag geometry_without_semantics_mirage
    l2 = nk["layer2_activation_correspondence"]
    high_act = bool(
        l2["high_activation_match_claimed"]
        or (l2["cosine_similarity"] is not None and float(l2["cosine_similarity"]) >= 0.90)
        or (l2["cka_similarity"] is not None and float(l2["cka_similarity"]) >= 0.90)
    )
    if high_act and not nk["layer3_behavioral_semantics_verified"] and not nk["geometry_without_semantics_mirage"]:
        errors.append("nk_gdl_three_layer_audit: high activation match with Layer 3 failure must flag mirage=True")

    return errors


def make_cb25_record(
    *,
    record_id: str,
    candidate_id: str,
    arm_role: str,
    evidence_tier: str,
    model_ladder_entry: dict[str, Any],
    source_pin: dict[str, Any],
    epistemic_custody: dict[str, Any],
    retained_verified_utility: dict[str, Any],
    replaced_learned_computation: dict[str, Any],
    artifact_byte_ledger: dict[str, Any],
    complete_runtime_cost: dict[str, Any],
    auditability_profile: dict[str, Any],
    nk_gdl_three_layer_audit: dict[str, Any],
    non_compensatory_gates: dict[str, Any],
    notes: str = "",
) -> dict[str, Any]:
    rec: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION_CB25,
        "record_id": str(record_id),
        "candidate_id": str(candidate_id),
        "arm_role": str(arm_role),
        "evidence_tier": str(evidence_tier),
        "model_ladder_entry": dict(model_ladder_entry),
        "source_pin": dict(source_pin),
        "epistemic_custody": dict(epistemic_custody),
        "retained_verified_utility": dict(retained_verified_utility),
        "replaced_learned_computation": dict(replaced_learned_computation),
        "artifact_byte_ledger": dict(artifact_byte_ledger),
        "complete_runtime_cost": dict(complete_runtime_cost),
        "auditability_profile": dict(auditability_profile),
        "nk_gdl_three_layer_audit": dict(nk_gdl_three_layer_audit),
        "non_compensatory_gates": dict(non_compensatory_gates),
        "notes": str(notes),
    }
    errs = validate_cb25_record(rec)
    if errs:
        raise ValueError(f"Invalid CB25 record {record_id!r}: {'; '.join(errs)}")
    return rec
