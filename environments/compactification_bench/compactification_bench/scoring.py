"""Concrete Scoring Engine for Compactification Bench (schema compactification_bench.v1.0).

Implements Sections 1-4 verbatim:
- Section 1.1: MDL Byte Ledger with canonical zstd -19 (empty dictionary) symbolic code billing
  and dual-regime serving telemetry (T_{b=1}, T_{b=N}).
- Section 1.2: Four Evaluation Tracks (A: Weight & Operator purity, B: Visit-Compiled Cyborg
  OOD shift, C: Trajectory & Depth extrapolation + Endpoint-Trajectory Gap G_ET, D: Mandatory
  8-slice asymmetric retention across 4 native gyms + 4 held-out sentinels).
- Section 2: Matched-budget baselines (scratch_small, kl_distilled, native_ptq), unclipped
  dual-plane normalization (R_max=64, S_max=8), strict non-dominance, exact 2D-constraint
  Convex-Hull LP lift (including infeasible resource-boundary extension), exact 3D Hypervolume
  Improvement wrt z_ref=(0.50, 0.0, 0.0), and the 6-state Verdict State Machine.
- Section 3: Cross-Bench Handoff Gates (Agonist stratified AUROC, Looped Constellation packing
  & scaling efficiency, MCP deadline-bounded tool fidelity).
- Section 4: Canonical SHA-256 receipt sealing and Draft 2020-12 JSON Schema validation.
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
import zlib
from collections.abc import Iterable, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

try:
    import zstandard as _zstd
except ImportError:  # pragma: no cover
    _zstd = None

try:
    from jsonschema import Draft202012Validator, FormatChecker
except ImportError:  # pragma: no cover
    Draft202012Validator = None  # type: ignore[assignment]
    FormatChecker = None  # type: ignore[assignment]

SCHEMA_VERSION = "compactification_bench.v1.0"
DEFAULT_R_MAX = 64.0
DEFAULT_S_MAX = 8.0
DEFAULT_NADIR_REF: tuple[float, float, float] = (0.50, 0.0, 0.0)
DEFAULT_DELTA_MAX = 0.05
DEFAULT_BUDGET_EPS = 0.05
DEFAULT_TRACK_B_MAX_EXTRA_DROP = 0.03
DEFAULT_TRACK_C_MIN_EXTRAP_RATIO = 0.90
DEFAULT_TRACK_C_MAX_EXTRA_GAP = 0.05
DEFAULT_AGONIST_MIN_DELTA_AUROC = 0.03
DEFAULT_AGONIST_MIN_RETENTION = 0.80
DEFAULT_CONSTELLATION_MIN_SCALING = 0.85
DEFAULT_MCP_MIN_SCHEMA_FLOOR = 0.98
DEFAULT_MCP_MAX_SCHEMA_DROP = 0.01
DEFAULT_MCP_MAX_ABSTAIN_DROP = 0.03
DEFAULT_MCP_MAX_TIMEOUT_RATE = 0.01

NATIVE_SLICES: tuple[str, ...] = (
    "agonist_native",
    "looped_constellation_native",
    "mcp_retrieval_native",
    "annotation_native",
)
SENTINEL_SLICES: tuple[str, ...] = (
    "sentinel_aidanbench",
    "sentinel_clbench",
    "sentinel_oolong",
    "sentinel_rewardbench",
)
ALL_SLICES: tuple[str, ...] = NATIVE_SLICES + SENTINEL_SLICES
REQUIRED_BASELINE_FAMILIES: frozenset[str] = frozenset({"scratch_small", "kl_distilled", "native_ptq"})

_SCHEMA_PATH = Path(__file__).parent / "schemas" / "compactification_bench.v1.0.schema.json"
_EPS = 1e-12


def load_receipt_schema() -> dict[str, Any]:
    """Load the pinned Draft 2020-12 JSON Schema for compactification_bench.v1.0."""
    return json.loads(_SCHEMA_PATH.read_text(encoding="utf-8"))


def canonical_json_bytes(obj: Any) -> bytes:
    """Serialize UTF-8 JSON with sorted keys and minimal separators (',', ':')."""
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode("utf-8")


def compute_receipt_sha256(receipt: dict[str, Any]) -> str:
    """Compute canonical receipt SHA-256 by setting receipt_sha256=None before hashing."""
    payload = copy.deepcopy(receipt)
    payload["receipt_sha256"] = None
    return hashlib.sha256(canonical_json_bytes(payload)).hexdigest()


def seal_receipt(receipt: dict[str, Any]) -> dict[str, Any]:
    """Return a copy of receipt with canonical lowercase hex SHA-256 in receipt_sha256."""
    sealed = copy.deepcopy(receipt)
    sealed["receipt_sha256"] = compute_receipt_sha256(sealed)
    return sealed


def verify_receipt_sha256(receipt: dict[str, Any]) -> bool:
    """Verify that receipt['receipt_sha256'] matches canonical content digest."""
    digest = receipt.get("receipt_sha256")
    if not isinstance(digest, str) or len(digest) != 64:
        return False
    return digest == compute_receipt_sha256(receipt)


def validate_receipt_schema(receipt: dict[str, Any]) -> list[str]:
    """Validate receipt against Draft 2020-12 JSON Schema; returns list of error strings."""
    if Draft202012Validator is None:  # pragma: no cover
        raise RuntimeError("jsonschema>=4.21 is required to validate Draft 2020-12 receipts")
    schema = load_receipt_schema()
    validator = Draft202012Validator(schema, format_checker=FormatChecker())
    errors = sorted(validator.iter_errors(receipt), key=lambda e: list(e.path))
    return [f"{'/'.join(str(p) for p in e.path) or '<root>'}: {e.message}" for e in errors]


def zstd19_byte_length(payload: bytes | str) -> int:
    """Canonical zstd -19 (empty dictionary) compressed byte length for symbolic code."""
    data = payload.encode("utf-8") if isinstance(payload, str) else bytes(payload)
    if len(data) == 0:
        return 0
    if _zstd is not None:
        cctx = _zstd.ZstdCompressor(level=19)
        return len(cctx.compress(data))
    # Fallback only if zstandard is unavailable in a stripped pure-Python environment
    return len(zlib.compress(data, level=9))  # pragma: no cover


def build_byte_ledger(
    *,
    context_length_tokens: int,
    weights_bytes: int,
    sparse_indices_bytes: int,
    codebooks_bytes: int,
    adapters_bytes: int,
    symbolic_code_zstd_bytes: int,
    peak_hbm_bytes: int,
    teacher_mdl_bytes: int,
    teacher_peak_hbm_bytes: int,
) -> dict[str, Any]:
    """Compute Section 1.1 MDL Byte Ledger and compression ratios."""
    total_mdl = (
        int(weights_bytes)
        + int(sparse_indices_bytes)
        + int(codebooks_bytes)
        + int(adapters_bytes)
        + int(symbolic_code_zstd_bytes)
    )
    if total_mdl < 1:
        raise ValueError("total_mdl_bytes must be >= 1")
    if peak_hbm_bytes < 1 or teacher_mdl_bytes < 1 or teacher_peak_hbm_bytes < 1:
        raise ValueError("MDL and HBM byte counts must be positive integers")
    return {
        "context_length_tokens": int(context_length_tokens),
        "weights_bytes": int(weights_bytes),
        "sparse_indices_bytes": int(sparse_indices_bytes),
        "codebooks_bytes": int(codebooks_bytes),
        "adapters_bytes": int(adapters_bytes),
        "symbolic_code_zstd_bytes": int(symbolic_code_zstd_bytes),
        "total_mdl_bytes": total_mdl,
        "peak_hbm_bytes": int(peak_hbm_bytes),
        "mdl_compression_ratio": float(teacher_mdl_bytes) / float(total_mdl),
        "hbm_compression_ratio": float(teacher_peak_hbm_bytes) / float(peak_hbm_bytes),
    }


def build_serving_telemetry(
    *,
    b1_tok_per_sec: float,
    teacher_b1_tok_per_sec: float,
    ttft_p99_ms: float,
    concurrent_requests: int,
    bn_tok_per_sec: float,
    teacher_bn_tok_per_sec: float,
    step_latency_p99_ms: float,
) -> dict[str, Any]:
    """Compute Section 1.1 dual-regime decode throughput telemetry."""
    return {
        "batch_1": {
            "decode_tok_per_sec": float(b1_tok_per_sec),
            "teacher_decode_tok_per_sec": float(teacher_b1_tok_per_sec),
            "speedup_ratio": float(b1_tok_per_sec) / float(teacher_b1_tok_per_sec),
            "ttft_p99_ms": float(ttft_p99_ms),
        },
        "batched_concurrency": {
            "concurrent_requests": int(concurrent_requests),
            "decode_tok_per_sec": float(bn_tok_per_sec),
            "teacher_decode_tok_per_sec": float(teacher_bn_tok_per_sec),
            "speedup_ratio": float(bn_tok_per_sec) / float(teacher_bn_tok_per_sec),
            "step_latency_p99_ms": float(step_latency_p99_ms),
        },
    }


def evaluate_track_metrics(
    *,
    declared_track: str,
    is_recurrent: bool,
    symbolic_code_zstd_bytes: int,
    slice_scores: dict[str, tuple[float, float]],
    delta_max_allowed: float = DEFAULT_DELTA_MAX,
    candidate_ood_drop: float | None = None,
    teacher_ood_drop: float | None = None,
    max_extra_ood_drop: float = DEFAULT_TRACK_B_MAX_EXTRA_DROP,
    k_train: int | None = None,
    k_extrap: int | None = None,
    exact_solve_k_train: float | None = None,
    exact_solve_k_extrap: float | None = None,
    teacher_exact_solve_k_extrap: float | None = None,
    token_accuracy: float | None = None,
    teacher_endpoint_trajectory_gap: float | None = None,
) -> dict[str, Any]:
    """Evaluate all 4 tracks (A, B, C, D) according to Section 1.2."""
    zero_code = int(symbolic_code_zstd_bytes) == 0
    if declared_track == "A_WEIGHT_OPERATOR":
        track_a = {"applicable": True, "zero_external_code": zero_code, "passed": zero_code}
        track_b = {
            "applicable": False,
            "candidate_ood_drop": None,
            "teacher_ood_drop": None,
            "max_extra_drop": float(max_extra_ood_drop),
            "passed": None,
        }
    elif declared_track == "B_VISIT_COMPILED_CYBORG":
        track_a = {"applicable": False, "zero_external_code": zero_code, "passed": None}
        if candidate_ood_drop is None or teacher_ood_drop is None:
            b_pass = False
        else:
            b_pass = float(candidate_ood_drop) <= float(teacher_ood_drop) + float(max_extra_ood_drop) + _EPS
        track_b = {
            "applicable": True,
            "candidate_ood_drop": None if candidate_ood_drop is None else float(candidate_ood_drop),
            "teacher_ood_drop": None if teacher_ood_drop is None else float(teacher_ood_drop),
            "max_extra_drop": float(max_extra_ood_drop),
            "passed": bool(b_pass),
        }
    else:
        raise ValueError(f"unknown declared_track: {declared_track}")

    if is_recurrent:
        if (
            k_train is None
            or k_extrap is None
            or exact_solve_k_train is None
            or exact_solve_k_extrap is None
            or teacher_exact_solve_k_extrap is None
            or token_accuracy is None
            or teacher_endpoint_trajectory_gap is None
        ):
            raise ValueError("Recurrent candidate requires full Track C metrics")
        ratio = (
            float(exact_solve_k_extrap) / float(teacher_exact_solve_k_extrap)
            if teacher_exact_solve_k_extrap > 0.0
            else (1.0 if exact_solve_k_extrap >= 0.0 else 0.0)
        )
        g_et = float(token_accuracy) - float(exact_solve_k_extrap)
        c_pass = (
            k_extrap > k_train
            and ratio >= DEFAULT_TRACK_C_MIN_EXTRAP_RATIO - _EPS
            and g_et <= float(teacher_endpoint_trajectory_gap) + DEFAULT_TRACK_C_MAX_EXTRA_GAP + _EPS
        )
        track_c = {
            "applicable": True,
            "k_train": int(k_train),
            "k_extrap": int(k_extrap),
            "exact_solve_k_train": float(exact_solve_k_train),
            "exact_solve_k_extrap": float(exact_solve_k_extrap),
            "teacher_exact_solve_k_extrap": float(teacher_exact_solve_k_extrap),
            "extrap_retention_ratio": float(ratio),
            "token_accuracy": float(token_accuracy),
            "endpoint_trajectory_gap": float(g_et),
            "teacher_endpoint_trajectory_gap": float(teacher_endpoint_trajectory_gap),
            "passed": bool(c_pass),
        }
    else:
        track_c = {
            "applicable": False,
            "k_train": None,
            "k_extrap": None,
            "exact_solve_k_train": None,
            "exact_solve_k_extrap": None,
            "teacher_exact_solve_k_extrap": None,
            "extrap_retention_ratio": None,
            "token_accuracy": None,
            "endpoint_trajectory_gap": None,
            "teacher_endpoint_trajectory_gap": None,
            "passed": None,
        }

    missing_slices = [s for s in ALL_SLICES if s not in slice_scores]
    if missing_slices:
        raise ValueError(f"Missing required Track D slices: {missing_slices}")

    slices_obj: dict[str, dict[str, float]] = {}
    deltas: list[float] = []
    for s in ALL_SLICES:
        sc, tc = slice_scores[s]
        sc_f = max(0.0, min(1.0, float(sc)))
        tc_f = max(0.0, min(1.0, float(tc)))
        d = sc_f - tc_f
        deltas.append(d)
        slices_obj[s] = {"score": sc_f, "teacher": tc_f, "delta": d}

    native_agg = sum(slices_obj[s]["score"] for s in NATIVE_SLICES) / float(len(NATIVE_SLICES))
    min_delta = min(deltas)
    d_pass = min_delta >= -float(delta_max_allowed) - _EPS

    track_d = {
        "delta_max_allowed": float(delta_max_allowed),
        "slices": slices_obj,
        "min_slice_delta": float(min_delta),
        "native_agg_score": float(native_agg),
        "passed": bool(d_pass),
    }

    return {
        "track_a_purity": track_a,
        "track_b_cyborg": track_b,
        "track_c_trajectory_depth": track_c,
        "track_d_slice_retention": track_d,
    }


def compute_stratified_auroc(
    labels: Sequence[int],
    scores: Sequence[float],
    strata: Sequence[str],
) -> float:
    """Exact within-stratum weighted Mann-Whitney AUROC eliminating allocation-family confounds."""
    by_stratum: dict[str, list[tuple[int, float]]] = {}
    for y, s, g in zip(labels, scores, strata, strict=True):
        by_stratum.setdefault(str(g), []).append((int(y), float(s)))

    total_pairs = 0
    concordant = 0.0
    for items in by_stratum.values():
        pos = [sc for y, sc in items if y == 1]
        neg = [sc for y, sc in items if y == 0]
        if not pos or not neg:
            continue
        for sp in pos:
            for sn in neg:
                total_pairs += 1
                if sp > sn:
                    concordant += 1.0
                elif sp == sn:
                    concordant += 0.5
    if total_pairs == 0:
        return 0.5
    return concordant / float(total_pairs)


def evaluate_handoff_gates(
    *,
    agonist_blocking: bool = True,
    agonist_stratified_by: str = "allocation_family",
    agonist_margin_only_auroc: float,
    agonist_margin_plus_trace_auroc: float,
    agonist_teacher_delta_auroc: float,
    constellation_blocking: bool = True,
    target_envelope_bytes: int,
    runtime_reserve_bytes: int,
    min_resident_instances: int,
    candidate_peak_hbm_bytes: int,
    host_swap_bytes: int,
    constellation_aggregate_tok_per_sec: float,
    candidate_b1_tok_per_sec: float,
    mcp_blocking: bool = True,
    mcp_deadline_ms: int = 4000,
    mcp_schema_pass_rate: float,
    mcp_teacher_schema_pass_rate: float,
    mcp_abstention_f1: float,
    mcp_teacher_abstention_f1: float,
    mcp_latency_p99_ms: float,
    mcp_timeout_rate: float,
) -> dict[str, Any]:
    """Evaluate all three Section 3 Cross-Bench Handoff Gates."""
    # 1. Agonist Bench (Observer Preservation Gate)
    delta_auroc = float(agonist_margin_plus_trace_auroc) - float(agonist_margin_only_auroc)
    teacher_delta = float(agonist_teacher_delta_auroc)
    retention = (delta_auroc / teacher_delta) if teacher_delta > 0.0 else (1.0 if delta_auroc >= 0.0 else 0.0)
    agonist_pass = (
        delta_auroc >= DEFAULT_AGONIST_MIN_DELTA_AUROC - _EPS and retention >= DEFAULT_AGONIST_MIN_RETENTION - _EPS
    )
    agonist_status = "PASS" if agonist_pass else ("FAIL" if agonist_blocking else "WARN")

    # 2. Looped Constellation (Multi-Resident Packing Gate)
    usable_vram = max(0, int(target_envelope_bytes) - int(runtime_reserve_bytes))
    n_res = usable_vram // int(candidate_peak_hbm_bytes) if candidate_peak_hbm_bytes > 0 else 0
    denom = float(n_res) * float(candidate_b1_tok_per_sec)
    eta_scale = (float(constellation_aggregate_tok_per_sec) / denom) if denom > 0.0 else 0.0
    constellation_pass = (
        n_res >= int(min_resident_instances)
        and int(host_swap_bytes) == 0
        and eta_scale >= DEFAULT_CONSTELLATION_MIN_SCALING - _EPS
    )
    constellation_status = "PASS" if constellation_pass else ("FAIL" if constellation_blocking else "WARN")

    # 3. MCP Retrieval (Deadline-Bounded Tool Fidelity Gate)
    schema_floor = max(DEFAULT_MCP_MIN_SCHEMA_FLOOR, float(mcp_teacher_schema_pass_rate) - DEFAULT_MCP_MAX_SCHEMA_DROP)
    abstain_floor = float(mcp_teacher_abstention_f1) - DEFAULT_MCP_MAX_ABSTAIN_DROP
    mcp_pass = (
        float(mcp_schema_pass_rate) >= schema_floor - _EPS
        and float(mcp_abstention_f1) >= abstain_floor - _EPS
        and float(mcp_latency_p99_ms) <= float(mcp_deadline_ms) + _EPS
        and float(mcp_timeout_rate) <= DEFAULT_MCP_MAX_TIMEOUT_RATE + _EPS
    )
    mcp_status = "PASS" if mcp_pass else ("FAIL" if mcp_blocking else "WARN")

    return {
        "agonist_observer": {
            "blocking": bool(agonist_blocking),
            "stratified_by": str(agonist_stratified_by),
            "margin_only_auroc": float(agonist_margin_only_auroc),
            "margin_plus_trace_auroc": float(agonist_margin_plus_trace_auroc),
            "delta_auroc": float(delta_auroc),
            "teacher_delta_auroc": float(teacher_delta),
            "retention_ratio": float(retention),
            "status": agonist_status,
        },
        "constellation_packing": {
            "blocking": bool(constellation_blocking),
            "target_envelope_bytes": int(target_envelope_bytes),
            "runtime_reserve_bytes": int(runtime_reserve_bytes),
            "min_resident_instances": int(min_resident_instances),
            "max_resident_instances": int(n_res),
            "host_swap_bytes": int(host_swap_bytes),
            "aggregate_tok_per_sec": float(constellation_aggregate_tok_per_sec),
            "scaling_efficiency": float(eta_scale),
            "status": constellation_status,
        },
        "mcp_deadline_fidelity": {
            "blocking": bool(mcp_blocking),
            "deadline_ms": int(mcp_deadline_ms),
            "schema_pass_rate": float(mcp_schema_pass_rate),
            "teacher_schema_pass_rate": float(mcp_teacher_schema_pass_rate),
            "abstention_f1": float(mcp_abstention_f1),
            "teacher_abstention_f1": float(mcp_teacher_abstention_f1),
            "latency_p99_ms": float(mcp_latency_p99_ms),
            "timeout_rate": float(mcp_timeout_rate),
            "status": mcp_status,
        },
    }


def normalized_density_vector(
    *,
    agg_score: float,
    mdl_bytes: int,
    peak_hbm_bytes: int,
    teacher_agg_score: float,
    teacher_mdl_bytes: int,
    teacher_peak_hbm_bytes: int,
    r_max: float = DEFAULT_R_MAX,
) -> tuple[float, float, float]:
    """Unclipped 3D density objective vector v_dens = (Q_tilde, C_MDL, C_HBM)."""
    denom_r = math.log2(float(r_max))
    q_tilde = float(agg_score) / float(teacher_agg_score)
    c_mdl = math.log2(float(teacher_mdl_bytes) / float(mdl_bytes)) / denom_r
    c_hbm = math.log2(float(teacher_peak_hbm_bytes) / float(peak_hbm_bytes)) / denom_r
    return (q_tilde, c_mdl, c_hbm)


def normalized_serving_vector(
    *,
    agg_score: float,
    b1_tok_per_sec: float,
    bn_tok_per_sec: float,
    teacher_agg_score: float,
    teacher_b1_tok_per_sec: float,
    teacher_bn_tok_per_sec: float,
    s_max: float = DEFAULT_S_MAX,
) -> tuple[float, float, float]:
    """Unclipped 3D serving objective vector v_serv = (Q_tilde, S_{b=1}, S_{b=N})."""
    denom_s = math.log2(float(s_max))
    q_tilde = float(agg_score) / float(teacher_agg_score)
    s_b1 = math.log2(float(b1_tok_per_sec) / float(teacher_b1_tok_per_sec)) / denom_s
    s_bn = math.log2(float(bn_tok_per_sec) / float(teacher_bn_tok_per_sec)) / denom_s
    return (q_tilde, s_b1, s_bn)


def is_dominated_by(
    candidate: tuple[float, float, float],
    reference_points: Iterable[tuple[float, float, float]],
    tol: float = _EPS,
) -> bool:
    """True iff some b in reference_points satisfies b_j >= m_j for all j and b_j > m_j for some j."""
    for b in reference_points:
        if all(b[j] >= candidate[j] - tol for j in range(3)) and any(b[j] > candidate[j] + tol for j in range(3)):
            return True
    return False


def solve_convex_hull_lp(
    baseline_points: Sequence[tuple[float, float, float]],
    target_r1: float,
    target_r2: float,
    tol: float = 1e-11,
) -> tuple[bool, float | None]:
    """Exact deterministic solver for the 2-resource convex-hull LP:

        max_{lambda >= 0} sum_i lambda_i q_i
        s.t. sum_i lambda_i = 1,
             sum_i lambda_i r1_i <= target_r1,
             sum_i lambda_i r2_i <= target_r2.

    Each element of baseline_points is (q_i, r1_i, r2_i).
    By the Fundamental Theorem of LP (3 scalar constraints with 2 slacks), every basic feasible
    solution uses at most 3 baseline vertices (support size 1, 2, or 3). Exact enumeration of all
    1-, 2-, and 3-vertex basic feasible solutions yields the exact global optimum with zero
    numerical solver drift.
    """
    n = len(baseline_points)
    if n == 0:
        return False, None

    best_q: float | None = None
    scale_r1 = max(1.0, abs(target_r1), max(abs(p[1]) for p in baseline_points))
    scale_r2 = max(1.0, abs(target_r2), max(abs(p[2]) for p in baseline_points))
    t1 = tol * scale_r1
    t2 = tol * scale_r2

    def _consider(q_val: float) -> None:
        nonlocal best_q
        if best_q is None or q_val > best_q:
            best_q = q_val

    # Support size 1: single baseline point satisfies both resource bounds
    for q_i, r1_i, r2_i in baseline_points:
        if r1_i <= target_r1 + t1 and r2_i <= target_r2 + t2:
            _consider(q_i)

    # Support size 2: one resource constraint tight, other satisfied
    for i in range(n):
        qi, x1, y1 = baseline_points[i]
        for j in range(i + 1, n):
            qj, x2, y2 = baseline_points[j]
            dx = x1 - x2
            if abs(dx) > tol * scale_r1:
                lam = (target_r1 - x2) / dx
                if -tol <= lam <= 1.0 + tol:
                    lam_c = max(0.0, min(1.0, lam))
                    if lam_c * y1 + (1.0 - lam_c) * y2 <= target_r2 + t2:
                        _consider(lam_c * qi + (1.0 - lam_c) * qj)
            dy = y1 - y2
            if abs(dy) > tol * scale_r2:
                lam = (target_r2 - y2) / dy
                if -tol <= lam <= 1.0 + tol:
                    lam_c = max(0.0, min(1.0, lam))
                    if lam_c * x1 + (1.0 - lam_c) * x2 <= target_r1 + t1:
                        _consider(lam_c * qi + (1.0 - lam_c) * qj)

    # Support size 3: both resource constraints tight (3x3 exact Cramer's rule)
    for i in range(n):
        qi, x1, y1 = baseline_points[i]
        for j in range(i + 1, n):
            qj, x2, y2 = baseline_points[j]
            for k in range(j + 1, n):
                qk, x3, y3 = baseline_points[k]
                det = (x2 - x1) * (y3 - y1) - (x3 - x1) * (y2 - y1)
                if abs(det) <= tol * scale_r1 * scale_r2:
                    continue
                l1 = ((x2 - target_r1) * (y3 - target_r2) - (x3 - target_r1) * (y2 - target_r2)) / det
                l2 = ((x3 - target_r1) * (y1 - target_r2) - (x1 - target_r1) * (y3 - target_r2)) / det
                l3 = 1.0 - l1 - l2
                if l1 >= -tol and l2 >= -tol and l3 >= -tol:
                    c1, c2, c3 = max(0.0, l1), max(0.0, l2), max(0.0, l3)
                    s = c1 + c2 + c3
                    if s > 0.0:
                        c1, c2, c3 = c1 / s, c2 / s, c3 / s
                        _consider(c1 * qi + c2 * qj + c3 * qk)

    return (best_q is not None), best_q


def hypervolume_3d(
    points: Iterable[tuple[float, float, float]],
    nadir: tuple[float, float, float] = DEFAULT_NADIR_REF,
) -> float:
    """Exact 3D dominated hypervolume via dimension-sweep (Fonseca-Paquete-Lopez-Ibanez 2006).

    Points with any coordinate <= nadir contribute zero volume.
    """
    rx, ry, rz = float(nadir[0]), float(nadir[1]), float(nadir[2])
    valid = [(float(p[0]), float(p[1]), float(p[2])) for p in points if p[0] > rx and p[1] > ry and p[2] > rz]
    if not valid:
        return 0.0

    # Unique z-levels sorted descending
    z_levels = sorted({p[2] for p in valid}, reverse=True)
    vol = 0.0
    for idx, z_hi in enumerate(z_levels):
        z_lo = z_levels[idx + 1] if idx + 1 < len(z_levels) else rz
        dz = z_hi - z_lo
        if dz <= 0.0:
            continue
        # Active 2D projection of all points with z >= z_hi
        active = [(p[0], p[1]) for p in valid if p[2] >= z_hi]
        active.sort(key=lambda xy: (-xy[0], -xy[1]))
        area_2d = 0.0
        max_y = ry
        for x, y in active:
            if y > max_y:
                area_2d += (x - rx) * (y - max_y)
                max_y = y
        vol += dz * area_2d
    return float(max(0.0, vol))


def evaluate_plane(
    *,
    admissible: bool,
    candidate_vec: tuple[float, float, float],
    baseline_vecs: Sequence[tuple[float, float, float]],
    candidate_q: float,
    candidate_r1: float,
    candidate_r2: float,
    baseline_qr: Sequence[tuple[float, float, float]],
    teacher_q: float,
    delta_max_allowed: float = DEFAULT_DELTA_MAX,
    nadir_ref: tuple[float, float, float] = DEFAULT_NADIR_REF,
) -> tuple[dict[str, Any], bool]:
    """Evaluate one 3D Pareto plane (density or serving).

    Returns (planeResult_dict, geometric_beats_front_bool).
    """
    geom_nondom = not is_dominated_by(candidate_vec, baseline_vecs)
    feasible, q_hull = solve_convex_hull_lp(baseline_qr, candidate_r1, candidate_r2)
    if feasible and q_hull is not None:
        extends_boundary = False
        hull_margin = float(candidate_q) - float(q_hull)
    else:
        extends_boundary = True
        hull_margin = float(candidate_q) - (float(teacher_q) - float(delta_max_allowed))

    hv_base = hypervolume_3d(baseline_vecs, nadir_ref)
    hv_with = hypervolume_3d([*baseline_vecs, candidate_vec], nadir_ref)
    delta_hv = max(0.0, hv_with - hv_base)

    geom_beats = bool(geom_nondom and hull_margin > _EPS and delta_hv > _EPS)
    plane_result = {
        "objective_vector": [float(candidate_vec[0]), float(candidate_vec[1]), float(candidate_vec[2])],
        "strictly_nondominated": bool(admissible and geom_nondom),
        "extends_resource_boundary": bool(extends_boundary),
        "convex_hull_margin": float(hull_margin),
        "delta_hypervolume": float(delta_hv),
    }
    return plane_result, geom_beats


def score_compactification_run(
    *,
    run_id: str,
    hardware_profile: dict[str, Any],
    teacher_ref: dict[str, Any],
    candidate_ref: dict[str, Any],
    byte_ledger: dict[str, Any],
    serving_telemetry: dict[str, Any],
    track_metrics: dict[str, Any],
    matched_budget_baselines: dict[str, Any],
    handoff_gates: dict[str, Any],
    hardware_profile_matches: bool = True,
    r_max: float = DEFAULT_R_MAX,
    s_max: float = DEFAULT_S_MAX,
    nadir_ref: tuple[float, float, float] = DEFAULT_NADIR_REF,
    timestamp_utc: str | None = None,
) -> dict[str, Any]:
    """Assemble, score, validate, and canonically SHA-256 seal a CompactificationBenchReceipt."""
    ts = timestamp_utc or datetime.now(UTC).replace(microsecond=0).isoformat().replace("+00:00", "Z")

    # Check validity conditions (Section 2.1 & 2.4)
    entries = list(matched_budget_baselines.get("entries", []))
    present_families = {e.get("family") for e in entries}
    missing_families = sorted(REQUIRED_BASELINE_FAMILIES - present_families)

    budget_eps = float(matched_budget_baselines.get("budget_tolerance_eps", DEFAULT_BUDGET_EPS))
    cand_mdl = int(byte_ledger["total_mdl_bytes"])
    cand_hbm = int(byte_ledger["peak_hbm_bytes"])
    cand_q = float(track_metrics["track_d_slice_retention"]["native_agg_score"])
    cand_b1 = float(serving_telemetry["batch_1"]["decode_tok_per_sec"])
    cand_bn = float(serving_telemetry["batched_concurrency"]["decode_tok_per_sec"])

    teacher_q = float(teacher_ref["native_agg_score"])
    teacher_mdl = int(teacher_ref["mdl_bytes"])
    teacher_hbm = int(teacher_ref["peak_hbm_bytes"])
    teacher_b1 = float(serving_telemetry["batch_1"]["teacher_decode_tok_per_sec"])
    teacher_bn = float(serving_telemetry["batched_concurrency"]["teacher_decode_tok_per_sec"])
    delta_max = float(track_metrics["track_d_slice_retention"]["delta_max_allowed"])

    # Validate budget matching for scratch_small (B_MDL(b) <= (1 + eps_B) * B_MDL(m))
    invalid_reasons: list[str] = []
    if not hardware_profile_matches:
        invalid_reasons.append("hardware_profile mismatch across teacher/candidate/baselines")
    if missing_families:
        invalid_reasons.append(f"missing mandatory baseline families: {missing_families}")
    scratch_entries = [e for e in entries if e.get("family") == "scratch_small"]
    if scratch_entries and not any(
        int(e["total_mdl_bytes"]) <= math.floor((1.0 + budget_eps) * cand_mdl + 1e-9) for e in scratch_entries
    ):
        invalid_reasons.append("no scratch_small baseline within (1 + eps_B) * B_MDL(m)")

    # Evaluate Admissibility Predicate A(m)
    declared_track = candidate_ref["declared_track"]
    failed_gates: list[str] = []
    if declared_track == "A_WEIGHT_OPERATOR" and not track_metrics["track_a_purity"]["passed"]:
        failed_gates.append("track_a_purity")
    if declared_track == "B_VISIT_COMPILED_CYBORG" and not track_metrics["track_b_cyborg"]["passed"]:
        failed_gates.append("track_b_cyborg")
    if (
        track_metrics["track_c_trajectory_depth"]["applicable"]
        and not track_metrics["track_c_trajectory_depth"]["passed"]
    ):
        failed_gates.append("track_c_trajectory_depth")
    if not track_metrics["track_d_slice_retention"]["passed"]:
        failed_gates.append("track_d_slice_retention")

    for gname in ("agonist_observer", "constellation_packing", "mcp_deadline_fidelity"):
        g = handoff_gates[gname]
        if g["blocking"] and g["status"] != "PASS":
            failed_gates.append(f"handoff:{gname}")

    admissible = len(failed_gates) == 0 and len(invalid_reasons) == 0

    # Build admissible baseline front P_base^+ = {b in P_base : admissible(b)} U {m_0}
    admissible_baselines = [e for e in entries if e.get("admissible")]
    teacher_entry = {
        "native_agg_score": teacher_q,
        "total_mdl_bytes": teacher_mdl,
        "peak_hbm_bytes": teacher_hbm,
        "decode_b1_tok_per_sec": teacher_b1,
        "decode_bn_tok_per_sec": teacher_bn,
    }
    front = [*admissible_baselines, teacher_entry]

    cand_dens_vec = normalized_density_vector(
        agg_score=cand_q,
        mdl_bytes=cand_mdl,
        peak_hbm_bytes=cand_hbm,
        teacher_agg_score=teacher_q,
        teacher_mdl_bytes=teacher_mdl,
        teacher_peak_hbm_bytes=teacher_hbm,
        r_max=r_max,
    )
    cand_serv_vec = normalized_serving_vector(
        agg_score=cand_q,
        b1_tok_per_sec=cand_b1,
        bn_tok_per_sec=cand_bn,
        teacher_agg_score=teacher_q,
        teacher_b1_tok_per_sec=teacher_b1,
        teacher_bn_tok_per_sec=teacher_bn,
        s_max=s_max,
    )

    base_dens_vecs = [
        normalized_density_vector(
            agg_score=float(b["native_agg_score"]),
            mdl_bytes=int(b["total_mdl_bytes"]),
            peak_hbm_bytes=int(b["peak_hbm_bytes"]),
            teacher_agg_score=teacher_q,
            teacher_mdl_bytes=teacher_mdl,
            teacher_peak_hbm_bytes=teacher_hbm,
            r_max=r_max,
        )
        for b in front
    ]
    base_serv_vecs = [
        normalized_serving_vector(
            agg_score=float(b["native_agg_score"]),
            b1_tok_per_sec=float(b["decode_b1_tok_per_sec"]),
            bn_tok_per_sec=float(b["decode_bn_tok_per_sec"]),
            teacher_agg_score=teacher_q,
            teacher_b1_tok_per_sec=teacher_b1,
            teacher_bn_tok_per_sec=teacher_bn,
            s_max=s_max,
        )
        for b in front
    ]

    base_dens_qr = [
        (float(b["native_agg_score"]), float(b["total_mdl_bytes"]), float(b["peak_hbm_bytes"])) for b in front
    ]
    base_serv_qr = [
        (
            float(b["native_agg_score"]),
            1.0 / float(b["decode_b1_tok_per_sec"]),
            1.0 / float(b["decode_bn_tok_per_sec"]),
        )
        for b in front
    ]

    dens_plane, dens_beats = evaluate_plane(
        admissible=admissible,
        candidate_vec=cand_dens_vec,
        baseline_vecs=base_dens_vecs,
        candidate_q=cand_q,
        candidate_r1=float(cand_mdl),
        candidate_r2=float(cand_hbm),
        baseline_qr=base_dens_qr,
        teacher_q=teacher_q,
        delta_max_allowed=delta_max,
        nadir_ref=nadir_ref,
    )
    serv_plane, serv_beats = evaluate_plane(
        admissible=admissible,
        candidate_vec=cand_serv_vec,
        baseline_vecs=base_serv_vecs,
        candidate_q=cand_q,
        candidate_r1=1.0 / float(cand_b1),
        candidate_r2=1.0 / float(cand_bn),
        baseline_qr=base_serv_qr,
        teacher_q=teacher_q,
        delta_max_allowed=delta_max,
        nadir_ref=nadir_ref,
    )

    # Verdict State Machine (Section 2.4)
    if invalid_reasons:
        verdict_code = "INVALID_RUN"
        verdict_reason = "; ".join(invalid_reasons)
    elif admissible:
        dens_ok = (
            dens_plane["strictly_nondominated"]
            and dens_plane["convex_hull_margin"] > _EPS
            and dens_plane["delta_hypervolume"] > _EPS
        )
        serv_ok = (
            serv_plane["strictly_nondominated"]
            and serv_plane["convex_hull_margin"] > _EPS
            and serv_plane["delta_hypervolume"] > _EPS
        )
        if dens_ok and serv_ok:
            verdict_code = "PROMOTE_BOTH"
            verdict_reason = (
                f"Admissible candidate dominates baselines on both planes "
                f"(dens hull={dens_plane['convex_hull_margin']:+.4f}, dHV={dens_plane['delta_hypervolume']:.4f}; "
                f"serv hull={serv_plane['convex_hull_margin']:+.4f}, dHV={serv_plane['delta_hypervolume']:.4f})."
            )
        elif dens_ok:
            verdict_code = "PROMOTE_DENSITY"
            verdict_reason = (
                f"Admissible candidate dominates baselines on density plane "
                f"(hull={dens_plane['convex_hull_margin']:+.4f}, dHV={dens_plane['delta_hypervolume']:.4f})."
            )
        elif serv_ok:
            verdict_code = "PROMOTE_SPEED"
            verdict_reason = (
                f"Admissible candidate dominates baselines on serving plane "
                f"(hull={serv_plane['convex_hull_margin']:+.4f}, dHV={serv_plane['delta_hypervolume']:.4f})."
            )
        else:
            verdict_code = "REJECT_DOMINATED"
            verdict_reason = (
                "Dominated or matched by baseline convex mixture on both planes "
                f"(dens hull={dens_plane['convex_hull_margin']:+.4f}, "
                f"serv hull={serv_plane['convex_hull_margin']:+.4f})."
            )
    else:
        if dens_beats or serv_beats:
            verdict_code = "HOLD_GATE_FAIL"
            verdict_reason = (
                f"Beats baseline Pareto front geometrically but failed blocking gates: {', '.join(failed_gates)}."
            )
        else:
            verdict_code = "REJECT_DOMINATED"
            verdict_reason = f"Dominated on both planes and failed blocking gates: {', '.join(failed_gates)}."

    receipt: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "run_id": str(run_id),
        "timestamp_utc": ts,
        "receipt_sha256": None,
        "hardware_profile": hardware_profile,
        "artifacts": {
            "teacher_ref": teacher_ref,
            "candidate_ref": candidate_ref,
        },
        "byte_ledger": byte_ledger,
        "serving_telemetry": serving_telemetry,
        "track_metrics": track_metrics,
        "matched_budget_baselines": {
            "budget_tolerance_eps": budget_eps,
            "entries": entries,
        },
        "pareto_scoring": {
            "admissible": bool(admissible),
            "normalization": {
                "r_max": float(r_max),
                "s_max": float(s_max),
                "nadir_ref": [float(nadir_ref[0]), float(nadir_ref[1]), float(nadir_ref[2])],
            },
            "density_plane": dens_plane,
            "serving_plane": serv_plane,
        },
        "handoff_gates": handoff_gates,
        "verdict": {
            "code": verdict_code,
            "reason": verdict_reason,
        },
    }

    sealed = seal_receipt(receipt)
    # Schema validation check: if invalid schema, record INVALID_RUN when structurally representable
    if Draft202012Validator is not None and verdict_code != "INVALID_RUN":
        schema_errors = validate_receipt_schema(sealed)
        if schema_errors:
            sealed["verdict"] = {
                "code": "INVALID_RUN",
                "reason": "schema validation error: " + "; ".join(schema_errors[:3]),
            }
            sealed = seal_receipt(sealed)
    return sealed
