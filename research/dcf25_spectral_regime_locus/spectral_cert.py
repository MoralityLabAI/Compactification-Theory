"""Exact rational/integer spectral & Dobrushin BP contraction certificates for DCF-25.

Implements CHS-01's `(exceptional locus Z, error bound B)` framework for binary
factor-graph Belief Propagation (`fg.loopy_bp`), directly matching the mechanized
Lean 4.34.1 `ContractionCert` structure in `SpectralRegimeLocus.lean`:

  ∀ e ∈ E_NB,  w[e] > 0  and  ∑_{e'} M[e, e'] * w[e'] ≤ num * w[e] < den * w[e].

Two contraction regimes are computed side by side:
  1. Unweighted Dobrushin l_inf contraction (`w = 1`): `rho_inf = num_inf / den < 1`.
  2. Non-backtracking Hashimoto spectral contraction (`w > 0`, Collatz-Wielandt):
     `rho_w = num_w / den < 1` (certifying `rho(M_NB) ≤ rho_w < 1`).

In addition, `fg.loopy_bp` reads multi-variable query parity via an independence
product whenever no single factor covers the query scope `Q`. The full safe regime
therefore separates two structural exceptional loci:
  Z_BP = Z_spec ∪ Z_readout,
where `Z_spec = {rho(M_NB) ≥ 1}` and `Z_readout = {|Q| ≥ 2 and ¬∃a, Q ⊆ scope(a)}`.
"""
from __future__ import annotations

import heapq
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parent
DCF14_DIR = ROOT.parent / "dcf14_width_routing"
if str(DCF14_DIR) not in sys.path:
    sys.path.insert(0, str(DCF14_DIR))
import fg  # noqa: E402

CERT_DEN = 1_000_000
QUANT_SAFETY_EPS = 1e-9


def factor_lipschitz_upper(table: np.ndarray, out_idx: int, in_idx: int) -> float:
    """Exact closed-form Mooij-Kappen (2007) upper bound on `|∂η_{a→v}/∂η_{u→a}|`.

    For any binary factor `ψ_a(x_v, x_u, z)` of arity `k ≥ 2`:
      L_a(v, u) ≤ tanh(1/4 * max_{z, z'} |log((ψ(1,1,z) ψ(0,0,z')) / (ψ(1,0,z) ψ(0,1,z')))|).
    Exact for pairwise factors (`k = 2`), provably sound upper bound for `k ≥ 3`,
    and returns `1.0` whenever `ψ_a` has any zero entry (hard constraint).
    """
    t = np.asarray(table, dtype=float)
    k = t.ndim
    other = [ax for ax in range(k) if ax not in (out_idx, in_idx)]
    t_perm = np.transpose(t, [out_idx, in_idx] + other).reshape(2, 2, -1)
    if np.any(t_perm <= 0.0):
        return 1.0
    r1 = t_perm[1, 1, :] / t_perm[1, 0, :]
    r0 = t_perm[0, 0, :] / t_perm[0, 1, :]
    prod_hi = float(np.max(r1) * np.max(r0))
    prod_lo = float(np.min(r1) * np.min(r0))
    max_ratio = max(prod_hi, 1.0 / prod_lo, 1.0)
    return float(math.tanh(0.25 * math.log(max_ratio)))


def quantize_coupling_up(val: float, den: int = CERT_DEN) -> int:
    """Conservative integer ceiling `M_ij ∈ [0, den]` satisfying `M_ij / den ≥ val`."""
    if val <= 0.0:
        return 0
    if val >= 1.0:
        return den
    return min(den, int(math.ceil((val + QUANT_SAFETY_EPS) * den)))


def extract_nb_operator(prob: fg.Problem, den: int = CERT_DEN) -> dict[str, Any]:
    """Build the query-component weighted non-backtracking (Hashimoto) matrix `M_int / den`.

    Unary factors enter BP only as constant external fields (zero message Jacobian),
    so the directed non-backtracking edge set is `E_NB = {(a, v) : |s_a| ≥ 2, v ∈ s_a}`.
    """
    comp, variables = fg.query_component(prob)
    multi_idx = [i for i, s in enumerate(comp.scopes) if len(s) >= 2]
    edges: list[tuple[int, int]] = []
    edge_id: dict[tuple[int, int], int] = {}
    for fi in multi_idx:
        for v in comp.scopes[fi]:
            edge_id[(fi, int(v))] = len(edges)
            edges.append((fi, int(v)))

    m = len(edges)
    var_to_factors: dict[int, list[int]] = {}
    for fi in multi_idx:
        for v in comp.scopes[fi]:
            var_to_factors.setdefault(int(v), []).append(fi)

    # Sparse integer adjacency list: rows_int[r] = [(col, M_int_rc), ...] sorted by col
    rows_int: list[list[tuple[int, int]]] = [[] for _ in range(m)]
    for row_idx, (a, v) in enumerate(edges):
        sa = comp.scopes[a]
        va_idx = sa.index(v)
        ta = comp.tables[a]
        entries_int: list[tuple[int, int]] = []
        for ua_idx, u in enumerate(sa):
            if u == v:
                continue
            lip = factor_lipschitz_upper(ta, va_idx, ua_idx)
            q_lip = quantize_coupling_up(lip, den)
            if q_lip == 0:
                continue
            for b in var_to_factors[int(u)]:
                if b == a:
                    continue
                entries_int.append((edge_id[(b, int(u))], q_lip))
        entries_int.sort()
        rows_int[row_idx] = entries_int

    qset = set(comp.query)
    q_covered = len(qset) <= 1 or any(qset <= set(s) for s in comp.scopes)
    return {
        "comp": comp,
        "variables": variables,
        "edges": edges,
        "m": m,
        "den": den,
        "rows_int": rows_int,
        "q_covered": q_covered,
    }


def kahn_topological_order(m: int, rows: list[list[tuple[int, Any]]]) -> tuple[bool, list[int]]:
    """Return `(is_acyclic, topo_order)` where predecessors `c` appear before `r`."""
    indeg = [0] * m
    rev: list[list[int]] = [[] for _ in range(m)]
    for r in range(m):
        for c, _ in rows[r]:
            indeg[r] += 1
            rev[c].append(r)
    ready = [i for i in range(m) if indeg[i] == 0]
    heapq.heapify(ready)
    order: list[int] = []
    while ready:
        u = heapq.heappop(ready)
        order.append(u)
        for nxt in rev[u]:
            indeg[nxt] -= 1
            if indeg[nxt] == 0:
                heapq.heappush(ready, nxt)
    return (len(order) == m), order


def peel_cyclic_core(m: int, rows: list[list[tuple[int, int]]]) -> list[int]:
    """Iteratively remove vertices with zero in-degree or zero out-degree in O(m + nnz).

    Removing sources/sinks leaves all directed cycles intact and preserves the
    exact spectral radius `rho(M_NB)` (all peeled eigenvalues are 0).
    """
    indeg = [0] * m
    outdeg = [0] * m
    rev: list[list[int]] = [[] for _ in range(m)]
    fwd: list[list[int]] = [[] for _ in range(m)]
    for r in range(m):
        for c, val in rows[r]:
            if val > 0:
                indeg[r] += 1
                outdeg[c] += 1
                fwd[r].append(c)
                rev[c].append(r)
    active = [True] * m
    queue: list[int] = [i for i in range(m) if indeg[i] == 0 or outdeg[i] == 0]
    for i in queue:
        active[i] = False
    head = 0
    while head < len(queue):
        u = queue[head]
        head += 1
        # u had edges c -> u (stored in fwd[u]) and u -> nxt (stored in rev[u])
        for c in fwd[u]:
            if active[c]:
                outdeg[c] -= 1
                if outdeg[c] == 0:
                    active[c] = False
                    queue.append(c)
        for nxt in rev[u]:
            if active[nxt]:
                indeg[nxt] -= 1
                if indeg[nxt] == 0:
                    active[nxt] = False
                    queue.append(nxt)
    return [i for i in range(m) if active[i]]


def estimate_spectral_radius_sparse(
    m: int,
    rows_int: list[list[tuple[int, int]]],
    den: int = CERT_DEN,
    max_iters: int = 250,
) -> tuple[float, float, float]:
    """Deterministic sparse power iteration on the peeled cyclic core of `M_int / den`.

    Returns `(rho_est, cw_lower, cw_upper)` using Collatz-Wielandt bounds on the
    strongly cyclic core (with shift `+ 0.25 * I` to damp period-k oscillation on
    bipartite/cyclic graphs without altering the Perron eigenvector).
    """
    core = peel_cyclic_core(m, rows_int)
    if not core:
        return 0.0, 0.0, 0.0

    idx = {u: i for i, u in enumerate(core)}
    k = len(core)
    dst_list: list[int] = []
    src_list: list[int] = []
    val_list: list[float] = []
    inv_den = 1.0 / float(den)
    for r in core:
        ri = idx[r]
        for c, val in rows_int[r]:
            ci = idx.get(c)
            if ci is not None and val > 0:
                dst_list.append(ri)
                src_list.append(ci)
                val_list.append(val * inv_den)
    if not dst_list:
        return 0.0, 0.0, 0.0

    dst_arr = np.asarray(dst_list, dtype=np.intp)
    src_arr = np.asarray(src_list, dtype=np.intp)
    val_arr = np.asarray(val_list, dtype=np.float64)

    # Shifted power iteration (M + shift * I) preserves Perron vector and kills cyclic parity
    shift = 0.25
    v = np.ones(k, dtype=np.float64)
    for _ in range(max_iters):
        mv = np.bincount(dst_arr, weights=val_arr * v[src_arr], minlength=k)
        nv = shift * v + mv
        mx = float(nv.max())
        if mx <= 0.0:
            return 0.0, 0.0, 0.0
        v = nv / mx

    mv = np.bincount(dst_arr, weights=val_arr * v[src_arr], minlength=k)
    mask = v > 1e-15
    if not np.any(mask):
        return 0.0, 0.0, 0.0
    ratios = mv[mask] / v[mask]
    lo = float(ratios.min())
    hi = float(ratios.max())
    den_q = float(np.dot(v, v))
    est = float(np.dot(v, mv) / den_q) if den_q > 0.0 else 0.5 * (lo + hi)
    return est, lo, hi


def build_unweighted_cert(op: dict[str, Any]) -> dict[str, Any]:
    """Construct the exact rational unweighted Dobrushin `l_inf` certificate (`w = 1`)."""
    m = op["m"]
    den = op["den"]
    rows_int = op["rows_int"]
    row_sums = [sum(val for _, val in row) for row in rows_int]
    num_inf = max(row_sums) if row_sums else 0
    certified = num_inf < den
    return {
        "kind": "unweighted_dobrushin_linf",
        "m": m,
        "den": den,
        "num": int(num_inf),
        "rho_exact": float(num_inf) / float(den),
        "certified_contractive": bool(certified),
        "w": [1] * m if certified else None,
        "rows_int": rows_int,
        "edges": op["edges"],
        "q_covered": op["q_covered"],
    }


def _exact_weighted_num(
    rows_int: list[list[tuple[int, int]]],
    w: list[int],
) -> int:
    """Compute exact `max_e ceil((∑_{e'} M_{e,e'} w_{e'}) / w_e)` in pure Python ints."""
    best = 0
    for r, row in enumerate(rows_int):
        acc = 0
        for c, val in row:
            acc += val * w[c]
        wr = w[r]
        ratio_ceil = (acc + wr - 1) // wr
        if ratio_ceil > best:
            best = ratio_ceil
    return best


def build_weighted_nb_cert(op: dict[str, Any]) -> dict[str, Any]:
    """Construct an exact integer Collatz-Wielandt non-backtracking certificate (`w > 0`).

    Matches Lean 4.34.1 `ContractionCert m`:
      - If acyclic (`rho(M_NB) = 0`), constructs exact bottom-up topological weights
        `w > 0` satisfying `∑ M[e, e'] w[e'] ≤ num_w * w[e]` with `num_w < den`
        (matching Lean Theorem 19 `acyclic_nonbacktracking_admits_contraction_cert`).
      - If cyclic with `rho(M_NB) < 1`, runs matrix-free monotone Neumann iteration
        `v = 1 + (1 / gamma) M v` for `gamma ∈ (rho, 1)`, quantizes `w = ceil(S * v)`,
        and verifies `num_w = max_e ceil((M w)_e / w_e) < den` in exact integers.
    """
    m = op["m"]
    den = op["den"]
    rows_int = op["rows_int"]
    if m == 0:
        return {
            "kind": "weighted_nb_spectral",
            "m": 0,
            "den": den,
            "num": 0,
            "rho_nb_est": 0.0,
            "rho_w_exact": 0.0,
            "acyclic": True,
            "certified_contractive": True,
            "w": [],
            "rows_int": rows_int,
            "edges": op["edges"],
            "q_covered": op["q_covered"],
        }

    is_acyc, topo = kahn_topological_order(m, rows_int)
    if is_acyc:
        # Target contraction factor 0.5 (or tighter); bottom-up exact integer weights!
        target_num = den // 2
        w = [1] * m
        for r in topo:
            acc = sum(val * w[c] for c, val in rows_int[r])
            if acc > 0:
                w[r] = max(1, (acc + target_num - 1) // target_num)
        num_w = _exact_weighted_num(rows_int, w)
        assert num_w < den, f"Acyclic topological cert failed unexpectedly: {num_w} >= {den}"
        return {
            "kind": "weighted_nb_spectral",
            "m": m,
            "den": den,
            "num": int(num_w),
            "rho_nb_est": 0.0,
            "rho_w_exact": float(num_w) / float(den),
            "acyclic": True,
            "certified_contractive": True,
            "w": w,
            "rows_int": rows_int,
            "edges": op["edges"],
            "q_covered": op["q_covered"],
        }

    rho_est, cw_lo, cw_hi = estimate_spectral_radius_sparse(m, rows_int, den)
    # Try exact integer Collatz-Wielandt construction whenever rho_est < 1.0
    best_w: list[int] | None = None
    best_num: int | None = None
    if rho_est < 0.9999:
        dst_all: list[int] = []
        src_all: list[int] = []
        val_all: list[float] = []
        inv_den = 1.0 / float(den)
        for r in range(m):
            for c, val in rows_int[r]:
                if val > 0:
                    dst_all.append(r)
                    src_all.append(c)
                    val_all.append(val * inv_den)
        dst_arr = np.asarray(dst_all, dtype=np.intp)
        src_arr = np.asarray(src_all, dtype=np.intp)
        val_arr = np.asarray(val_all, dtype=np.float64)

        gammas = [
            min(0.9995, 0.5 * (rho_est + 1.0)),
            min(0.9998, 0.25 * rho_est + 0.75),
            0.9999,
        ]
        for gamma in gammas:
            if gamma <= rho_est or gamma >= 1.0:
                continue
            inv_gamma = 1.0 / gamma
            v = np.ones(m, dtype=np.float64)
            diverged = False
            for _ in range(400):
                mv = np.bincount(dst_arr, weights=val_arr * v[src_arr], minlength=m)
                nv = 1.0 + inv_gamma * mv
                mx = float(nv.max())
                if mx > 1e12 or not math.isfinite(mx):
                    diverged = True
                    break
                diff = float(np.abs(nv - v).max())
                v = nv
                if diff < 1e-9 * mx:
                    break
            if diverged:
                continue
            # Platform-invariant quantization: round to 9 decimals before integer ceiling
            scale = 10_000.0
            w_cand = [max(1, int(math.ceil(scale * round(float(vi), 9)))) for vi in v]
            num_cand = _exact_weighted_num(rows_int, w_cand)
            if num_cand < den:
                best_w = w_cand
                best_num = num_cand
                break

    certified = best_w is not None and best_num is not None and best_num < den
    return {
        "kind": "weighted_nb_spectral",
        "m": m,
        "den": den,
        "num": int(best_num) if certified else None,
        "rho_nb_est": float(rho_est),
        "rho_cw_lo": float(cw_lo),
        "rho_cw_hi": float(cw_hi),
        "rho_w_exact": (float(best_num) / float(den)) if certified else None,
        "acyclic": False,
        "certified_contractive": bool(certified),
        "w": best_w,
        "rows_int": rows_int,
        "edges": op["edges"],
        "q_covered": op["q_covered"],
    }


def compute_aposteriori_bound_int(
    num: int,
    den: int,
    delta_int: int,
    w_max: int,
) -> int:
    """Exact integer ceiling of Lean Theorem 5 Banach bound `den * delta * w_max / (den - num)`."""
    gap = den - num
    if gap <= 0:
        raise ValueError("Non-contractive certificate: den - num <= 0")
    return (den * delta_int * w_max + gap - 1) // gap


def verify_contraction_certificate(
    prob: fg.Problem,
    cert: dict[str, Any],
    require_readout_coverage: bool = False,
    delta_int: int | None = None,
    claimed_bound_int: int | None = None,
) -> tuple[bool, str]:
    """Independent zero-float exact-integer verifier for a DCF-25 contraction certificate.

    Re-derives the required non-backtracking graph and quantized coupling lower bounds
    directly from `prob`, then checks every field of Lean 4.34.1 `ContractionCert m`
    in pure Python arbitrary-precision integer arithmetic.
    """
    den = cert.get("den")
    num = cert.get("num")
    w = cert.get("w")
    rows_int = cert.get("rows_int")
    edges = cert.get("edges")

    if not isinstance(den, int) or isinstance(den, bool) or den <= 0:
        return False, "invalid_denominator: den must be a positive integer"
    if not isinstance(num, int) or isinstance(num, bool) or num < 0 or num >= den:
        return False, "invalid_contraction_num: must satisfy 0 <= num < den"

    expected = extract_nb_operator(prob, den=den)
    m_exp = expected["m"]

    if cert.get("m") != m_exp:
        return False, f"dimension_mismatch: cert m={cert.get('m')} != expected {m_exp}"
    if not isinstance(edges, list) or len(edges) != m_exp or [tuple(e) for e in edges] != expected["edges"]:
        return False, "edge_set_mismatch: cert edges do not match query-component E_NB"
    if not isinstance(w, list) or len(w) != m_exp:
        return False, "weight_vector_length_mismatch"
    for i, wi in enumerate(w):
        if not isinstance(wi, int) or isinstance(wi, bool) or wi <= 0:
            return False, f"non_positive_weight: w[{i}]={wi!r}"
    if not isinstance(rows_int, list) or len(rows_int) != m_exp:
        return False, "matrix_row_count_mismatch"

    # Check every required coupling entry is present and NOT understated
    for r in range(m_exp):
        row = rows_int[r]
        if not isinstance(row, list):
            return False, f"malformed_row:{r}"
        cert_map: dict[int, int] = {}
        for item in row:
            if not (isinstance(item, (list, tuple)) and len(item) == 2):
                return False, f"malformed_entry:{r}"
            c, val = item
            if not (isinstance(c, int) and not isinstance(c, bool) and 0 <= c < m_exp):
                return False, f"invalid_column_index:{r}:{c}"
            if not (isinstance(val, int) and not isinstance(val, bool) and val >= 0):
                return False, f"negative_matrix_entry:{r}:{c}"
            if c in cert_map:
                return False, f"duplicate_column_entry:{r}:{c}"
            cert_map[c] = val
        for c_req, val_req in expected["rows_int"][r]:
            if c_req not in cert_map:
                return False, f"missing_nb_edge:({r},{c_req})"
            if cert_map[c_req] < val_req:
                return False, f"understated_coupling:({r},{c_req}) {cert_map[c_req]} < {val_req}"

    # Check exact Lean ContractionCert row-sum inequality: ∑_j M_{ij} w_j <= num * w_i
    for r in range(m_exp):
        lhs = 0
        for c, val in rows_int[r]:
            lhs += val * w[c]
        rhs = num * w[r]
        if lhs > rhs:
            return False, f"row_contraction_violated:row={r} lhs={lhs} > rhs={rhs}"

    # Optional readout-coverage check (`Z_readout`)
    if require_readout_coverage:
        if cert.get("q_covered") is not True or not expected["q_covered"]:
            return False, "readout_uncovered: multi-variable query not covered by any single factor"
    elif "q_covered" in cert and bool(cert["q_covered"]) != bool(expected["q_covered"]):
        return False, "forged_readout_coverage_flag"

    # Optional Banach a posteriori error bound check (Lean Theorem 5)
    if delta_int is not None or claimed_bound_int is not None:
        if (
            not isinstance(delta_int, int)
            or isinstance(delta_int, bool)
            or delta_int < 0
            or not isinstance(claimed_bound_int, int)
            or isinstance(claimed_bound_int, bool)
            or claimed_bound_int < 0
        ):
            return False, "invalid_aposteriori_bound_args"
        w_max = max(w) if w else 1
        lhs_b = (den - num) * claimed_bound_int
        rhs_b = den * delta_int * w_max
        if lhs_b < rhs_b:
            return False, f"forged_aposteriori_bound: (den-num)*B={lhs_b} < den*delta*W={rhs_b}"

    return True, "VALID"


def certify_problem(prob: fg.Problem, den: int = CERT_DEN) -> dict[str, Any]:
    """Compute both exact certificates (`rho_inf` and `rho_nb`) and patch-join status."""
    op = extract_nb_operator(prob, den=den)
    c_inf = build_unweighted_cert(op)
    c_nb = build_weighted_nb_cert(op)

    # Independently verify every claimed positive certificate!
    inf_verified = False
    if c_inf["certified_contractive"]:
        ok, reason = verify_contraction_certificate(prob, c_inf)
        assert ok, f"Internal error: unweighted cert failed verification: {reason}"
        inf_verified = True

    nb_verified = False
    if c_nb["certified_contractive"]:
        ok, reason = verify_contraction_certificate(prob, c_nb)
        assert ok, f"Internal error: weighted NB cert failed verification: {reason}"
        nb_verified = True

    # Directed CHS-01 patch join: U_acyc ∪ U_inf ∪ U_nb
    patch_safe_spec = bool(c_nb["acyclic"] or inf_verified or nb_verified)
    patch_safe_full = bool(patch_safe_spec and op["q_covered"])
    return {
        "m": op["m"],
        "q_covered": bool(op["q_covered"]),
        "acyclic": bool(c_nb["acyclic"]),
        "rho_inf": float(c_inf["rho_exact"]),
        "rho_inf_num": int(c_inf["num"]),
        "rho_inf_den": int(c_inf["den"]),
        "safe_rho_inf": inf_verified,
        "safe_rho_inf_cov": bool(inf_verified and op["q_covered"]),
        "rho_nb": float(c_nb["rho_nb_est"]),
        "rho_nb_cert_exact": c_nb["rho_w_exact"],
        "rho_nb_cert_num": c_nb["num"],
        "safe_rho_nb": nb_verified,
        "safe_rho_nb_cov": bool(nb_verified and op["q_covered"]),
        "safe_patch_join_spec": patch_safe_spec,
        "safe_patch_join_full": patch_safe_full,
        "cert_inf": c_inf,
        "cert_nb": c_nb,
    }
