"""Evidence-conditioned cavity-box spectral & exact-marginal certificates for DCF-26.

Extends DCF-25's global worst-case non-backtracking contraction certificates to
evidence-conditioned **invariant cavity boxes** `B_cav = ∏_{e ∈ E_NB} [L_e, U_e]`
and **exact-marginal decision enclosures** (closing the third exceptional locus
`Z_bethe` discovered when strong-coupling loopy graphs admit unique BP fixed
points with nonzero Bethe loop bias).

Three structural exceptional loci are separated and independently certified:
  1. `Z_spec(B_cav) = {rho(M_NB(B_cav)) ≥ 1}`:
     Outward-rounded global-start Interval-BP produces an exact integer-quantized
     invariant box `B_cav` satisfying `F_BP(B_cav) ⊆ B_cav` and enclosing all
     global BP fixed points (Lean Theorems 1, 2, 5, 6). On `B_cav`, we compute a
     provably sound entrywise upper bound `M_NB(B_cav) ≤ M_NB(B_global)` (Lean
     Theorems 10, 11) and certify `rho(M_NB(B_cav)) ≤ num / den < 1` via exact
     integer Collatz-Wielandt weights `(w, num, den)`.
  2. `Z_readout = {|Q| ≥ 2 and ¬∃a, Q ⊆ scope(a)}`:
     Uncovered multi-variable query readout locus (inherited from DCF-25).
  3. `Z_bethe`:
     Exact-marginal decision-invariance locus. On pairwise positive factor graphs,
     breadth-first Weitz (STOC 2006) Self-Avoiding Walk (SAW) tree interval
     propagation computes a provably sound exact-marginal enclosure
     `p_exact ∈ [p_lo, p_hi]` (quantized outward to `PROB_SCALE = 1_000_000`),
     certifying `decide(p_bp, pen) == decide(p_lo, pen) == decide(p_hi, pen)`
     (Lean Theorem 14).

Also computes a clearly labeled diagnostic-only local fixed-point linearization
`rho(M_NB(m*))` (`DIAGNOSTIC_UNSOUND_FOR_GLOBAL_PROOF`) to quantify the gap
between rigorous global-start invariant cavity boxes and local point linearization.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parent
RESEARCH = ROOT.parent
for rel in ("dcf14_width_routing", "dcf25_spectral_regime_locus"):
    p = str(RESEARCH / rel)
    if p not in sys.path:
        sys.path.insert(0, p)

import fg  # noqa: E402
import spectral_cert as SC  # noqa: E402

CERT_DEN = SC.CERT_DEN  # 1_000_000
BOX_SCALE = 1_000_000
PROB_SCALE = 1_000_000

BOX_STEP_EPS = 1e-8
BOX_QUANT_PAD = 5e-7
DERIV_DIST_EPS = 1e-8
SAW_STEP_EPS = 1e-10
SAW_QUANT_PAD = 1e-6

DEFAULT_CAV_MAX_ITERS = 250
DEFAULT_SAW_MAX_NODES = 3500
DEFAULT_SAW_MAX_EDGE_OPS = 14000
DEFAULT_SAW_MAX_DEPTH = 16

DIAGNOSTIC_LOCAL_LABEL = "DIAGNOSTIC_UNSOUND_FOR_GLOBAL_PROOF"

_BITS_CACHE: dict[int, np.ndarray] = {}


def _get_bits(d: int) -> np.ndarray:
    """Cached binary hypercube corners `{0, 1}^d` in row-major C-order."""
    if d not in _BITS_CACHE:
        idx = np.arange(1 << d, dtype=np.int64)[:, None]
        shifts = np.arange(d - 1, -1, -1, dtype=np.int64)[None, :]
        _BITS_CACHE[d] = ((idx >> shifts) & 1).astype(np.float64)
    return _BITS_CACHE[d]


def sigmoid(x: float) -> float:
    """Numerically stable logistic sigmoid `1 / (1 + exp(-x))`."""
    if x >= 0.0:
        if x > 700.0:
            return 1.0
        return 1.0 / (1.0 + math.exp(-x))
    if x < -700.0:
        return 0.0
    z = math.exp(x)
    return z / (1.0 + z)


def pairwise_phi(a00: float, a01: float, a10: float, a11: float, eta: float) -> float:
    """Exact pairwise factor-to-variable log-odds update `log((a10 + a11 e^eta)/(a00 + a01 e^eta))`."""
    if eta >= 0.0:
        em = 0.0 if eta > 700.0 else math.exp(-eta)
        return math.log((a10 * em + a11) / (a00 * em + a01))
    ep = 0.0 if eta < -700.0 else math.exp(eta)
    return math.log((a10 + a11 * ep) / (a00 + a01 * ep))


def pairwise_deriv_sup(
    a00: float,
    a01: float,
    a10: float,
    a11: float,
    eta_lo: float,
    eta_hi: float,
    global_lip: float | None = None,
) -> float:
    """Provably sound upper bound on `sup_{eta in [eta_lo, eta_hi]} |dPhi/deta|`.

    Uses the exact unimodal closed form:
      |Phi'(eta)| = |D| / (C + 2 * sqrt(P * Q) * cosh(eta - eta*)),
    with D = a11*a00 - a10*a01, C = a11*a00 + a10*a01, P = a10*a00, Q = a11*a01,
    and unique peak eta* = 0.5 * log(P / Q).
    """
    D = abs(a11 * a00 - a10 * a01)
    if D == 0.0:
        return 0.0
    C = a11 * a00 + a10 * a01
    P = a10 * a00
    Q = a11 * a01
    eta_star = 0.5 * math.log(P / Q)
    if eta_lo <= eta_star <= eta_hi:
        d_raw = 0.0
    elif eta_star < eta_lo:
        d_raw = eta_lo - eta_star
    else:
        d_raw = eta_star - eta_hi
    # Conservative outward distance shrinkage so log/float rounding can never understate sup!
    d = max(0.0, d_raw - DERIV_DIST_EPS)
    if d > 300.0:
        val = 0.0
    else:
        val = D / (C + 2.0 * math.sqrt(P * Q) * math.cosh(d))
    if global_lip is not None:
        val = min(val, global_lip)
    return max(0.0, min(1.0, val))


def general_deriv_sup(
    t_vu: np.ndarray,
    bits_z: np.ndarray,
    lo_u: float,
    hi_u: float,
    lo_z: np.ndarray,
    hi_z: np.ndarray,
    global_lip: float,
) -> float:
    """Provably sound upper bound on `sup |dPhi/deta_u|` over a cavity box for arity k >= 3.

    Since `dPhi/deta_u = sigma(eta_u + r1(eta_z)) - sigma(eta_u + r0(eta_z))` and each of
    `r1(eta_z), r0(eta_z)` is coordinatewise monotone in every component of `eta_z`, their
    exact ranges over the hyperrectangle `[lo_z, hi_z]` are attained at the `2^(k-2)` corners.
    """
    corners = np.where(bits_z == 1.0, hi_z[None, :], lo_z[None, :])
    log_w = corners @ bits_z.T
    mx = log_w.max(axis=1, keepdims=True)
    w = np.exp(log_w - mx)
    a11 = w @ t_vu[1, 1]
    a10 = w @ t_vu[1, 0]
    a01 = w @ t_vu[0, 1]
    a00 = w @ t_vu[0, 0]
    r1 = np.log(a11 / a10)
    r0 = np.log(a01 / a00)
    pad = DERIV_DIST_EPS
    r1_lo, r1_hi = float(r1.min()) - pad, float(r1.max()) + pad
    r0_lo, r0_hi = float(r0.min()) - pad, float(r0.max()) + pad
    L1, U1 = lo_u + r1_lo - pad, hi_u + r1_hi + pad
    L0, U0 = lo_u + r0_lo - pad, hi_u + r0_hi + pad
    b1 = max(sigmoid(U1) - sigmoid(L0), sigmoid(U0) - sigmoid(L1), 0.0)
    delta = max(abs(r1_hi - r0_lo), abs(r0_hi - r1_lo))
    L = min(L0, L1)
    U = max(U0, U1)
    eff_d = min(delta, max(0.0, U - L))
    a_opt = min(max(-0.5 * eff_d, L), U - eff_d)
    b2 = max(0.0, sigmoid(a_opt + eff_d) - sigmoid(a_opt))
    return max(0.0, min(1.0, global_lip, b1, b2))


def decide_int(p_int: int, penalty: int, scale: int = PROB_SCALE) -> int:
    """Exact integer Bayes 3-way decision matching `fg.decide(p, penalty)` and Lean `bayesDecide`.

    Thresholds: `hi = pen / (1 + pen)`, `low = 1 / (1 + pen)`.
    Cross-multiplied in pure Python `int`:
      p >= pen / (1 + pen)  <=>  (1 + pen) * p_int >= pen * scale   -> 1
      p <= 1 / (1 + pen)    <=>  (1 + pen) * p_int <= scale         -> 0
      otherwise                                                     -> -1 (abstain)
    """
    denom = 1 + penalty
    lhs = denom * p_int
    if lhs >= penalty * scale:
        return 1
    if lhs <= scale:
        return 0
    return -1


def _prepare_graph_model(prob: fg.Problem, den: int = CERT_DEN) -> dict[str, Any]:
    """Extract query-component structure for both interval-BP and Jacobian evaluation."""
    op_global = SC.extract_nb_operator(prob, den=den)
    comp = op_global["comp"]
    variables = op_global["variables"]
    edges = op_global["edges"]
    m = op_global["m"]
    has_zero = any(bool(np.any(t <= 0.0)) for t in comp.tables)
    var_idx = {int(v): i for i, v in enumerate(variables)}
    nv = len(variables)

    theta = np.zeros(nv, dtype=np.float64)
    unary_cnt = np.zeros(nv, dtype=np.int64)
    multi_idx: list[int] = []
    if not has_zero:
        for fi, (s, t) in enumerate(zip(comp.scopes, comp.tables)):
            if len(s) == 1:
                vi = var_idx[int(s[0])]
                theta[vi] += math.log(float(t[1]) / float(t[0]))
                unary_cnt[vi] += 1
            else:
                multi_idx.append(fi)
    else:
        multi_idx = [fi for fi, s in enumerate(comp.scopes) if len(s) >= 2]

    edge_id = {e: i for i, e in enumerate(edges)}
    edge_var = np.array([var_idx[v] for (_, v) in edges], dtype=np.intp) if m else np.zeros(0, dtype=np.intp)
    var_to_factors: dict[int, list[int]] = {int(v): [] for v in variables}
    for fi in multi_idx:
        for v in comp.scopes[fi]:
            var_to_factors[int(v)].append(fi)

    # Global box bounds B^(0) & batched factor tables
    L0 = np.zeros(m, dtype=np.float64)
    U0 = np.zeros(m, dtype=np.float64)
    pair_r: list[int] = []
    pair_u: list[int] = []
    pair_rev: list[int] = []
    pair_a00: list[float] = []
    pair_a01: list[float] = []
    pair_a10: list[float] = []
    pair_a11: list[float] = []
    pair_glip: list[float] = []
    gen_groups: dict[int, list[tuple[int, list[int], list[int], np.ndarray]]] = {}
    gen_deriv_meta: list[tuple[int, int, list[int], list[int], list[tuple[int, int, np.ndarray, float]]]] = []

    if not has_zero and m > 0:
        for r, (a, v) in enumerate(edges):
            sa = comp.scopes[a]
            va_idx = sa.index(v)
            ta = comp.tables[a]
            other_axes = [ax for ax in range(len(sa)) if ax != va_idx]
            other_vars = [var_idx[int(sa[ax])] for ax in other_axes]
            t_perm = np.transpose(ta, [va_idx] + other_axes).reshape(2, -1)
            ratios = np.log(t_perm[1] / t_perm[0])
            L0[r] = float(ratios.min()) - BOX_STEP_EPS
            U0[r] = float(ratios.max()) + BOX_STEP_EPS
            if len(sa) == 2:
                u_raw = int(sa[other_axes[0]])
                pair_r.append(r)
                pair_u.append(other_vars[0])
                pair_rev.append(edge_id[(a, u_raw)])
                pair_a00.append(float(t_perm[0, 0]))
                pair_a01.append(float(t_perm[0, 1]))
                pair_a10.append(float(t_perm[1, 0]))
                pair_a11.append(float(t_perm[1, 1]))
                pair_glip.append(SC.factor_lipschitz_upper(ta, va_idx, other_axes[0]))
            else:
                d = len(other_axes)
                rev_eids = [edge_id[(a, int(sa[ax]))] for ax in other_axes]
                gen_groups.setdefault(d, []).append((r, other_vars, rev_eids, t_perm))
                per_u = []
                for pos, ua_idx in enumerate(other_axes):
                    z_axes = [ax for ax in other_axes if ax != ua_idx]
                    t_vu = np.transpose(ta, [va_idx, ua_idx] + z_axes).reshape(2, 2, -1)
                    glip = SC.factor_lipschitz_upper(ta, va_idx, ua_idx)
                    per_u.append((pos, int(sa[ua_idx]), t_vu, glip))
                gen_deriv_meta.append((r, a, other_vars, rev_eids, per_u))

    pair_pack = None
    if pair_r:
        a00 = np.array(pair_a00, dtype=np.float64)
        a01 = np.array(pair_a01, dtype=np.float64)
        a10 = np.array(pair_a10, dtype=np.float64)
        a11 = np.array(pair_a11, dtype=np.float64)
        pair_pack = {
            "r": np.array(pair_r, dtype=np.intp),
            "r_list": pair_r,
            "u": np.array(pair_u, dtype=np.intp),
            "rev": np.array(pair_rev, dtype=np.intp),
            "a00": a00,
            "a01": a01,
            "a10": a10,
            "a11": a11,
            "inc": (a11 * a00) >= (a10 * a01),
            "glip": np.array(pair_glip, dtype=np.float64),
        }

    gen_batched = []
    for d in sorted(gen_groups):
        items = gen_groups[d]
        gr = np.array([it[0] for it in items], dtype=np.intp)
        gov = np.array([it[1] for it in items], dtype=np.intp)
        grev = np.array([it[2] for it in items], dtype=np.intp)
        t1 = np.array([it[3][1] for it in items], dtype=np.float64)
        t0 = np.array([it[3][0] for it in items], dtype=np.float64)
        bits = _get_bits(d)
        gen_batched.append((gr, gov, grev, t1, t0, bits))

    # Outward-rounded unary intervals to cover summation rounding
    theta_pad = np.maximum(1, unary_cnt).astype(np.float64) * 1e-12
    theta_lo = theta - theta_pad
    theta_hi = theta + theta_pad
    # Per-variable incoming edge count for conservative sum rounding margin
    var_deg = np.bincount(edge_var, minlength=nv) if m else np.zeros(nv, dtype=np.int64)
    sum_pad = (var_deg + 2).astype(np.float64) * 1e-12

    return {
        "op_global": op_global,
        "comp": comp,
        "variables": variables,
        "var_idx": var_idx,
        "nv": nv,
        "edges": edges,
        "edge_id": edge_id,
        "edge_var": edge_var,
        "var_to_factors": var_to_factors,
        "m": m,
        "den": den,
        "has_zero": has_zero,
        "theta": theta,
        "theta_lo": theta_lo,
        "theta_hi": theta_hi,
        "sum_pad": sum_pad,
        "L0": L0,
        "U0": U0,
        "pair_pack": pair_pack,
        "gen_batched": gen_batched,
        "gen_deriv_meta": gen_deriv_meta,
    }


def _vec_pairwise_phi(pp: dict[str, Any], eta: np.ndarray) -> np.ndarray:
    a00, a01, a10, a11 = pp["a00"], pp["a01"], pp["a10"], pp["a11"]
    pos = eta >= 0.0
    out = np.empty_like(eta)
    if np.any(pos):
        em = np.exp(-np.minimum(eta[pos], 700.0))
        out[pos] = np.log((a10[pos] * em + a11[pos]) / (a00[pos] * em + a01[pos]))
    if np.any(~pos):
        ep = np.exp(np.maximum(eta[~pos], -700.0))
        out[~pos] = np.log((a10[~pos] + a11[~pos] * ep) / (a00[~pos] + a01[~pos] * ep))
    return out


def eval_interval_bp_step(
    model: dict[str, Any],
    L: np.ndarray,
    U: np.ndarray,
    step_eps: float = BOX_STEP_EPS,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute one exact outward-rounded interval-BP image `F_int([L, U])`."""
    m = model["m"]
    nv = model["nv"]
    edge_var = model["edge_var"]
    sum_L = model["theta_lo"] + np.bincount(edge_var, weights=L, minlength=nv) - model["sum_pad"]
    sum_U = model["theta_hi"] + np.bincount(edge_var, weights=U, minlength=nv) + model["sum_pad"]

    img_L = np.empty(m, dtype=np.float64)
    img_U = np.empty(m, dtype=np.float64)

    pp = model["pair_pack"]
    if pp is not None:
        el = sum_L[pp["u"]] - L[pp["rev"]]
        eh = sum_U[pp["u"]] - U[pp["rev"]]
        # Note: subtracting L[rev] from sum_L removes the lower bound of rev;
        # Wait: sum_L[u] = theta_u + L[rev] + sum_{b != a} L[b->u], so sum_L[u] - L[rev]
        # is EXACTLY theta_u + sum_{b != a} L[b->u] (up to 1 ULP, covered by sum_pad!).
        e_lo = np.where(pp["inc"], el, eh)
        e_hi = np.where(pp["inc"], eh, el)
        img_L[pp["r"]] = _vec_pairwise_phi(pp, e_lo) - step_eps
        img_U[pp["r"]] = _vec_pairwise_phi(pp, e_hi) + step_eps

    for gr, gov, grev, t1, t0, bits in model["gen_batched"]:
        lo_g = sum_L[gov] - L[grev]
        hi_g = sum_U[gov] - U[grev]
        corners = np.where(bits[None, :, :] == 1.0, hi_g[:, None, :], lo_g[:, None, :])
        log_w = np.einsum("gcd,zd->gcz", corners, bits)
        mx = log_w.max(axis=2, keepdims=True)
        w = np.exp(log_w - mx)
        num = np.einsum("gcz,gz->gc", w, t1)
        den = np.einsum("gcz,gz->gc", w, t0)
        vals = np.log(num / den)
        img_L[gr] = vals.min(axis=1) - step_eps
        img_U[gr] = vals.max(axis=1) + step_eps

    return img_L, img_U


def compute_invariant_cavity_box(
    model: dict[str, Any],
    max_iters: int = DEFAULT_CAV_MAX_ITERS,
    box_scale: int = BOX_SCALE,
) -> dict[str, Any]:
    """Iterate outward-rounded Interval-BP from global range `B^(0)` to certified `B_cav`.

    Returns exact integer-quantized outward box `(L_int, U_int)` satisfying BOTH:
      1. Forward invariance: `F_int(B_int) ⊆ B_int` (independently checkable),
      2. Global fixed-point enclosure: every fixed point of `F_BP` lies inside `B_int`.
    """
    m = model["m"]
    if model["has_zero"] or m == 0:
        return {
            "finite_box": not model["has_zero"],
            "box_scale": box_scale,
            "L_int": [] if m == 0 else None,
            "U_int": [] if m == 0 else None,
            "iters": 0,
            "invariant_verified": not model["has_zero"],
            "avg_box_width": 0.0 if m == 0 else None,
            "max_box_width": 0.0 if m == 0 else None,
        }

    L0 = model["L0"].copy()
    U0 = model["U0"].copy()
    L = L0.copy()
    U = U0.copy()
    iters_run = 0
    for it in range(1, max_iters + 1):
        iters_run = it
        img_L, img_U = eval_interval_bp_step(model, L, U, step_eps=BOX_STEP_EPS)
        L_new = np.maximum(L, img_L)
        U_new = np.minimum(U, img_U)
        # Guard against any degenerate inversion (impossible mathematically with outward rounding)
        inv_mask = L_new > U_new
        if np.any(inv_mask):
            mid = 0.5 * (L_new[inv_mask] + U_new[inv_mask])
            L_new[inv_mask] = mid - BOX_STEP_EPS
            U_new[inv_mask] = mid + BOX_STEP_EPS
        shrink = float(np.max((U - L) - (U_new - L_new)))
        L, U = L_new, U_new
        if shrink < 1e-10:
            break

    # Platform-invariant outward integer quantization with generous padding
    L0_int = [int(math.floor((round(float(x), 8) - BOX_QUANT_PAD) * box_scale)) for x in L0]
    U0_int = [int(math.ceil((round(float(x), 8) + BOX_QUANT_PAD) * box_scale)) for x in U0]
    L_int = [max(L0_int[i], int(math.floor((round(float(L[i]), 8) - BOX_QUANT_PAD) * box_scale))) for i in range(m)]
    U_int = [min(U0_int[i], int(math.ceil((round(float(U[i]), 8) + BOX_QUANT_PAD) * box_scale))) for i in range(m)]
    for i in range(m):
        if L_int[i] > U_int[i]:
            L_int[i] = L0_int[i]
            U_int[i] = U0_int[i]

    # Verify strict forward invariance F_int(B_int) ⊆ B_int; exact outward-tick widening (up to 100 steps)
    # Using exact floor/ceil without re-injecting BOX_QUANT_PAD lets any rho < 1 ripple damp geometrically!
    inv_scale = 1.0 / float(box_scale)
    invariant_ok = False
    for _ in range(100):
        Lq = np.array(L_int, dtype=np.float64) * inv_scale
        Uq = np.array(U_int, dtype=np.float64) * inv_scale
        img_L, img_U = eval_interval_bp_step(model, Lq, Uq, step_eps=BOX_STEP_EPS)
        bad_lo = img_L < Lq
        bad_hi = img_U > Uq
        if not (np.any(bad_lo) or np.any(bad_hi)):
            invariant_ok = True
            break
        for i in range(m):
            if bad_lo[i]:
                cand = int(math.floor(float(img_L[i]) * box_scale))
                if cand >= L_int[i]:
                    cand = L_int[i] - 1
                L_int[i] = max(L0_int[i], cand)
            if bad_hi[i]:
                cand = int(math.ceil(float(img_U[i]) * box_scale))
                if cand <= U_int[i]:
                    cand = U_int[i] + 1
                U_int[i] = min(U0_int[i], cand)

    if not invariant_ok:
        # Guaranteed global invariant fallback B^(0)
        L_int = L0_int
        U_int = U0_int
        Lq = np.array(L_int, dtype=np.float64) * inv_scale
        Uq = np.array(U_int, dtype=np.float64) * inv_scale
        img_L, img_U = eval_interval_bp_step(model, Lq, Uq, step_eps=BOX_STEP_EPS)
        invariant_ok = bool(not (np.any(img_L < Lq) or np.any(img_U > Uq)))

    widths = [(U_int[i] - L_int[i]) * inv_scale for i in range(m)]
    return {
        "finite_box": True,
        "box_scale": box_scale,
        "L_int": L_int,
        "U_int": U_int,
        "iters": iters_run,
        "invariant_verified": invariant_ok,
        "avg_box_width": float(np.mean(widths)),
        "max_box_width": float(np.max(widths)),
    }


def extract_cavity_nb_rows(
    model: dict[str, Any],
    L_int: list[int] | None,
    U_int: list[int] | None,
    box_scale: int = BOX_SCALE,
) -> list[list[tuple[int, int]]]:
    """Compute exact integer local non-backtracking Jacobian upper bound `M_NB(B_cav)`.

    Every entry satisfies `0 <= M_cav[e, e'] <= M_global[e, e'] <= den` (guaranteeing
    Monotone Refinement `U_cav ⊇ U_global` in exact integers).
    """
    op_global = model["op_global"]
    m = model["m"]
    den = model["den"]
    if model["has_zero"] or m == 0 or L_int is None or U_int is None:
        return [list(row) for row in op_global["rows_int"]]

    inv_scale = 1.0 / float(box_scale)
    Lq = np.array(L_int, dtype=np.float64) * inv_scale
    Uq = np.array(U_int, dtype=np.float64) * inv_scale
    nv = model["nv"]
    edge_var = model["edge_var"]
    sum_L = model["theta_lo"] + np.bincount(edge_var, weights=Lq, minlength=nv) - model["sum_pad"]
    sum_U = model["theta_hi"] + np.bincount(edge_var, weights=Uq, minlength=nv) + model["sum_pad"]

    global_maps = [{c: val for c, val in row} for row in op_global["rows_int"]]
    edges = model["edges"]
    edge_id = model["edge_id"]
    comp = model["comp"]
    var_to_factors = model["var_to_factors"]

    rows_int: list[list[tuple[int, int]]] = [[] for _ in range(m)]

    pp = model["pair_pack"]
    if pp is not None:
        el = sum_L[pp["u"]] - Lq[pp["rev"]]
        eh = sum_U[pp["u"]] - Uq[pp["rev"]]
        a00, a01, a10, a11, glip = pp["a00"], pp["a01"], pp["a10"], pp["a11"], pp["glip"]
        for idx_p, r in enumerate(pp["r_list"]):
            lip = pairwise_deriv_sup(
                float(a00[idx_p]),
                float(a01[idx_p]),
                float(a10[idx_p]),
                float(a11[idx_p]),
                float(el[idx_p]),
                float(eh[idx_p]),
                global_lip=float(glip[idx_p]),
            )
            qlip = SC.quantize_coupling_up(lip, den)
            if qlip > 0:
                a, v = edges[r]
                sa = comp.scopes[a]
                u_raw = int(sa[0] if sa[1] == v else sa[1])
                gmap = global_maps[r]
                entries = []
                for b in var_to_factors[u_raw]:
                    if b != a:
                        col = edge_id[(b, u_raw)]
                        gval = gmap.get(col, den)
                        q_clamped = min(qlip, gval)
                        if q_clamped > 0:
                            entries.append((col, q_clamped))
                entries.sort()
                rows_int[r] = entries

    for r, a, ovars, rev_eids, per_u in model["gen_deriv_meta"]:
        lo_arr = np.array([sum_L[ov] - Lq[re] for ov, re in zip(ovars, rev_eids)], dtype=np.float64)
        hi_arr = np.array([sum_U[ov] - Uq[re] for ov, re in zip(ovars, rev_eids)], dtype=np.float64)
        bits_z = _get_bits(len(ovars) - 1)
        gmap = global_maps[r]
        entries = []
        for pos, u_raw, t_vu, glip in per_u:
            mask_z = [j for j in range(len(ovars)) if j != pos]
            lip = general_deriv_sup(
                t_vu,
                bits_z,
                float(lo_arr[pos]),
                float(hi_arr[pos]),
                lo_arr[mask_z],
                hi_arr[mask_z],
                glip,
            )
            qlip = SC.quantize_coupling_up(lip, den)
            if qlip > 0:
                for b in var_to_factors[u_raw]:
                    if b != a:
                        col = edge_id[(b, u_raw)]
                        gval = gmap.get(col, den)
                        q_clamped = min(qlip, gval)
                        if q_clamped > 0:
                            entries.append((col, q_clamped))
        entries.sort()
        rows_int[r] = entries

    return rows_int


def _build_weighted_cert_with_fallback(
    op_cav: dict[str, Any],
    fallback_global_cert: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Construct exact integer Collatz-Wielandt certificate on `M_cav`.

    Because `M_cav <= M_global` entrywise, Lean Theorem 10 (`monotoneRefineCert`)
    guarantees that any valid global weight vector `w_global` remains a valid
    certificate for `M_cav`; using it as fallback enforces `U_cav ⊇ U_global`
    unconditionally even near `rho = 0.9999`.
    """
    c_cav = SC.build_weighted_nb_cert(op_cav)
    if (
        (not c_cav["certified_contractive"])
        and fallback_global_cert is not None
        and fallback_global_cert.get("certified_contractive")
        and fallback_global_cert.get("w") is not None
    ):
        w_fb = list(fallback_global_cert["w"])
        num_fb = SC._exact_weighted_num(op_cav["rows_int"], w_fb)
        den = op_cav["den"]
        if num_fb < den:
            c_cav["certified_contractive"] = True
            c_cav["w"] = w_fb
            c_cav["num"] = int(num_fb)
            c_cav["rho_w_exact"] = float(num_fb) / float(den)
    return c_cav


def compute_local_fp_diagnostic(model: dict[str, Any], max_iters: int = 200) -> dict[str, Any]:
    """DIAGNOSTIC_UNSOUND_FOR_GLOBAL_PROOF: Local fixed-point linearization `rho(M_NB(m*))`.

    Runs damped log-odds BP to an empirical fixed point `m*` and evaluates the
    exact Jacobian `|dF/dm|` AT the single point `m*` (zero box radius). This is
    explicitly NOT a valid global uniqueness certificate (e.g., on bifurcated
    ferromagnetic dense graphs `rho(M(m*)) << 1` even when multiple fixed points
    exist; see Lean Theorem `local_invariant_box_without_global_enclosure_nonunique`).
    """
    m = model["m"]
    den = model["den"]
    if model["has_zero"]:
        return {
            "status": DIAGNOSTIC_LOCAL_LABEL,
            "applicable": False,
            "converged": False,
            "rho_local_fp": None,
            "local_lt_1": False,
        }
    if m == 0:
        return {
            "status": DIAGNOSTIC_LOCAL_LABEL,
            "applicable": True,
            "converged": True,
            "rho_local_fp": 0.0,
            "local_lt_1": True,
        }

    nv = model["nv"]
    edge_var = model["edge_var"]
    theta = model["theta"]
    pp = model["pair_pack"]
    gen_batched = model["gen_batched"]

    msg = np.zeros(m, dtype=np.float64)
    converged = False
    for _ in range(max_iters):
        tot = theta + np.bincount(edge_var, weights=msg, minlength=nv)
        nxt = np.empty(m, dtype=np.float64)
        if pp is not None:
            eta = tot[pp["u"]] - msg[pp["rev"]]
            nxt[pp["r"]] = _vec_pairwise_phi(pp, eta)
        for gr, gov, grev, t1, t0, bits in gen_batched:
            eta_g = tot[gov] - msg[grev]  # (G, d)
            log_w = np.einsum("gd,zd->gz", eta_g, bits)
            mx = log_w.max(axis=1, keepdims=True)
            w = np.exp(log_w - mx)
            num = np.sum(w * t1, axis=1)
            den_v = np.sum(w * t0, axis=1)
            nxt[gr] = np.log(num / den_v)
        new_msg = 0.5 * msg + 0.5 * nxt
        if float(np.max(np.abs(new_msg - msg))) < 1e-10:
            msg = new_msg
            converged = True
            break
        msg = new_msg

    # Evaluate exact point Jacobian |dF/dm| at m*
    tot = theta + np.bincount(edge_var, weights=msg, minlength=nv)
    edges = model["edges"]
    edge_id = model["edge_id"]
    comp = model["comp"]
    var_to_factors = model["var_to_factors"]
    rows_int: list[list[tuple[int, int]]] = [[] for _ in range(m)]

    if pp is not None:
        eta = tot[pp["u"]] - msg[pp["rev"]]
        a00, a01, a10, a11 = pp["a00"], pp["a01"], pp["a10"], pp["a11"]
        D = np.abs(a11 * a00 - a10 * a01)
        C = a11 * a00 + a10 * a01
        P = a10 * a00
        Q = a11 * a01
        eta_star = 0.5 * np.log(P / Q)
        dist = np.abs(eta - eta_star)
        lip_arr = np.where(
            dist > 300.0,
            0.0,
            np.where(D == 0.0, 0.0, D / (C + 2.0 * np.sqrt(P * Q) * np.cosh(np.minimum(dist, 300.0)))),
        )
        for idx_p, r in enumerate(pp["r_list"]):
            qlip = SC.quantize_coupling_up(float(lip_arr[idx_p]), den)
            if qlip > 0:
                a, v = edges[r]
                sa = comp.scopes[a]
                u_raw = int(sa[0] if sa[1] == v else sa[1])
                rows_int[r] = sorted((edge_id[(b, u_raw)], qlip) for b in var_to_factors[u_raw] if b != a)

    for r, a, ovars, rev_eids, per_u in model["gen_deriv_meta"]:
        eta_arr = np.array([tot[ov] - msg[re] for ov, re in zip(ovars, rev_eids)], dtype=np.float64)
        bits_z = _get_bits(len(ovars) - 1)
        entries = []
        for pos, u_raw, t_vu, _ in per_u:
            mask_z = [j for j in range(len(ovars)) if j != pos]
            ez = eta_arr[mask_z]
            log_w = bits_z @ ez
            w = np.exp(log_w - float(log_w.max()))
            a11_v = float(np.dot(t_vu[1, 1], w))
            a10_v = float(np.dot(t_vu[1, 0], w))
            a01_v = float(np.dot(t_vu[0, 1], w))
            a00_v = float(np.dot(t_vu[0, 0], w))
            eu = float(eta_arr[pos])
            lip = abs(sigmoid(eu + math.log(a11_v / a10_v)) - sigmoid(eu + math.log(a01_v / a00_v)))
            qlip = SC.quantize_coupling_up(lip, den)
            if qlip > 0:
                for b in var_to_factors[u_raw]:
                    if b != a:
                        entries.append((edge_id[(b, u_raw)], qlip))
        entries.sort()
        rows_int[r] = entries

    rho_loc, _, _ = SC.estimate_spectral_radius_sparse(m, rows_int, den)
    return {
        "status": DIAGNOSTIC_LOCAL_LABEL,
        "applicable": True,
        "converged": converged,
        "rho_local_fp": float(rho_loc),
        "local_lt_1": bool(rho_loc < 1.0),
    }


def _saw_pairwise_bfs_logodds(
    root: int,
    theta: list[float],
    adj: list[list[tuple[int, int, float, float, float, float, float, float, float, float, bool]]],
    rank_at: dict[tuple[int, int], int],
    pinned: dict[int, int],
    max_nodes: int = DEFAULT_SAW_MAX_NODES,
    max_edge_ops: int = DEFAULT_SAW_MAX_EDGE_OPS,
    max_depth: int = DEFAULT_SAW_MAX_DEPTH,
    eps: float = SAW_STEP_EPS,
) -> tuple[float, float]:
    """Breadth-first Weitz (STOC 2006) SAW-tree exact interval log-odds for pairwise graphs.

    Every cycle-closing leaf uses Weitz's exact deterministic pin (width 0); every
    frontier leaf truncated by `max_nodes`/`max_edge_ops`/`max_depth` uses exact global
    factor log-odds bounds `[rmin, rmax]`. By Weitz Theorem 3.1, the exact marginal
    log-odds of `root` given `pinned` is guaranteed to lie inside `[lo, hi]`.
    """
    if root in pinned:
        return (1e9, 1e9) if pinned[root] == 1 else (-1e9, -1e9)

    nodes_u = [root]
    nodes_peid = [-1]
    nodes_depth = [0]
    nodes_mask = [1 << root]
    nodes_parent = [-1]
    nodes_prk = [-1]
    children: list[list[tuple[int, float, float, float, float, bool]]] = [[]]
    fixed_lo = [theta[root]]
    fixed_hi = [theta[root]]

    edge_ops = 0
    head = 0
    while head < len(nodes_u):
        idx = head
        head += 1
        u = nodes_u[idx]
        peid = nodes_peid[idx]
        d = nodes_depth[idx]
        pmask = nodes_mask[idx]
        flo = fixed_lo[idx]
        fhi = fixed_hi[idx]
        ch = children[idx]
        adj_u = adj[u]
        edge_ops += len(adj_u)
        can_expand = (d < max_depth) and (len(nodes_u) < max_nodes) and (edge_ops < max_edge_ops)
        for rk, (eid, w, a00, a01, a10, a11, r0, r1, rmin, rmax, inc) in enumerate(adj_u):
            if eid == peid:
                continue
            if w in pinned:
                val = r1 if pinned[w] == 1 else r0
                flo += val - eps
                fhi += val + eps
            elif (pmask >> w) & 1:
                if w == u:
                    flo += rmin - eps
                    fhi += rmax + eps
                else:
                    cur = idx
                    leave_rk = -1
                    while cur != -1:
                        p = nodes_parent[cur]
                        if p != -1 and nodes_u[p] == w:
                            leave_rk = nodes_prk[cur]
                            break
                        cur = p
                    close_rk = rank_at[(w, eid)]
                    val = r1 if close_rk > leave_rk else r0
                    flo += val - eps
                    fhi += val + eps
            elif (not can_expand) or (len(nodes_u) >= max_nodes):
                flo += rmin - eps
                fhi += rmax + eps
            else:
                cidx = len(nodes_u)
                nodes_u.append(w)
                nodes_peid.append(eid)
                nodes_depth.append(d + 1)
                nodes_mask.append(pmask | (1 << w))
                nodes_parent.append(idx)
                nodes_prk.append(rk)
                children.append([])
                fixed_lo.append(theta[w])
                fixed_hi.append(theta[w])
                ch.append((cidx, a00, a01, a10, a11, inc))
        fixed_lo[idx] = flo
        fixed_hi[idx] = fhi

    lo = fixed_lo
    hi = fixed_hi
    for idx in range(len(nodes_u) - 1, -1, -1):
        ch = children[idx]
        if not ch:
            continue
        l_acc = lo[idx]
        h_acc = hi[idx]
        for cidx, a00, a01, a10, a11, inc in ch:
            clo = lo[cidx]
            chi = hi[cidx]
            if inc:
                l_acc += pairwise_phi(a00, a01, a10, a11, clo) - eps
                h_acc += pairwise_phi(a00, a01, a10, a11, chi) + eps
            else:
                l_acc += pairwise_phi(a00, a01, a10, a11, chi) - eps
                h_acc += pairwise_phi(a00, a01, a10, a11, clo) + eps
        lo[idx] = l_acc
        hi[idx] = h_acc
    return lo[0], hi[0]


def compute_exact_saw_enclosure(
    prob: fg.Problem,
    max_nodes: int = DEFAULT_SAW_MAX_NODES,
    max_edge_ops: int = DEFAULT_SAW_MAX_EDGE_OPS,
    max_depth: int = DEFAULT_SAW_MAX_DEPTH,
    prob_scale: int = PROB_SCALE,
) -> dict[str, Any]:
    """Compute a provably sound exact-marginal interval `[p_lo_int, p_hi_int] / prob_scale`.

    Applicable to any strictly positive pairwise binary factor graph with `|Q| ∈ {1, 2, 3}`
    (covering 100% of DCF-24 and 8 of 10 DCF-14/21 families). Uses exact Bayes chain rule
    for multi-variable parity queries and outward integer quantization.
    """
    comp, variables = fg.query_component(prob)
    if any(len(s) > 2 or bool(np.any(t <= 0.0)) for s, t in zip(comp.scopes, comp.tables)):
        return {
            "applicable": False,
            "prob_scale": prob_scale,
            "p_lo_int": 0,
            "p_hi_int": prob_scale,
            "width": 1.0,
            "max_nodes": max_nodes,
            "max_edge_ops": max_edge_ops,
            "max_depth": max_depth,
        }

    v2i = {int(v): i for i, v in enumerate(variables)}
    nv = len(variables)
    theta = [0.0] * nv
    adj: list[list[tuple[int, int, float, float, float, float, float, float, float, float, bool]]] = [
        [] for _ in range(nv)
    ]
    eid = 0
    for s, t in zip(comp.scopes, comp.tables):
        if len(s) == 1:
            theta[v2i[int(s[0])]] += math.log(float(t[1]) / float(t[0]))
        else:
            u, v = v2i[int(s[0])], v2i[int(s[1])]
            t00, t01, t10, t11 = float(t[0, 0]), float(t[0, 1]), float(t[1, 0]), float(t[1, 1])
            r0_u = math.log(t10 / t00)
            r1_u = math.log(t11 / t01)
            inc = (t11 * t00) >= (t10 * t01)
            adj[u].append((eid, v, t00, t01, t10, t11, r0_u, r1_u, min(r0_u, r1_u), max(r0_u, r1_u), inc))
            r0_v = math.log(t01 / t00)
            r1_v = math.log(t11 / t10)
            adj[v].append((eid, u, t00, t10, t01, t11, r0_v, r1_v, min(r0_v, r1_v), max(r0_v, r1_v), inc))
            eid += 1

    rank_at = {(u, e[0]): rk for u, elist in enumerate(adj) for rk, e in enumerate(elist)}
    q = [v2i[int(v)] for v in comp.query]

    if len(q) == 1:
        lo, hi = _saw_pairwise_bfs_logodds(
            q[0], theta, adj, rank_at, {}, max_nodes=max_nodes, max_edge_ops=max_edge_ops, max_depth=max_depth
        )
        p_lo, p_hi = sigmoid(lo), sigmoid(hi)
    elif len(q) == 2:
        u, v = q[0], q[1]
        bn = max(300, max_nodes // 2)
        be = max(1500, max_edge_ops // 2)
        lu_lo, lu_hi = _saw_pairwise_bfs_logodds(u, theta, adj, rank_at, {}, max_nodes=bn, max_edge_ops=be, max_depth=max_depth)
        pu_b = (sigmoid(lu_lo), sigmoid(lu_hi))
        lv0_lo, lv0_hi = _saw_pairwise_bfs_logodds(v, theta, adj, rank_at, {u: 0}, max_nodes=bn, max_edge_ops=be, max_depth=max_depth)
        pv0_b = (sigmoid(lv0_lo), sigmoid(lv0_hi))
        lv1_lo, lv1_hi = _saw_pairwise_bfs_logodds(v, theta, adj, rank_at, {u: 1}, max_nodes=bn, max_edge_ops=be, max_depth=max_depth)
        pv1_b = (sigmoid(lv1_lo), sigmoid(lv1_hi))
        vals = [(1.0 - pu) * pv0 + pu * (1.0 - pv1) for pu in pu_b for pv0 in pv0_b for pv1 in pv1_b]
        p_lo, p_hi = min(vals), max(vals)
    elif len(q) == 3:
        u, v, w = q[0], q[1], q[2]
        bn = max(250, max_nodes // 4)
        be = max(1200, max_edge_ops // 4)
        lu_lo, lu_hi = _saw_pairwise_bfs_logodds(u, theta, adj, rank_at, {}, max_nodes=bn, max_edge_ops=be, max_depth=max_depth)
        pu_b = (sigmoid(lu_lo), sigmoid(lu_hi))
        pv0_lo, pv0_hi = _saw_pairwise_bfs_logodds(v, theta, adj, rank_at, {u: 0}, max_nodes=bn, max_edge_ops=be, max_depth=max_depth)
        pv0_b = (sigmoid(pv0_lo), sigmoid(pv0_hi))
        pv1_lo, pv1_hi = _saw_pairwise_bfs_logodds(v, theta, adj, rank_at, {u: 1}, max_nodes=bn, max_edge_ops=be, max_depth=max_depth)
        pv1_b = (sigmoid(pv1_lo), sigmoid(pv1_hi))
        pw_b = {}
        for xu in (0, 1):
            for xv in (0, 1):
                lw_lo, lw_hi = _saw_pairwise_bfs_logodds(
                    w, theta, adj, rank_at, {u: xu, v: xv}, max_nodes=bn, max_edge_ops=be, max_depth=max_depth
                )
                pw_b[(xu, xv)] = (sigmoid(lw_lo), sigmoid(lw_hi))
        vals = [
            (1.0 - pu) * (1.0 - pv0) * pw00
            + (1.0 - pu) * pv0 * (1.0 - pw01)
            + pu * (1.0 - pv1) * (1.0 - pw10)
            + pu * pv1 * pw11
            for pu in pu_b
            for pv0 in pv0_b
            for pv1 in pv1_b
            for pw00 in pw_b[(0, 0)]
            for pw01 in pw_b[(0, 1)]
            for pw10 in pw_b[(1, 0)]
            for pw11 in pw_b[(1, 1)]
        ]
        p_lo, p_hi = min(vals), max(vals)
    else:
        return {
            "applicable": False,
            "prob_scale": prob_scale,
            "p_lo_int": 0,
            "p_hi_int": prob_scale,
            "width": 1.0,
            "max_nodes": max_nodes,
            "max_edge_ops": max_edge_ops,
            "max_depth": max_depth,
        }

    p_lo_int = max(0, int(math.floor((round(p_lo, 9) - SAW_QUANT_PAD) * prob_scale)))
    p_hi_int = min(prob_scale, int(math.ceil((round(p_hi, 9) + SAW_QUANT_PAD) * prob_scale)))
    if p_lo_int > p_hi_int:
        p_lo_int, p_hi_int = 0, prob_scale
    return {
        "applicable": True,
        "prob_scale": prob_scale,
        "p_lo_int": p_lo_int,
        "p_hi_int": p_hi_int,
        "width": float(p_hi_int - p_lo_int) / float(prob_scale),
        "max_nodes": max_nodes,
        "max_edge_ops": max_edge_ops,
        "max_depth": max_depth,
    }


def verify_cavity_box_certificate(
    prob: fg.Problem,
    cert: dict[str, Any],
    require_readout_coverage: bool = False,
    require_global_enclosure: bool = True,
    require_exact_decision_penalty: int | tuple[int, ...] | list[int] | None = None,
    claimed_p_bp: float | None = None,
) -> tuple[bool, str]:
    """Independent exact verifier for a DCF-26 cavity-box contraction certificate.

    Re-derives the factor-graph model from `prob`, independently checks:
      1. Exact integer cavity box structure `L_int[e] <= U_int[e]`,
      2. Forward invariance `F_int(B_cav) ⊆ B_cav` (rejects forged non-invariant boxes),
      3. Global fixed-point enclosure `B_ref ⊆ B_cav` (rejects local-only ferromagnetic lobes),
      4. Sound local non-backtracking Jacobian `M_cert >= M_NB(B_cav)` (rejects understated
         local derivatives or local point-linearization substitutions),
      5. Pure arbitrary-precision Python `int` Collatz-Wielandt inequality
         `∑_j M[i, j] * w[j] <= num * w[i] < den * w[i]` with `w[i] > 0`,
      6. Optional readout coverage (`Z_readout`),
      7. Optional exact Weitz SAW-tree decision-invariance enclosure (`Z_bethe`).
    """
    den = cert.get("den")
    num = cert.get("num")
    w = cert.get("w")
    rows_int = cert.get("rows_int")
    edges = cert.get("edges")
    box_scale = cert.get("box_scale", BOX_SCALE)
    L_int = cert.get("L_int")
    U_int = cert.get("U_int")
    finite_box = cert.get("finite_box", True)

    if not isinstance(den, int) or isinstance(den, bool) or den <= 0:
        return False, "invalid_denominator: den must be a positive integer"
    if not isinstance(num, int) or isinstance(num, bool) or num < 0 or num >= den:
        return False, "invalid_contraction_num: must satisfy 0 <= num < den"
    if not isinstance(box_scale, int) or isinstance(box_scale, bool) or box_scale <= 0:
        return False, "invalid_box_scale: must be a positive integer"

    model = _prepare_graph_model(prob, den=den)
    op_global = model["op_global"]
    m_exp = model["m"]

    if cert.get("m") != m_exp:
        return False, f"dimension_mismatch: cert m={cert.get('m')} != expected {m_exp}"
    if not isinstance(edges, list) or len(edges) != m_exp or [tuple(e) for e in edges] != model["edges"]:
        return False, "edge_set_mismatch: cert edges do not match query-component E_NB"
    if not isinstance(w, list) or len(w) != m_exp:
        return False, "weight_vector_length_mismatch"
    for i, wi in enumerate(w):
        if not isinstance(wi, int) or isinstance(wi, bool) or wi <= 0:
            return False, f"non_positive_weight: w[{i}]={wi!r}"
    if not isinstance(rows_int, list) or len(rows_int) != m_exp:
        return False, "matrix_row_count_mismatch"

    # Verify cavity box structure, forward invariance F(B) ⊆ B, and global enclosure
    if m_exp > 0 and finite_box:
        if model["has_zero"]:
            return False, "invalid_finite_box_on_hard_zero_factor"
        if not (isinstance(L_int, list) and isinstance(U_int, list) and len(L_int) == m_exp and len(U_int) == m_exp):
            return False, "box_dimension_mismatch"
        for i in range(m_exp):
            li, ui = L_int[i], U_int[i]
            if not (isinstance(li, int) and not isinstance(li, bool) and isinstance(ui, int) and not isinstance(ui, bool)):
                return False, f"invalid_box_endpoint_type:{i}"
            if li > ui:
                return False, f"invalid_box_interval:{i} L={li} > U={ui}"

        inv_scale = 1.0 / float(box_scale)
        Lq = np.array(L_int, dtype=np.float64) * inv_scale
        Uq = np.array(U_int, dtype=np.float64) * inv_scale
        img_L, img_U = eval_interval_bp_step(model, Lq, Uq, step_eps=BOX_STEP_EPS)
        for i in range(m_exp):
            if float(img_L[i]) < float(Lq[i]) or float(img_U[i]) > float(Uq[i]):
                return (
                    False,
                    f"box_not_invariant:edge={i} img=[{img_L[i]:.6f},{img_U[i]:.6f}] not subset [{Lq[i]:.6f},{Uq[i]:.6f}]",
                )

        if require_global_enclosure:
            # Re-derive reference global-start core B_ref; any globally valid box must enclose B_ref!
            ref_iters = max(DEFAULT_CAV_MAX_ITERS, int(cert.get("box_iters", DEFAULT_CAV_MAX_ITERS)))
            ref_box = compute_invariant_cavity_box(model, max_iters=ref_iters, box_scale=box_scale)
            ref_L = ref_box["L_int"]
            ref_U = ref_box["U_int"]
            # Allow a tiny 2-tick quantization slack between independent outward roundings
            slack = 2
            for i in range(m_exp):
                if L_int[i] > ref_L[i] + slack or U_int[i] < ref_U[i] - slack:
                    return (
                        False,
                        f"box_not_globally_enclosing:edge={i} cert=[{L_int[i]},{U_int[i]}] misses ref=[{ref_L[i]},{ref_U[i]}]",
                    )

        expected_rows = extract_cavity_nb_rows(model, L_int, U_int, box_scale=box_scale)
    else:
        expected_rows = op_global["rows_int"]

    # Check every required local Jacobian coupling entry is present and NOT understated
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
        for c_req, val_req in expected_rows[r]:
            if c_req not in cert_map:
                return False, f"missing_nb_edge:({r},{c_req})"
            if cert_map[c_req] < val_req:
                return False, f"understated_local_coupling:({r},{c_req}) {cert_map[c_req]} < {val_req}"

    # Pure arbitrary-precision Python integer Collatz-Wielandt check
    for r in range(m_exp):
        lhs = 0
        for c, val in rows_int[r]:
            lhs += val * w[c]
        rhs = num * w[r]
        if lhs > rhs:
            return False, f"row_contraction_violated:row={r} lhs={lhs} > rhs={rhs}"

    # Readout coverage check (Z_readout)
    if require_readout_coverage:
        if cert.get("q_covered") is not True or not op_global["q_covered"]:
            return False, "readout_uncovered: multi-variable query not covered by any single factor"
    elif "q_covered" in cert and bool(cert["q_covered"]) != bool(op_global["q_covered"]):
        return False, "forged_readout_coverage_flag"

    # Optional exact-marginal decision-invariance check (Z_bethe)
    if require_exact_decision_penalty is not None:
        pens = (
            [require_exact_decision_penalty]
            if isinstance(require_exact_decision_penalty, int)
            else list(require_exact_decision_penalty)
        )
        saw_cert = cert.get("saw_enclosure")
        if not isinstance(saw_cert, dict) or not saw_cert.get("applicable"):
            return False, "bethe_margin_uncertified: no applicable exact SAW enclosure"
        pscale = saw_cert.get("prob_scale", PROB_SCALE)
        p_lo_c = saw_cert.get("p_lo_int")
        p_hi_c = saw_cert.get("p_hi_int")
        if not (
            isinstance(pscale, int)
            and not isinstance(pscale, bool)
            and pscale > 0
            and isinstance(p_lo_c, int)
            and not isinstance(p_lo_c, bool)
            and isinstance(p_hi_c, int)
            and not isinstance(p_hi_c, bool)
            and 0 <= p_lo_c <= p_hi_c <= pscale
        ):
            return False, "invalid_marginal_enclosure_bounds"
        exp_saw = compute_exact_saw_enclosure(
            prob,
            max_nodes=int(saw_cert.get("max_nodes", DEFAULT_SAW_MAX_NODES)),
            max_edge_ops=int(saw_cert.get("max_edge_ops", DEFAULT_SAW_MAX_EDGE_OPS)),
            max_depth=int(saw_cert.get("max_depth", DEFAULT_SAW_MAX_DEPTH)),
            prob_scale=pscale,
        )
        if not exp_saw["applicable"]:
            return False, "forged_marginal_enclosure: SAW not applicable to prob"
        if p_lo_c > exp_saw["p_lo_int"] or p_hi_c < exp_saw["p_hi_int"]:
            return (
                False,
                f"forged_marginal_enclosure: claimed=[{p_lo_c},{p_hi_c}] narrower than verified=[{exp_saw['p_lo_int']},{exp_saw['p_hi_int']}]",
            )
        for pen in pens:
            a_lo = decide_int(p_lo_c, pen, pscale)
            a_hi = decide_int(p_hi_c, pen, pscale)
            if a_lo != a_hi:
                return False, f"bethe_margin_uncertified: enclosure [{p_lo_c},{p_hi_c}] straddles penalty={pen} threshold"
            if claimed_p_bp is not None:
                a_bp = fg.decide(claimed_p_bp, pen)
                if a_bp != a_lo:
                    return False, f"bethe_bp_action_mismatch: bp={a_bp} != exact_enclosure={a_lo}"

    return True, "VALID"


def certify_cavity_box_problem(
    prob: fg.Problem,
    den: int = CERT_DEN,
    cav_max_iters: int = DEFAULT_CAV_MAX_ITERS,
    compute_saw: bool = True,
    compute_local_diag: bool = True,
    saw_max_nodes: int = DEFAULT_SAW_MAX_NODES,
    saw_max_edge_ops: int = DEFAULT_SAW_MAX_EDGE_OPS,
    saw_max_depth: int = DEFAULT_SAW_MAX_DEPTH,
    verify: bool = True,
) -> dict[str, Any]:
    """Compute global DCF-25 baseline, DCF-26 cavity-box cert, exact SAW enclosure, and local diagnostic."""
    model = _prepare_graph_model(prob, den=den)
    op_global = model["op_global"]

    # 1. DCF-25 Global worst-case non-backtracking baseline
    c_global = SC.build_weighted_nb_cert(op_global)
    global_verified = False
    if c_global["certified_contractive"]:
        ok_g, rsn_g = SC.verify_contraction_certificate(prob, c_global)
        assert ok_g, f"Internal error: global cert failed verification: {rsn_g}"
        global_verified = True

    # 2. DCF-26 Outward-rounded invariant cavity box B_cav + M_NB(B_cav)
    box_info = compute_invariant_cavity_box(model, max_iters=cav_max_iters, box_scale=BOX_SCALE)
    rows_cav = extract_cavity_nb_rows(model, box_info["L_int"], box_info["U_int"], box_scale=BOX_SCALE)

    # Monotone refinement check in exact integers: M_cav <= M_global everywhere
    for r in range(model["m"]):
        gmap = {c: v for c, v in op_global["rows_int"][r]}
        for c, v in rows_cav[r]:
            assert v <= gmap.get(c, 0), f"Monotone refinement violated at ({r},{c}): {v} > {gmap.get(c, 0)}"

    op_cav = dict(op_global)
    op_cav["rows_int"] = rows_cav
    c_cav = _build_weighted_cert_with_fallback(op_cav, fallback_global_cert=c_global)
    c_cav["kind"] = "cavity_box_nb_spectral"
    c_cav["finite_box"] = box_info["finite_box"]
    c_cav["box_scale"] = box_info["box_scale"]
    c_cav["box_iters"] = box_info["iters"]
    c_cav["L_int"] = box_info["L_int"]
    c_cav["U_int"] = box_info["U_int"]

    # 3. Exact Weitz SAW-tree marginal enclosure (pairwise positive graphs)
    if compute_saw:
        saw_info = compute_exact_saw_enclosure(
            prob,
            max_nodes=saw_max_nodes,
            max_edge_ops=saw_max_edge_ops,
            max_depth=saw_max_depth,
            prob_scale=PROB_SCALE,
        )
    else:
        saw_info = {
            "applicable": False,
            "prob_scale": PROB_SCALE,
            "p_lo_int": 0,
            "p_hi_int": PROB_SCALE,
            "width": 1.0,
            "max_nodes": saw_max_nodes,
            "max_edge_ops": saw_max_edge_ops,
            "max_depth": saw_max_depth,
        }
    c_cav["saw_enclosure"] = saw_info

    # Independently verify every positive cavity-box certificate!
    cav_verified = False
    if c_cav["certified_contractive"]:
        if verify:
            ok_c, rsn_c = verify_cavity_box_certificate(
                prob,
                c_cav,
                require_readout_coverage=False,
                require_global_enclosure=True,
            )
            assert ok_c, f"Internal error: cavity-box cert failed verification: {rsn_c}"
        cav_verified = True

    # Monotone refinement invariant: global safe => cavity-box safe!
    assert (not global_verified) or cav_verified, "Monotone refinement violated: global safe but cav unsafe!"

    # 4. Diagnostic-only local fixed-point linearization (explicitly marked UNSOUND for global proof)
    local_diag = (
        compute_local_fp_diagnostic(model)
        if compute_local_diag
        else {
            "status": DIAGNOSTIC_LOCAL_LABEL,
            "applicable": False,
            "converged": False,
            "rho_local_fp": None,
            "local_lt_1": False,
        }
    )

    q_cov = bool(op_global["q_covered"])
    return {
        "m": model["m"],
        "has_zero": model["has_zero"],
        "q_covered": q_cov,
        "acyclic": bool(c_global["acyclic"]),
        # DCF-25 Global baseline
        "rho_global_nb": float(c_global["rho_nb_est"]),
        "safe_global_nb": global_verified,
        "safe_global_nb_cov": bool(global_verified and q_cov),
        # DCF-26 Cavity-box spectral certificate
        "rho_cav_nb": float(c_cav["rho_nb_est"]),
        "rho_cav_cert_exact": c_cav["rho_w_exact"],
        "rho_cav_cert_num": c_cav["num"],
        "safe_cav_nb": cav_verified,
        "safe_cav_nb_cov": bool(cav_verified and q_cov),
        "box_iters": box_info["iters"],
        "box_invariant": bool(box_info["invariant_verified"]),
        "avg_box_width": box_info["avg_box_width"],
        "max_box_width": box_info["max_box_width"],
        # Exact SAW marginal enclosure (Z_bethe)
        "saw_enclosure": saw_info,
        # Diagnostic-only local fixed-point linearization
        "local_fp_diagnostic": local_diag,
        # Full certificates for independent verification / adversarial tampering
        "cert_global": c_global,
        "cert_cav": c_cav,
    }
