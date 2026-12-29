"""GLN-PFAFFIAN-SPECTRUM-01: CPU toolkit for Pfaffian chain format bounds,
Pila-Wilkie quantized-grid fixed-point audits, and Strassen asymptotic
spectrum separation on multidimensional compactification profiles.

Mirrors the exact definitions formalized in `formal/PfaffianSpectrum.lean`
and anchors directly to:
  - constantterm/gln: ZilberPink.Khovanskii.{Statement, Rolle.Rolle, Rolle.Iteration}
  - constantterm/gln: ForMathlib.AsymptoticSpectrum.Tensor.{Classes, Mass}
  - MoralityLabAI/Compactification-Theory: NOR-04..08 (RRC-25 GRU), CTA-01

CPU-only (0 MiB GPU), deterministic seeds, no external network calls.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict
from fractions import Fraction
import json
import math
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
from scipy.optimize import brentq


# ---------------------------------------------------------------------------
# Part A: Exact Pfaffian Chain Format Calculus & Khovanskii / gln Bounds
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class PfaffianSpec:
    """Symbolic Pfaffian system specification `(n_vars, chain_len, chain_deg, eq_deg)`."""
    n_vars: int
    chain_len: int
    chain_deg: int
    eq_deg: int

    def min_gln_format(self) -> int:
        """Minimal uniform `S` satisfying `gln`'s `HasFormatAtMost S L` and `H_i ∈ W(L)^S`."""
        return max(16, self.n_vars + self.chain_len, self.chain_deg, self.eq_deg)


@dataclass(frozen=True)
class PreActSpec:
    """Degree profile `(expr_deg, deriv_deg)` of a preactivation `u` in an existing chain."""
    expr_deg: int
    deriv_deg: int


AFFINE_PREACT = PreActSpec(expr_deg=1, deriv_deg=0)


def add_exp(spec: PfaffianSpec, u: PreActSpec = AFFINE_PREACT) -> PfaffianSpec:
    """`(e^u)' = e^u * u'` -> chain_len + 1, chain_deg = max(α, 1 + δ_u)."""
    return PfaffianSpec(
        n_vars=spec.n_vars,
        chain_len=spec.chain_len + 1,
        chain_deg=max(spec.chain_deg, 1 + u.deriv_deg),
        eq_deg=spec.eq_deg,
    )


def add_sigmoid(spec: PfaffianSpec, u: PreActSpec = AFFINE_PREACT) -> PfaffianSpec:
    """`σ(u)' = σ(u)(1 - σ(u)) * u'` -> chain_len + 1, chain_deg = max(α, 2 + δ_u)."""
    return PfaffianSpec(
        n_vars=spec.n_vars,
        chain_len=spec.chain_len + 1,
        chain_deg=max(spec.chain_deg, 2 + u.deriv_deg),
        eq_deg=spec.eq_deg,
    )


def add_tanh(spec: PfaffianSpec, u: PreActSpec = AFFINE_PREACT) -> PfaffianSpec:
    """`tanh(u)' = (1 - tanh(u)^2) * u'` -> chain_len + 1, chain_deg = max(α, 2 + δ_u)."""
    return PfaffianSpec(
        n_vars=spec.n_vars,
        chain_len=spec.chain_len + 1,
        chain_deg=max(spec.chain_deg, 2 + u.deriv_deg),
        eq_deg=spec.eq_deg,
    )


def add_softplus(spec: PfaffianSpec, u: PreActSpec = AFFINE_PREACT) -> PfaffianSpec:
    """`softplus(u) = ln(1 + e^u)` needs 2-function chain `(σ(u), softplus(u))`."""
    return PfaffianSpec(
        n_vars=spec.n_vars,
        chain_len=spec.chain_len + 2,
        chain_deg=max(spec.chain_deg, 2 + u.deriv_deg),
        eq_deg=spec.eq_deg,
    )


def add_gelu_sigmoid(spec: PfaffianSpec, u: PreActSpec = AFFINE_PREACT) -> PfaffianSpec:
    """`GELU_sigmoid(u) = u * σ(κ u)` (and `SiLU`): +1 chain func, output degree `d_u + 1`."""
    return PfaffianSpec(
        n_vars=spec.n_vars,
        chain_len=spec.chain_len + 1,
        chain_deg=max(spec.chain_deg, 2 + u.deriv_deg),
        eq_deg=max(spec.eq_deg, u.expr_deg + 1),
    )


def add_gelu_erf(spec: PfaffianSpec, u: PreActSpec = AFFINE_PREACT) -> PfaffianSpec:
    """Exact `GELU(u) = 0.5 * u * (1 + erf(u/sqrt(2)))`: 2-step chain `(exp(-u^2/2), erf(u/sqrt(2)))`."""
    return PfaffianSpec(
        n_vars=spec.n_vars,
        chain_len=spec.chain_len + 2,
        chain_deg=max(spec.chain_deg, 1 + u.expr_deg + u.deriv_deg),
        eq_deg=max(spec.eq_deg, u.expr_deg + 1),
    )


def rnn_unrolled_spec(d: int, steps: int) -> PfaffianSpec:
    """Exact Pfaffian specification for `steps`-step unrolled `d`-dim `tanh`/`sigmoid` RNN."""
    if d < 0 or steps < 0:
        raise ValueError("d and steps must be nonnegative")
    return PfaffianSpec(n_vars=d, chain_len=steps * d, chain_deg=2 * steps, eq_deg=1)


def gru_unrolled_spec(d: int, steps: int) -> PfaffianSpec:
    """Exact Pfaffian specification for `steps`-step unrolled `d`-dim autonomous GRU.

    Matches `unrollGru` / `unrolled_gru_format` in `formal/PfaffianSpectrum.lean`:
      - `chain_len = 3 * d * T`
      - `chain_deg = (T * (T + 11) - 2) // 2` for `T >= 1` (0 for `T == 0`)
      - `eq_deg = T + 1`
    """
    if d < 0 or steps < 0:
        raise ValueError("d and steps must be nonnegative")
    if steps == 0:
        return PfaffianSpec(n_vars=d, chain_len=0, chain_deg=0, eq_deg=1)
    chain_deg = (steps * (steps + 11) - 2) // 2
    return PfaffianSpec(n_vars=d, chain_len=3 * d * steps, chain_deg=chain_deg, eq_deg=steps + 1)


def gru_one_step_reduced_spec(d: int) -> PfaffianSpec:
    """Update-gate-reduced 1-step GRU fixed-point spec (`1 - z_i > 0` eliminates `z_i`)."""
    if d < 0:
        raise ValueError("d must be nonnegative")
    return PfaffianSpec(n_vars=d, chain_len=2 * d, chain_deg=5, eq_deg=1)


def khovanskii_bound(spec: PfaffianSpec) -> int:
    """Exact Khovanskii (1991) / Gabrielov-Vorobjov (2004, Thm. 3.1) integer upper bound."""
    n, r, a, b = spec.n_vars, spec.chain_len, spec.chain_deg, spec.eq_deg
    if b < 1:
        raise ValueError("eq_deg must be >= 1")
    exp_pow2 = r * (r - 1) // 2
    base = min(n, r) * a + n * (b - 1) + 1
    return (1 << exp_pow2) * (b ** n) * (base ** r)


def khovanskii_log2(spec: PfaffianSpec) -> float:
    """Exact base-2 logarithm of `khovanskii_bound(spec)` without giant integer overflow."""
    n, r, a, b = spec.n_vars, spec.chain_len, spec.chain_deg, spec.eq_deg
    if b < 1:
        raise ValueError("eq_deg must be >= 1")
    exp_pow2 = r * (r - 1) // 2
    base = min(n, r) * a + n * (b - 1) + 1
    return float(exp_pow2) + n * math.log2(b) + r * math.log2(base)


def khovanskii_log10(spec: PfaffianSpec) -> float:
    """Base-10 logarithm of `khovanskii_bound(spec)`."""
    return khovanskii_log2(spec) * math.log10(2.0)


def ceil_log2(n: int) -> int:
    """Exact `ceil(log2(n))` matching `RolleAndBasinCapacity.ceilLog2` in Lean."""
    if n <= 1:
        return 0
    return (n - 1).bit_length()


def gln_iter_bound_log2(S: int, q: int, D: int) -> float:
    """Base-2 logarithm of `gln`'s iterated Rolle-Bezout bound from `Iteration.lean` line 15:
        `(6*S)^q * (2*(S+1) * (8*S)^q * (D+1))^((S+1)*S)`."""
    term1 = q * math.log2(6 * S)
    inner = math.log2(2 * (S + 1)) + q * math.log2(8 * S) + math.log2(D + 1)
    return term1 + ((S + 1) * S) * inner


def gln_tw3_summary(S: int) -> Dict[str, object]:
    """Symbolic/logarithmic summary of `gln`'s `tw 3 S = 2^(2^(2^S))`."""
    return {
        "S": S,
        "expression": f"2^(2^(2^{S}))",
        "log2_log2_tw3_exact_int": 1 << S if S <= 64 else f"2^{S}",
        "log10_of_log2_log2_tw3": S * math.log10(2.0),
        "pila_wilkie_height_exponent": f"1/{S}",
        "pila_wilkie_height_exponent_float": 1.0 / S,
    }


def format_comparison_row(label: str, spec: PfaffianSpec, certified_attractors: Optional[int] = None) -> Dict[str, object]:
    """Produce a complete, honest format + bound comparison row for a model architecture."""
    S = spec.min_gln_format()
    kh_l2 = khovanskii_log2(spec)
    kh_l10 = kh_l2 * math.log10(2.0)
    kh_exact: Optional[int] = khovanskii_bound(spec) if kh_l2 <= 1024 else None
    kh_bits = math.ceil(kh_l2)
    gln_iter_l2 = gln_iter_bound_log2(S, spec.chain_len, spec.eq_deg)
    row: Dict[str, object] = {
        "label": label,
        "spec": asdict(spec),
        "min_gln_format_S": S,
        "khovanskii_exact": kh_exact,
        "khovanskii_log2": round(kh_l2, 4),
        "khovanskii_log10": round(kh_l10, 4),
        "khovanskii_bit_budget_ceil_log2": kh_bits,
        "gln_iter_rolle_bezout_log2": round(gln_iter_l2, 4),
        "gln_iter_rolle_bezout_log10": round(gln_iter_l2 * math.log10(2.0), 4),
        "gln_tw3_tower": gln_tw3_summary(S),
    }
    if certified_attractors is not None:
        lower_bits = ceil_log2(certified_attractors)
        row["certified_attractors"] = certified_attractors
        row["nor08_lower_bit_budget"] = lower_bits
        row["bit_budget_gap_kh_minus_lower"] = kh_bits - lower_bits
    return row


# ---------------------------------------------------------------------------
# Part B: Empirical 1D & 2D Fixed-Point Root Finding & Pila-Wilkie Grid Audit
# ---------------------------------------------------------------------------

def _sigmoid_np(x: np.ndarray) -> np.ndarray:
    x_clip = np.clip(x, -60.0, 60.0)
    return 1.0 / (1.0 + np.exp(-x_clip))


def find_1d_fixed_points(
    activation: str,
    w: float,
    b: float,
    domain: Tuple[float, float] = (-2.0, 2.0),
    grid_n: int = 8001,
) -> Dict[str, object]:
    """Find all nondegenerate 1D fixed points of `act(w*x + b) - x = 0` and verify Rolle interleaving."""
    if activation == "tanh":
        f = lambda x: math.tanh(w * x + b) - x
        df = lambda x: w * (1.0 - math.tanh(w * x + b) ** 2) - 1.0
        # Exact critical points: 1 - tanh^2(u) = 1/w -> tanh(u) = +-sqrt(1 - 1/w)
        crits: List[float] = []
        if w > 1.0:
            s = math.sqrt(1.0 - 1.0 / w)
            for sign in (-1.0, 1.0):
                u = math.atanh(sign * s)
                crits.append((u - b) / w)
            crits.sort()
    elif activation == "sigmoid":
        f = lambda x: (1.0 / (1.0 + math.exp(-(w * x + b)))) - x
        df = lambda x: w * (1.0 / (1.0 + math.exp(-(w * x + b)))) * (1.0 - 1.0 / (1.0 + math.exp(-(w * x + b)))) - 1.0
        # Exact critical points: σ(1-σ) = 1/w -> σ = 0.5 +- sqrt(0.25 - 1/w)
        crits = []
        if w > 4.0:
            disc = math.sqrt(0.25 - 1.0 / w)
            for s in (0.5 - disc, 0.5 + disc):
                u = math.log(s / (1.0 - s))
                crits.append((u - b) / w)
            crits.sort()
    else:
        raise ValueError(f"Unsupported activation: {activation}")

    xs = np.linspace(domain[0], domain[1], grid_n)
    ys = np.array([f(float(x)) for x in xs])

    roots: List[float] = []
    # Check exact grid zeros
    for idx in np.where(np.abs(ys) < 1e-13)[0]:
        roots.append(float(xs[idx]))
    # Check sign changes
    for i in range(len(xs) - 1):
        if ys[i] * ys[i + 1] < 0.0:
            r = float(brentq(f, float(xs[i]), float(xs[i + 1]), xtol=1e-14, rtol=1e-14))
            roots.append(r)

    # Deduplicate sorted roots
    roots.sort()
    dedup: List[float] = []
    for r in roots:
        if not dedup or abs(r - dedup[-1]) > 1e-8:
            dedup.append(r)

    nondegenerate = [r for r in dedup if abs(df(r)) > 1e-7]
    attractors = [r for r in nondegenerate if abs(df(r) + 1.0) < 1.0]

    # Verify discrete Rolle interleaving: between every consecutive root pair lies a critical point
    rolle_interleaved = True
    for i in range(len(nondegenerate) - 1):
        a_r, b_r = nondegenerate[i], nondegenerate[i + 1]
        if not any(a_r < c < b_r for c in crits):
            rolle_interleaved = False

    kh_spec = PfaffianSpec(n_vars=1, chain_len=1, chain_deg=2, eq_deg=1)
    kh_b = khovanskii_bound(kh_spec)
    return {
        "activation": activation,
        "w": w,
        "b": b,
        "roots": [round(r, 12) for r in nondegenerate],
        "n_nondegenerate_roots": len(nondegenerate),
        "n_attractors": len(attractors),
        "critical_points": [round(c, 12) for c in crits],
        "n_critical_points": len(crits),
        "rolle_interleaved": rolle_interleaved,
        "obeys_rolle_bound": len(nondegenerate) <= len(crits) + 1,
        "khovanskii_bound": kh_b,
        "obeys_khovanskii_bound": len(nondegenerate) <= kh_b,
    }


def find_2d_fixed_points(
    activation: str,
    W: np.ndarray,
    b: np.ndarray,
    grid_side: int = 33,
    box: float = 1.25,
) -> Dict[str, object]:
    """Find all nondegenerate 2D fixed points of `act(W h + b) - h = 0` via dense multi-start Newton."""
    W = np.asarray(W, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    assert W.shape == (2, 2) and b.shape == (2,)

    if activation == "tanh":
        act = np.tanh
        dact = lambda u: 1.0 - np.tanh(u) ** 2
        lo, hi = -box, box
    elif activation == "sigmoid":
        act = _sigmoid_np
        dact = lambda u: _sigmoid_np(u) * (1.0 - _sigmoid_np(u))
        lo, hi = -0.1, 1.1
    else:
        raise ValueError(f"Unsupported activation: {activation}")

    g1 = np.linspace(lo, hi, grid_side)
    xx, yy = np.meshgrid(g1, g1)
    seeds = np.stack([xx.ravel(), yy.ravel()], axis=1)

    found: List[np.ndarray] = []
    for s in seeds:
        h = s.copy()
        converged = False
        for _ in range(40):
            u = W @ h + b
            fv = act(u) - h
            if float(np.max(np.abs(fv))) < 1e-13:
                converged = True
                break
            du = dact(u)
            J = (du[:, None] * W) - np.eye(2)
            det = float(J[0, 0] * J[1, 1] - J[0, 1] * J[1, 0])
            if abs(det) < 1e-12:
                break
            step = np.linalg.solve(J, fv)
            h = h - step
            if float(np.max(np.abs(h))) > 20.0:
                break
        if converged:
            if not any(float(np.linalg.norm(h - prev)) < 1e-7 for prev in found):
                found.append(h)

    # Sort deterministically for stable receipts
    found.sort(key=lambda v: (round(float(v[0]), 7), round(float(v[1]), 7)))

    nondegenerate = []
    attractors = []
    for h in found:
        u = W @ h + b
        du = dact(u)
        DF = du[:, None] * W
        J = DF - np.eye(2)
        det = float(np.linalg.det(J))
        spec_rad = float(np.max(np.abs(np.linalg.eigvals(DF))))
        if abs(det) > 1e-7:
            entry = {
                "h": [round(float(h[0]), 10), round(float(h[1]), 10)],
                "residual_inf": float(np.max(np.abs(act(u) - h))),
                "jacobian_det": round(det, 10),
                "df_spectral_radius": round(spec_rad, 10),
                "is_attractor": spec_rad < 1.0,
            }
            nondegenerate.append(entry)
            if spec_rad < 1.0:
                attractors.append(entry)

    kh_spec = PfaffianSpec(n_vars=2, chain_len=2, chain_deg=2, eq_deg=1)
    kh_b = khovanskii_bound(kh_spec)
    return {
        "activation": activation,
        "W": W.tolist(),
        "b": b.tolist(),
        "n_nondegenerate_fixed_points": len(nondegenerate),
        "n_attractors": len(attractors),
        "khovanskii_bound": kh_b,
        "obeys_khovanskii_bound": len(nondegenerate) <= kh_b,
        "fixed_points": nondegenerate,
    }


def audit_quantized_grid_2d(
    activation: str,
    W: np.ndarray,
    b: np.ndarray,
    height_T: int,
) -> Dict[str, object]:
    """Exhaustively audit a 2D `tanh`/`sigmoid` map on the uniform quantized grid `k / T`,
    `k ∈ {-T, ..., T}^2` (INT4: `T=7` or `8`; INT8: `T=127` or `128`).

    Separately reports:
      1. Exact continuous fixed points lying on the rational grid (`||F(k/T) - k/T||_inf < 1e-12`),
         subject to Pila-Wilkie / Lindemann-Weierstrass sparsity.
      2. Quantized-map lattice fixed points (`round(T * F(k/T)) == k`), which capture
         finite-precision snapping clusters near flat/attracting regions.
    """
    W = np.asarray(W, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    if activation == "tanh":
        ks = np.arange(-height_T, height_T + 1, dtype=np.int64)
        act = np.tanh
    elif activation == "sigmoid":
        ks = np.arange(0, height_T + 1, dtype=np.int64)
        act = _sigmoid_np
    else:
        raise ValueError(f"Unsupported activation: {activation}")

    k0, k1 = np.meshgrid(ks, ks, indexing="ij")
    K_grid = np.stack([k0.ravel(), k1.ravel()], axis=1)  # shape (N, 2)
    X = K_grid.astype(np.float64) / float(height_T)
    U = X @ W.T + b[None, :]
    FX = act(U)
    res_inf = np.max(np.abs(FX - X), axis=1)

    exact_mask = res_inf < 1e-12
    # Standard nearest-integer rounding (clamped to grid range)
    lo_k, hi_k = int(ks[0]), int(ks[-1])
    Q_FX = np.clip(np.rint(FX * float(height_T)).astype(np.int64), lo_k, hi_k)
    lattice_mask = np.all(Q_FX == K_grid, axis=1)

    nonzero_mask = np.any(K_grid != 0, axis=1)
    min_nonzero_res = float(np.min(res_inf[nonzero_mask])) if np.any(nonzero_mask) else 0.0

    spec = PfaffianSpec(n_vars=2, chain_len=2, chain_deg=2, eq_deg=1)
    S = spec.min_gln_format()
    pw_poly_factor = float(height_T) ** (1.0 / float(S))
    return {
        "activation": activation,
        "height_T": height_T,
        "grid_points_evaluated": int(K_grid.shape[0]),
        "exact_rational_grid_fixed_points": int(np.sum(exact_mask)),
        "exact_rational_grid_coords": K_grid[exact_mask].tolist(),
        "min_nonzero_grid_residual": min_nonzero_res,
        "quantized_lattice_fixed_points": int(np.sum(lattice_mask)),
        "pila_wilkie_S": S,
        "pila_wilkie_T_pow_inv_S": round(pw_poly_factor, 6),
    }


# ---------------------------------------------------------------------------
# Part C: Strassen Asymptotic Dominance & Spectral Separation on CTA-01 / CB23
# ---------------------------------------------------------------------------

AXIS_NAMES_5D = (
    "mdl_weight_bytes",
    "peak_hbm_bytes",
    "kv_cache_bytes",
    "latency_us",
    "utility_deficit_bps",
)


@dataclass(frozen=True)
class CompactificationProfile:
    """5D multidimensional resource/fidelity cost vector (`CTA-01` §6 / `CB23`).

    All coordinates are oriented as *costs* (lower is better) in exact nonnegative rationals
    (`Fraction`) so comparisons and spectral witnesses are 100% exact without floating-point drift.
    """
    name: str
    axis_family: str
    costs: Tuple[Fraction, Fraction, Fraction, Fraction, Fraction]

    def to_dict(self) -> Dict[str, object]:
        return {
            "name": self.name,
            "axis_family": self.axis_family,
            "costs": {k: str(v) for k, v in zip(AXIS_NAMES_5D, self.costs)},
            "costs_float": {k: float(v) for k, v in zip(AXIS_NAMES_5D, self.costs)},
        }


def componentwise_le(a: Sequence[Fraction], b: Sequence[Fraction]) -> bool:
    return all(x <= y for x, y in zip(a, b))


def asymp_le_additive_5d(a: CompactificationProfile, b: CompactificationProfile) -> bool:
    """Asymptotic dominance `a ≤_∞ b` in the independent-replica additive monoid `CostVec 5`.

    By `StrassenSpectrum.costVec_asympLe_iff_le`, `AsympLe a b ↔ componentwise_le a b`.
    """
    return componentwise_le(a.costs, b.costs)


def asymp_le_amortized_shared_weights(a: CompactificationProfile, b: CompactificationProfile) -> bool:
    """Asymptotic dominance `a ≤_∞ b` in the shared-weight amortized monoid (`AmortizedCost`),
    where `mdl_weight_bytes` (axis 0) combines via `max` (paid once across `n` batched queries)
    and axes 1..4 combine additively (`+`).

    By `StrassenSpectrum.amortized_asympLe_iff`, axis 0 vanishes asymptotically and dominance
    reduces to componentwise dominance on the 4 dynamic axes (1..4).
    """
    return componentwise_le(a.costs[1:], b.costs[1:])


def spectral_separation_witness(
    a: CompactificationProfile,
    b: CompactificationProfile,
    amortized: bool = False,
) -> Optional[Dict[str, object]]:
    """Construct an explicit monotone additive spectral functional `φ` refuting `a ≤_∞ b`,
    or return `None` if `a ≤_∞ b` holds.

    Returns both:
      - the single tightest coordinate projection witness `π_i` with `π_i(b) < π_i(a)`, and
      - a strictly positive rational weighted scalarization `φ_w` verifying non-compensatory separation
        even against arbitrary trade-offs on the other axes!
    """
    start_idx = 1 if amortized else 0
    violating = [
        (i, a.costs[i] - b.costs[i])
        for i in range(start_idx, len(a.costs))
        if a.costs[i] > b.costs[i]
    ]
    if not violating:
        return None

    # Coordinate projection witness (maximizing normalized relative violation)
    best_idx, best_gap = max(
        violating,
        key=lambda t: (t[1] / (b.costs[t[0]] if b.costs[t[0]] > 0 else Fraction(1)), -t[0]),
    )
    coord_weights = [Fraction(0)] * len(a.costs)
    coord_weights[best_idx] = Fraction(1)

    phi_a = sum(w * x for w, x in zip(coord_weights, a.costs))
    phi_b = sum(w * x for w, x in zip(coord_weights, b.costs))
    assert phi_b < phi_a

    # Also build an all-positive-on-active-axes rational witness `φ_w` still satisfying `φ_w(b) < φ_w(a)`
    # (demonstrates `RatSpectralFunctional` strict separation with positive weight on every active axis)
    other_deficit = sum(
        max(Fraction(0), b.costs[j] - a.costs[j])
        for j in range(start_idx, len(a.costs))
        if j != best_idx
    )
    eps = min(Fraction(1, 10), best_gap / (2 * other_deficit + 2)) if other_deficit > 0 else Fraction(1, 10)
    pos_weights = [Fraction(0)] * len(a.costs)
    for j in range(start_idx, len(a.costs)):
        pos_weights[j] = Fraction(1) if j == best_idx else eps
    phi_pos_a = sum(w * x for w, x in zip(pos_weights, a.costs))
    phi_pos_b = sum(w * x for w, x in zip(pos_weights, b.costs))
    assert phi_pos_b < phi_pos_a

    return {
        "mode": "amortized_shared_weights" if amortized else "additive_independent_replicas",
        "claim_refuted": f"{a.name} <=_inf {b.name}",
        "witness_axis_index": best_idx,
        "witness_axis_name": AXIS_NAMES_5D[best_idx],
        "coord_phi_a": str(phi_a),
        "coord_phi_b": str(phi_b),
        "coord_strict_gap": str(phi_a - phi_b),
        "positive_rat_weights": [str(w) for w in pos_weights],
        "positive_rat_phi_a": str(phi_pos_a),
        "positive_rat_phi_b": str(phi_pos_b),
        "positive_rat_strict_gap": str(phi_pos_a - phi_pos_b),
    }


def pareto_frontier(
    profiles: Sequence[CompactificationProfile],
    amortized: bool = False,
) -> List[str]:
    """Extract profiles not strictly dominated under the declared asymptotic preorder."""
    dom_fn = asymp_le_amortized_shared_weights if amortized else asymp_le_additive_5d
    frontier: List[str] = []
    for p in profiles:
        dominated = False
        for q in profiles:
            if q.name == p.name:
                continue
            if dom_fn(q, p) and not dom_fn(p, q):
                dominated = True
                break
        if not dominated:
            frontier.append(p.name)
    return frontier


def kron_weights(u: Sequence[int], v: Sequence[int]) -> List[int]:
    """Kronecker product of nonnegative integer sample weights (`kronWeights` in Lean)."""
    return [x * y for x in u for y in v]


def check_log_mass_le2(u: Sequence[int], h: int) -> bool:
    """Discrete `LogMassLE2`: `sum(u) <= 2^h` (mirrors `Tensor.LogMassLE` in `gln`'s `Mass.lean`)."""
    return sum(u) <= (1 << h)


def default_cta01_profiles() -> List[CompactificationProfile]:
    """Illustrative normalized 5D resource profiles across CTA-01's four compactification axes.

    Explicitly labeled illustrative (not new pretrained benchmark measurements), designed to
    exercise non-compensatory Pareto separation, strict dominance, and shared-weight amortization.
    Units: (MDL MiB, peak HBM MiB, KV MiB @ 32k ctx, latency ms/tok * 100, utility deficit bps).
    """
    return [
        CompactificationProfile(
            name="Dense-FullAttn-Baseline",
            axis_family="baseline_dense",
            costs=(Fraction(4000), Fraction(8200), Fraction(3200), Fraction(1800), Fraction(50)),
        ),
        CompactificationProfile(
            name="TokenAxis-GatedDeltaNet",
            axis_family="token_recurrence",
            costs=(Fraction(4000), Fraction(5100), Fraction(400), Fraction(1100), Fraction(85)),
        ),
        CompactificationProfile(
            name="DepthAxis-LoopedRecurrent",
            axis_family="depth_sharing",
            # Lower static MDL weights (2200 < 4000), higher dynamic costs than TokenAxis-GatedDeltaNet
            # -> Pareto-undominated under independent replicas, but dominated under shared-weight amortization!
            costs=(Fraction(2200), Fraction(5400), Fraction(450), Fraction(1450), Fraction(90)),
        ),
        CompactificationProfile(
            name="SparseAxis-MoE-Active",
            axis_family="sparse_activation",
            costs=(Fraction(12000), Fraction(13500), Fraction(1600), Fraction(650), Fraction(45)),
        ),
        CompactificationProfile(
            name="WorkspaceAxis-RLM-External",
            axis_family="external_workspace",
            costs=(Fraction(4000), Fraction(4800), Fraction(250), Fraction(2400), Fraction(60)),
        ),
        CompactificationProfile(
            name="Strictly-Dominated-Naive",
            axis_family="dominated_control",
            costs=(Fraction(4200), Fraction(5500), Fraction(500), Fraction(1300), Fraction(110)),
        ),
    ]


# ---------------------------------------------------------------------------
# End-to-end deterministic experiment runner & receipt generator
# ---------------------------------------------------------------------------

def run_full_experiment(seed: int = 20261229) -> Dict[str, object]:
    """Run all deterministic CPU verifications for `GLN-PFAFFIAN-SPECTRUM-01`."""
    rng = np.random.default_rng(seed)

    # 1. Activation format table
    base_1d = PfaffianSpec(n_vars=1, chain_len=0, chain_deg=0, eq_deg=1)
    activation_formats = {
        "exp_affine": asdict(add_exp(base_1d)),
        "sigmoid_affine": asdict(add_sigmoid(base_1d)),
        "tanh_affine": asdict(add_tanh(base_1d)),
        "softplus_affine": asdict(add_softplus(base_1d)),
        "gelu_sigmoid_affine": asdict(add_gelu_sigmoid(base_1d)),
        "gelu_erf_affine": asdict(add_gelu_erf(base_1d)),
    }

    # 2. Architecture format & Khovanskii vs gln vs NOR-07/08 table
    # Note: RRC-25 checkpoint in research/rrc_compactification/model25.py has HIDDEN=12, VOCAB=16, 1000 params.
    # We report BOTH exact RRC-25 HIDDEN=12 (1-, 12-, 24-step) AND d=16 (1-, 12-step) explicitly.
    architecture_bounds = [
        format_comparison_row("1D tanh/sigmoid 1-step RNN", rnn_unrolled_spec(1, 1)),
        format_comparison_row("2D tanh/sigmoid 1-step RNN", rnn_unrolled_spec(2, 1)),
        format_comparison_row("RRC-25 GRU (d=12, 1-step, z-gate reduced)", gru_one_step_reduced_spec(12), certified_attractors=2),
        format_comparison_row("RRC-25 GRU (d=12, 1-step, full 3d chain)", gru_unrolled_spec(12, 1), certified_attractors=2),
        format_comparison_row("RRC-25 GRU (d=12, 12-step NOR-04 block)", gru_unrolled_spec(12, 12), certified_attractors=2),
        format_comparison_row("RRC-25 GRU (d=12, 24-step NOR-07/08 block)", gru_unrolled_spec(12, 24), certified_attractors=2),
        format_comparison_row("GRU comparison (d=16, 1-step, z-gate reduced)", gru_one_step_reduced_spec(16), certified_attractors=2),
        format_comparison_row("GRU comparison (d=16, 1-step, full 3d chain)", gru_unrolled_spec(16, 1), certified_attractors=2),
        format_comparison_row("GRU comparison (d=16, 12-step unrolled)", gru_unrolled_spec(16, 12), certified_attractors=2),
    ]

    # 3. 1D tanh & sigmoid fixed-point + Rolle verification suite
    suite_1d = [
        find_1d_fixed_points("tanh", 0.5, 0.1),
        find_1d_fixed_points("tanh", 2.0, 0.0),       # sharp saturation: 3 roots!
        find_1d_fixed_points("tanh", 4.5, 0.25),      # asymmetric bistable: 3 roots!
        find_1d_fixed_points("tanh", 4.5, 3.0),       # bias-collapsed: 1 root
        find_1d_fixed_points("sigmoid", 2.0, -1.0),   # contractive: 1 root
        find_1d_fixed_points("sigmoid", 6.0, -3.0),   # sharp saturation: 3 roots!
        find_1d_fixed_points("sigmoid", 8.0, -4.1),   # asymmetric bistable: 3 roots!
    ]

    # 4. 2D tanh & sigmoid fixed-point + INT4/INT8 Pila-Wilkie quantized grid suite
    cases_2d_specs = [
        ("tanh_2d_uncoupled_bistable", "tanh", np.array([[2.2, 0.0], [0.0, 2.2]]), np.array([0.0, 0.0])),
        ("tanh_2d_coupled_symmetric", "tanh", np.array([[1.8, 0.7], [0.7, 1.8]]), np.array([0.0, 0.0])),
        ("tanh_2d_coupled_skew_biased", "tanh", np.array([[2.1, -0.8], [0.6, 1.9]]), np.array([0.15, -0.1])),
        ("sigmoid_2d_uncoupled_bistable", "sigmoid", np.array([[6.0, 0.0], [0.0, 6.0]]), np.array([-3.0, -3.0])),
        ("sigmoid_2d_coupled_random_seed", "sigmoid",
         np.round(rng.uniform(-3.0, 6.0, size=(2, 2)), 2),
         np.round(rng.uniform(-3.0, 1.0, size=(2,)), 2)),
    ]
    suite_2d = []
    for name, act, W, b in cases_2d_specs:
        fp = find_2d_fixed_points(act, W, b)
        grid_int4_sym = audit_quantized_grid_2d(act, W, b, height_T=7)
        grid_int4_pow2 = audit_quantized_grid_2d(act, W, b, height_T=8)
        grid_int8_sym = audit_quantized_grid_2d(act, W, b, height_T=127)
        grid_int8_pow2 = audit_quantized_grid_2d(act, W, b, height_T=128)
        suite_2d.append({
            "case_name": name,
            "continuous_fixed_points": fp,
            "quantized_int4_T7": grid_int4_sym,
            "quantized_int4_T8": grid_int4_pow2,
            "quantized_int8_T127": grid_int8_sym,
            "quantized_int8_T128": grid_int8_pow2,
        })

    # 5. Strassen asymptotic dominance & spectral separation on CTA-01 / CB23 5D profiles
    profiles = default_cta01_profiles()
    additive_frontier = pareto_frontier(profiles, amortized=False)
    amortized_frontier = pareto_frontier(profiles, amortized=True)

    pairwise_additive = []
    pairwise_amortized = []
    for a in profiles:
        for b in profiles:
            if a.name == b.name:
                continue
            dom_add = asymp_le_additive_5d(a, b)
            wit_add = spectral_separation_witness(a, b, amortized=False)
            pairwise_additive.append({
                "a": a.name,
                "b": b.name,
                "asymp_le": dom_add,
                "witness": wit_add,
            })
            dom_am = asymp_le_amortized_shared_weights(a, b)
            wit_am = spectral_separation_witness(a, b, amortized=True)
            pairwise_amortized.append({
                "a": a.name,
                "b": b.name,
                "asymp_le": dom_am,
                "witness": wit_am,
            })

    # 6. Discrete LogMassLE Kronecker subadditivity verification
    u_w = [1, 2, 1]       # sum = 4 <= 2^2
    v_w = [3, 5]          # sum = 8 <= 2^3
    kv = kron_weights(u_w, v_w)
    log_mass_check = {
        "u": u_w,
        "h_u": 2,
        "v": v_w,
        "h_v": 3,
        "kron_sum": sum(kv),
        "expected_product_sum": sum(u_w) * sum(v_w),
        "bound_2_pow_sum_h": 1 << (2 + 3),
        "subadditive_holds": check_log_mass_le2(u_w, 2) and check_log_mass_le2(v_w, 3) and check_log_mass_le2(kv, 5),
    }

    return {
        "schema": "gln_pfaffian_spectrum_01.receipt.v1",
        "seed": seed,
        "hardware": "CPU-only (0 MiB GPU)",
        "rrc25_model_anchor": {
            "source_file": "research/rrc_compactification/model25.py",
            "checkpoint_sha256": "54f225f2a61c52fee5a740576eaab3bcbc5280a595fc1ac1ac115ec8ac26c41b",
            "hidden_dim": 12,
            "vocab_dim": 16,
            "parameter_count": 1000,
            "nor07_nor08_certified_attractors": 2,
            "nor04_12step_contraction_K1_upper": "928242792263/1000000000000",
            "nor08_24step_contraction_K2_upper": "20757737384308237464323670318943/25000000000000000000000000000000",
            "nor08d_cross_basin_separation_lower": 5.020911335789842,
        },
        "activation_formats": activation_formats,
        "architecture_bounds": architecture_bounds,
        "empirical_1d_suite": suite_1d,
        "empirical_2d_and_pila_wilkie_suite": suite_2d,
        "cta01_strassen_spectrum": {
            "axes": list(AXIS_NAMES_5D),
            "note": "Illustrative normalized 5D profiles verifying Strassen separation & amortization theorems; not new pretrained benchmark claims.",
            "profiles": [p.to_dict() for p in profiles],
            "pareto_frontier_additive_replicas": additive_frontier,
            "pareto_frontier_amortized_shared_weights": amortized_frontier,
            "amortization_collapses_depth_axis_example": (
                "DepthAxis-LoopedRecurrent" in additive_frontier
                and "DepthAxis-LoopedRecurrent" not in amortized_frontier
            ),
            "n_pairs_checked": len(pairwise_additive),
            "additive_dominated_pairs": [
                {"a": r["a"], "b": r["b"]} for r in pairwise_additive if r["asymp_le"]
            ],
            "amortized_dominated_pairs": [
                {"a": r["a"], "b": r["b"]} for r in pairwise_amortized if r["asymp_le"]
            ],
            "sample_separation_witnesses": [
                r["witness"]
                for r in pairwise_additive
                if (not r["asymp_le"]) and r["a"] in {"Dense-FullAttn-Baseline", "TokenAxis-GatedDeltaNet"}
                and r["b"] in {"TokenAxis-GatedDeltaNet", "DepthAxis-LoopedRecurrent", "SparseAxis-MoE-Active"}
            ],
        },
        "discrete_log_mass_check": log_mass_check,
    }


def main() -> None:
    receipt = run_full_experiment()
    out_path = Path(__file__).resolve().parents[1] / "receipts" / "gln_pfaffian_spectrum_01_receipt.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote deterministic receipt ({out_path.name}, {out_path.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
