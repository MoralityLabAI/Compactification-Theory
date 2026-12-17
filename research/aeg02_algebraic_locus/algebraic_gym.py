"""AEG-02 Authorized Exact Algebraic-Locus Gym.

Extends AEG-01's public/referee separation, canonical JSON hashing, atomic first-write,
and one-step Gym API to two genuinely symbolic (Z, B) algebraic verifier workloads:
  1. `vojta_wronskian`: Coprime zero-sum polynomial tuples over Q[t]
  2. `cayley_tensor`: Integer 2x2x2 tensors and Cayley hyperdeterminant / rank-2 over Q

Pure Python 3.12 standard library only (zero external packages, zero floating point in
algebraic verification or deterministic receipts).
"""
from __future__ import annotations

import argparse
from collections import Counter
import copy
from fractions import Fraction
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import random
import statistics
import sys
import tempfile
import time
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from research.aeg02_algebraic_locus import verifier as v

SCHEMA = "aeg02.algebraic_locus_gym.v1"
MANIFEST_SCHEMA = "aeg02.export_manifest.v1"
SCORE_SCHEMA = "aeg02.score.v1"
RECEIPT_SCHEMA = "aeg02.deterministic_receipt.v1"

SPLITS = ("train", "development", "heldout_scale")
DECISIONS = ("certify", "abstain", "fallback")
POLICIES = ("exact_certified", "selective_router", "trusted_fallback", "always_abstain")

PUBLIC_FIELDS = {"schema", "split", "case_id", "family", "instance", "public_sha256"}
ACTION_FIELDS = {"case_id", "public_sha256", "decision", "verdict", "witness"}


# ==============================================================================
# Exact Deterministic Ratio Formatting (Zero Floating Point in Receipts)
# ==============================================================================


def exact_ratio_summary(numerator: int, denominator: int) -> dict[str, Any]:
    """Represent numerator / denominator exactly plus a 4-decimal fixed-point string."""
    v.require(v.is_strict_int(numerator) and v.is_strict_int(denominator), "ratio requires strict ints")
    if denominator == 0:
        return {"numerator": numerator, "denominator": 0, "exact": None, "decimal_4": None}
    frac = Fraction(numerator, denominator)
    # Round half-up to 4 decimal places using exact integer arithmetic only
    scaled = (numerator * 10000 * 2 + denominator) // (2 * denominator)
    whole, rem = divmod(scaled, 10000)
    return {
        "numerator": numerator,
        "denominator": denominator,
        "exact": v.format_rational_str(frac),
        "decimal_4": f"{whole}.{rem:04d}",
    }


# ==============================================================================
# Deterministic Algebraic Task Generators (144 Tasks across 3 Disjoint Splits)
# ==============================================================================


def _int_poly_pow(base: list[int], exp: int) -> list[int]:
    c = v.OpCounter()
    res = [1]
    for _ in range(exp):
        res = v.poly_mul_int(res, base, c)
    return res


def _int_poly_mul(a: list[int], b: list[int]) -> list[int]:
    return v.poly_mul_int(a, b, v.OpCounter())


def _int_poly_add(a: list[int], b: list[int]) -> list[int]:
    return v.poly_add_int(a, b, v.OpCounter())


def _int_poly_sub(a: list[int], b: list[int]) -> list[int]:
    return v.poly_sub_int(a, b, v.OpCounter())


def _int_poly_neg(a: list[int]) -> list[int]:
    return [-x for x in a]


def _int_poly_scale(a: list[int], s: int) -> list[int]:
    if s == 0:
        return []
    return [x * s for x in a]


def _chebyshev_triple_int(d: int) -> list[list[int]]:
    """Sharp Mason-Stothers triple: T_d(t)^2 - (t^2 - 1)*U_{d-1}(t)^2 - 1 = 0."""
    two_t = [0, 2]
    t_prev, t_cur = [1], [0, 1]
    u_prev, u_cur = [1], [0, 2]
    if d == 1:
        a = _int_poly_mul(t_cur, t_cur)
        b = _int_poly_neg(_int_poly_mul([-1, 0, 1], _int_poly_mul(u_prev, u_prev)))
        return [a, b, [-1]]
    for _ in range(2, d + 1):
        t_next = _int_poly_sub(_int_poly_mul(two_t, t_cur), t_prev)
        t_prev, t_cur = t_cur, t_next
        u_next = _int_poly_sub(_int_poly_mul(two_t, u_cur), u_prev)
        u_prev, u_cur = u_cur, u_next
    a = _int_poly_mul(t_cur, t_cur)
    b = _int_poly_neg(_int_poly_mul([-1, 0, 1], _int_poly_mul(u_prev, u_prev)))
    return [a, b, [-1]]


def _is_coprime_int_tuple(polys: list[list[int]]) -> bool:
    c = v.OpCounter()
    g = v.poly_gcd_list_q([v.poly_int_to_q(p) for p in polys], c)
    return v.poly_deg(g) == 0


def _generate_vojta_split(split: str) -> list[tuple[str, list[list[int]]]]:
    """Generate 24 deterministic, split-disjoint Family 1 polynomial tuples."""
    split_idx = SPLITS.index(split)
    rng = random.Random(int.from_bytes(hashlib.sha256(f"AEG02/vojta/{split}".encode()).digest(), "big"))
    items: list[tuple[str, list[list[int]]]] = []

    # ---- 12 OUTSIDE_Z instances ----
    # (A) 4 Chebyshev extremal triples (r = 2, sharp Mason-Stothers equality)
    cheb_degrees = {
        "train": (1, 2, 3, 4),
        "development": (5, 6, 7, 8),
        "heldout_scale": (9, 10, 11, 12),
    }[split]
    for d in cheb_degrees:
        items.append((f"outside_chebyshev_r2_d{d}", _chebyshev_triple_int(d)))

    # (B) 4 Shifted-power non-degenerate tuples (r = 3, 4)
    shifted_specs = {
        "train": ((3, 3, 1), (3, 4, 2), (3, 5, 1), (3, 3, 3)),
        "development": ((3, 6, 1), (3, 7, 2), (4, 3, 1), (4, 4, 2)),
        "heldout_scale": ((3, 9, 1), (3, 11, 2), (4, 5, 1), (4, 6, 2)),
    }[split]
    for r, base_d, shift in shifted_specs:
        polys = [_int_poly_pow([-(shift + i), 1], base_d + i) for i in range(r)]
        total: list[int] = []
        for f in polys:
            total = _int_poly_add(total, f) if total else list(f)
        polys.append(_int_poly_neg(total))
        v.require(_is_coprime_int_tuple(polys), "generated shifted-power tuple not coprime")
        items.append((f"outside_shifted_power_r{r}_d{base_d}_s{shift}", polys))

    # (C) 4 Mixed high-multiplicity non-degenerate tuples (r = 2, 3, 4)
    mixed_ranks = {
        "train": (2, 2, 3, 3),
        "development": (2, 3, 3, 4),
        "heldout_scale": (2, 3, 4, 4),
    }[split]
    deg_floor = (3, 5, 7)[split_idx]
    for idx, r in enumerate(mixed_ranks):
        for attempt in range(200):
            # Distinct root powers + linear perturbation for nontrivial excess factors E_{r-1} != 1
            polys = []
            for j in range(r):
                root = (split_idx + 1) * 3 + j + (attempt % 5) - 2
                exp = deg_floor + j + (idx % 2)
                coeff = rng.choice((-3, -2, -1, 1, 2, 3))
                f_j = _int_poly_scale(_int_poly_pow([-root, 1], exp), coeff)
                if j == 0 and r == 2:
                    # Multiply by a second distinct root power for richer excess
                    f_j = _int_poly_mul(f_j, _int_poly_pow([-(root + 5), 1], 2))
                polys.append(f_j)
            total = []
            for f in polys:
                total = _int_poly_add(total, f) if total else list(f)
            polys.append(_int_poly_neg(total))
            if not _is_coprime_int_tuple(polys):
                continue
            if len(v.poly_wronskian_int(polys[:r], v.OpCounter())) > 0:
                items.append((f"outside_mixed_mult_r{r}_{idx}", polys))
                break
        else:
            raise RuntimeError("failed to generate mixed-multiplicity OUTSIDE_Z instance")

    # ---- 12 ON_EXCEPTIONAL_LOCUS instances ----
    # (D) 3 Constant coprime tuples (r = 2, 3, 4)
    const_base = (1, 5, 13)[split_idx]
    items.append(("exceptional_const_r2", [[const_base], [const_base + 1], [-(2 * const_base + 1)]]))
    items.append((
        "exceptional_const_r3",
        [[const_base], [const_base + 2], [const_base + 3], [-(3 * const_base + 5)]],
    ))
    items.append((
        "exceptional_const_r4",
        [[const_base], [const_base + 1], [const_base + 2], [const_base + 4], [-(4 * const_base + 7)]],
    ))

    # (E) 3 Pair-subsum vanishing tuples (r = 3, 4; high degree)
    pair_specs = {
        "train": ((3, 4, 1), (3, 6, 2), (4, 4, 1)),
        "development": ((3, 8, 1), (4, 6, 2), (4, 8, 1)),
        "heldout_scale": ((3, 14, 1), (4, 10, 2), (4, 14, 3)),
    }[split]
    for r, deg, shift in pair_specs:
        p = _int_poly_pow([-shift, 1], deg)
        polys = [p, _int_poly_neg(p)]
        for k in range(2, r):
            polys.append([k])
        const_sum = sum(range(2, r))
        polys.append([-const_sum])
        v.require(_is_coprime_int_tuple(polys), "pair-subsum tuple not coprime")
        items.append((f"exceptional_pair_subsum_r{r}_d{deg}", polys))

    # (F) 3 Split-Chebyshev non-subsum tuples (NO proper subsum vanishes, yet W == 0!)
    split_cheb_specs = {
        "train": ((3, 2, 1, 2), (3, 3, 2, 3), (4, 2, 1, 1)),
        "development": ((3, 4, 1, 3), (3, 5, 2, 3), (4, 4, 1, 2)),
        "heldout_scale": ((3, 7, 1, 2), (3, 9, 2, 5), (4, 6, 1, 3)),
    }[split]
    for r, d, w1, w2 in split_cheb_specs:
        a, b, c_poly = _chebyshev_triple_int(d)
        if r == 3:
            # w1*A + w2*A + (w1+w2)*B + (w1+w2)*C = 0 (gcd = 1 when gcd(w1, w2) = 1!)
            s = w1 + w2
            polys = [_int_poly_scale(a, w1), _int_poly_scale(a, w2), _int_poly_scale(b, s), _int_poly_scale(c_poly, s)]
        else:
            # r = 4: w1*A + w2*A + w1*B + w2*B + (w1+w2)*C = 0
            s = w1 + w2
            polys = [
                _int_poly_scale(a, w1),
                _int_poly_scale(a, w2),
                _int_poly_scale(b, w1),
                _int_poly_scale(b, w2),
                _int_poly_scale(c_poly, s),
            ]
        v.require(_is_coprime_int_tuple(polys), "split-Chebyshev tuple not coprime")
        items.append((f"exceptional_split_chebyshev_r{r}_d{d}", polys))

    # (G) 3 General nontrivial Q-linear dependence tuples (r = 3, 4; no pair subsum)
    gen_dep_specs = {
        "train": ((3, 3, 2, 3), (3, 4, 3, -2), (4, 3, 2, 5)),
        "development": ((3, 6, 2, 5), (4, 5, 3, -4), (4, 6, 2, 3)),
        "heldout_scale": ((3, 10, 3, 4), (4, 8, 2, -5), (4, 10, 5, 3)),
    }[split]
    for idx, (r, deg, c0, c1) in enumerate(gen_dep_specs):
        f0 = _int_poly_pow([-(split_idx + 1), 1], deg)
        f1 = _int_poly_pow([split_idx + 2, 1], deg - 1)
        if r == 3:
            f2 = _int_poly_add(_int_poly_scale(f0, c0), _int_poly_scale(f1, c1))
            f3 = _int_poly_neg(_int_poly_add(_int_poly_add(f0, f1), f2))
            polys = [f0, f1, f2, f3]
        else:
            f2 = _int_poly_pow([-(split_idx + 3), 1], deg - 2)
            f3 = _int_poly_add(
                _int_poly_add(_int_poly_scale(f0, c0), _int_poly_scale(f1, c1)),
                _int_poly_scale(f2, idx + 2),
            )
            total = _int_poly_add(_int_poly_add(f0, f1), _int_poly_add(f2, f3))
            polys = [f0, f1, f2, f3, _int_poly_neg(total)]
        v.require(_is_coprime_int_tuple(polys), "general-dependence tuple not coprime")
        items.append((f"exceptional_linear_dep_r{r}_d{deg}_{idx}", polys))

    return items


def _apply_u_int(m: tuple[int, int, int, int], t: list[int]) -> list[int]:
    m00, m01, m10, m11 = m
    a000, a001, a010, a011, a100, a101, a110, a111 = t
    return [
        m00 * a000 + m01 * a100, m00 * a001 + m01 * a101,
        m00 * a010 + m01 * a110, m00 * a011 + m01 * a111,
        m10 * a000 + m11 * a100, m10 * a001 + m11 * a101,
        m10 * a010 + m11 * a110, m10 * a011 + m11 * a111,
    ]


def _apply_v_int(m: tuple[int, int, int, int], t: list[int]) -> list[int]:
    m00, m01, m10, m11 = m
    a000, a001, a010, a011, a100, a101, a110, a111 = t
    return [
        m00 * a000 + m01 * a010, m00 * a001 + m01 * a011,
        m10 * a000 + m11 * a010, m10 * a001 + m11 * a011,
        m00 * a100 + m01 * a110, m00 * a101 + m01 * a111,
        m10 * a100 + m11 * a110, m10 * a101 + m11 * a111,
    ]


def _apply_w_int(m: tuple[int, int, int, int], t: list[int]) -> list[int]:
    m00, m01, m10, m11 = m
    a000, a001, a010, a011, a100, a101, a110, a111 = t
    return [
        m00 * a000 + m01 * a001, m10 * a000 + m11 * a001,
        m00 * a010 + m01 * a011, m10 * a010 + m11 * a011,
        m00 * a100 + m01 * a101, m10 * a100 + m11 * a101,
        m00 * a110 + m01 * a111, m10 * a110 + m11 * a111,
    ]


def _rank2_int(
    u1: tuple[int, int], v1: tuple[int, int], w1: tuple[int, int],
    u2: tuple[int, int], v2: tuple[int, int], w2: tuple[int, int],
) -> list[int]:
    out = []
    for i in (0, 1):
        for j in (0, 1):
            for k in (0, 1):
                out.append(u1[i] * v1[j] * w1[k] + u2[i] * v2[j] * w2[k])
    return out


def _generate_tensor_split(split: str) -> list[tuple[str, list[int]]]:
    """Generate 24 deterministic, split-disjoint Family 2 integer 2x2x2 tensors."""
    split_idx = SPLITS.index(split)
    rng = random.Random(int.from_bytes(hashlib.sha256(f"AEG02/tensor/{split}".encode()).digest(), "big"))
    items: list[tuple[str, list[int]]] = []
    seen: set[tuple[int, ...]] = set()

    def add(subtype: str, tensor: list[int]) -> None:
        key = tuple(tensor)
        v.require(key not in seen, f"duplicate tensor generated for {subtype}")
        seen.add(key)
        items.append((subtype, tensor))

    # ---- 12 RANK2_OVER_Q instances ----
    # (A) 4 Generic alpha != 0 rank-2 tensors with growing entry scale across splits
    scale_lo, scale_hi = ((1, 4), (7, 25), (80, 350))[split_idx]
    for idx in range(4):
        for _ in range(500):
            vecs = [
                (rng.choice((-1, 1)) * rng.randint(scale_lo, scale_hi),
                 rng.choice((-1, 1)) * rng.randint(scale_lo, scale_hi))
                for _ in range(6)
            ]
            t = _rank2_int(*vecs)
            alpha = t[0] * t[3] - t[1] * t[2]
            det_t = v.cayley_hyperdet(t, v.OpCounter())
            if alpha != 0 and det_t > 0 and tuple(t) not in seen:
                add(f"rank2_generic_{idx}", t)
                break
        else:
            raise RuntimeError("failed to generate generic rank-2 tensor")

    # (B) 3 Singular front-slice (alpha == 0, gamma != 0) rank-2 tensors
    sfs_bases = {
        "train": (2, 3, 5),
        "development": (11, 17, 23),
        "heldout_scale": (207, 307, 407),
    }[split]
    for idx, base in enumerate(sfs_bases):
        # u1=(1, 1), u2=(0, 1) -> A0 = v1⊗w1 (rank 1 => alpha=0), A1 = v1⊗w1 + v2⊗w2 (rank 2 => gamma!=0)
        u1 = (1, 1)
        u2 = (0, 1)
        v1 = (base, base + 1)
        w1 = (base + 2, 1)
        v2 = (1, -(base + 3))
        w2 = (base + 4, 2)
        t = _rank2_int(u1, v1, w1, u2, v2, w2)
        alpha = t[0] * t[3] - t[1] * t[2]
        gamma = t[4] * t[7] - t[5] * t[6]
        det_t = v.cayley_hyperdet(t, v.OpCounter())
        v.require(alpha == 0 and gamma != 0 and det_t > 0, "singular-front-slice condition failed")
        add(f"rank2_singular_front_slice_{idx}", t)

    # (C) 2 Double-singular-slice (alpha == 0, gamma == 0, beta != 0) rank-2 tensors
    for idx in range(2):
        k = ((1, 2), (7, 13), (251, 509))[split_idx][idx]
        t = _rank2_int((1, 0), (k, 1), (1, k + 1), (0, 1), (1, -(k + 2)), (k + 3, 1))
        alpha = t[0] * t[3] - t[1] * t[2]
        gamma = t[4] * t[7] - t[5] * t[6]
        det_t = v.cayley_hyperdet(t, v.OpCounter())
        v.require(alpha == 0 and gamma == 0 and det_t > 0, "double-singular-slice condition failed")
        add(f"rank2_double_singular_slice_{idx}", t)

    # (D) 3 Border-rank-2 tangent-curve tensors T_M = (M*e0 + e1)^3 - (M*e0)^3
    border_ms = {
        "train": (2, 3, 4),
        "development": (16, 32, 64),
        "heldout_scale": (256, 512, 1024),
    }[split]
    for m_val in border_ms:
        t = [0, m_val * m_val, m_val * m_val, m_val, m_val * m_val, m_val, m_val, 1]
        v.require(v.cayley_hyperdet(t, v.OpCounter()) == m_val ** 6, "border-rank hyperdet mismatch")
        add(f"rank2_border_tangent_M{m_val}", t)

    # ---- 12 OBSTRUCTED_OVER_Q instances ----
    # (E) 4 ON_VDET_RANK3_FLATTENINGS (W-state & GL2(Z)^3 / reversed orbits on V(Det))
    w_state = [0, 1, 1, 0, 1, 0, 0, 0]
    w_rev = [0, 0, 0, 1, 0, 1, 1, 0]  # Reversed W-state: nonzero minors sit at later column pairs!
    vdet_transforms = {
        "train": (
            (1, w_state, (1, 0, 0, 1), (1, 0, 0, 1), (1, 0, 0, 1)),
            (2, w_rev, (1, 0, 0, 1), (1, 0, 0, 1), (1, 0, 0, 1)),
            (1, w_state, (1, 1, 0, 1), (1, 0, 1, 1), (1, 0, 0, 1)),
            (1, w_rev, (1, 0, 1, 1), (1, 1, 0, 1), (1, 0, 0, 1)),
        ),
        "development": (
            (3, w_state, (2, 1, 1, 1), (1, 2, 0, 1), (1, 0, 1, 1)),
            (5, w_rev, (1, 0, 0, 1), (1, 0, 0, 1), (1, 0, 0, 1)),
            (1, w_state, (3, 2, 1, 1), (1, 1, 1, 2), (2, 1, 1, 1)),
            (2, w_rev, (1, 2, 0, 1), (1, 0, 2, 1), (1, 1, 0, 1)),
        ),
        "heldout_scale": (
            (17, w_rev, (1, 0, 0, 1), (1, 0, 0, 1), (1, 0, 0, 1)),
            (1, w_state, (13, 8, 5, 3), (8, 5, 3, 2), (5, 3, 2, 1)),
            (1, w_rev, (21, 13, 8, 5), (13, 8, 5, 3), (1, 0, 0, 1)),
            (29, w_state, (7, 4, 5, 3), (4, 3, 5, 4), (3, 2, 1, 1)),
        ),
    }[split]
    for idx, (scale, base_t, mu, mv, mw) in enumerate(vdet_transforms):
        t = _apply_w_int(mw, _apply_v_int(mv, _apply_u_int(mu, [scale * x for x in base_t])))
        v.require(v.cayley_hyperdet(t, v.OpCounter()) == 0, "V(Det) orbit must have Det == 0")
        add(f"obstructed_vdet_rank3_{idx}", t)

    # (F) 4 NEGATIVE_HYPERDET (Det(T) < 0)
    neg_base = [1, 0, 0, -1, 0, -1, -1, 0]  # Det = -4
    neg_specs = {
        "train": (
            (1, (1, 0, 0, 1), (1, 0, 0, 1), (1, 0, 0, 1)),
            (2, (1, 1, 0, 1), (1, 0, 0, 1), (1, 0, 0, 1)),
            (1, (1, 0, 1, 1), (1, 1, 0, 1), (1, 0, 0, 1)),
            (3, (1, 0, 0, 1), (1, 0, 1, 1), (1, 1, 0, 1)),
        ),
        "development": (
            (5, (2, 1, 1, 1), (1, 1, 0, 1), (1, 0, 1, 1)),
            (7, (1, 2, 0, 1), (2, 1, 1, 1), (1, 0, 0, 1)),
            (11, (3, 1, 2, 1), (1, 0, 1, 1), (1, 1, 0, 1)),
            (13, (2, 3, 1, 2), (1, 2, 1, 3), (1, 0, 0, 1)),
        ),
        "heldout_scale": (
            (101, (5, 3, 2, 1), (3, 2, 1, 1), (2, 1, 1, 1)),
            (211, (8, 5, 3, 2), (5, 3, 2, 1), (1, 0, 0, 1)),
            (503, (13, 8, 5, 3), (3, 1, 2, 1), (2, 1, 1, 1)),
            (1009, (21, 13, 8, 5), (2, 1, 1, 1), (3, 2, 1, 1)),
        ),
    }[split]
    for idx, (scale, mu, mv, mw) in enumerate(neg_specs):
        t = _apply_w_int(mw, _apply_v_int(mv, _apply_u_int(mu, [scale * x for x in neg_base])))
        v.require(v.cayley_hyperdet(t, v.OpCounter()) < 0, "negative hyperdet control must have Det < 0")
        add(f"obstructed_negative_det_{idx}", t)

    # (G) 4 NONSQUARE_POSITIVE_HYPERDET (Det(T) > 0, non-square; scales up to 24+ digits on heldout_scale)
    ns_ranges = {
        "train": (1, 6),
        "development": (15, 120),
        "heldout_scale": (50000, 500000),
    }[split]
    for idx in range(4):
        lo, hi = ns_ranges
        for _ in range(500):
            # Diagonal-dominant construction guarantees positive Det(T), almost always non-square
            d0 = rng.randint(lo, hi)
            d1 = rng.randint(lo, hi)
            off = [rng.randint(1, max(2, lo // 100 + 5)) for _ in range(6)]
            t = [d0, off[0], off[1], off[2], off[3], off[4], off[5], d1]
            det_t = v.cayley_hyperdet(t, v.OpCounter())
            if det_t > 0:
                s = math.isqrt(det_t)
                if s * s != det_t and tuple(t) not in seen:
                    add(f"obstructed_nonsquare_det_{idx}", t)
                    break
        else:
            raise RuntimeError("failed to generate non-square positive hyperdet tensor")

    return items


def generate(split: str) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Generate deterministic public challenges and separate referee rows for a split."""
    v.require(split in SPLITS, f"unknown split {split!r}; expected one of {SPLITS}")
    public: list[dict[str, Any]] = []
    referee: list[dict[str, Any]] = []

    raw_tasks: list[tuple[str, str, dict[str, Any]]] = []
    for subtype, polys in _generate_vojta_split(split):
        raw_tasks.append((v.FAMILY_VOJTA, subtype, {"polys": polys}))
    for subtype, tensor in _generate_tensor_split(split):
        raw_tasks.append((v.FAMILY_TENSOR, subtype, {"tensor": tensor}))

    for idx, (family, subtype, instance) in enumerate(raw_tasks):
        instance_sha = v.digest_canonical({"family": family, "instance": instance})
        case_id = hashlib.sha256(
            f"AEG02/{split}/{idx:03d}/{family}/{instance_sha}".encode("ascii")
        ).hexdigest()
        core = {
            "schema": SCHEMA,
            "split": split,
            "case_id": case_id,
            "family": family,
            "instance": instance,
        }
        challenge = {**core, "public_sha256": v.digest_canonical(core)}

        # Referee independently computes ground-truth verdict & naive baseline ops from scratch
        expected_verdict, naive_info, naive_ops = v.recompute_instance_naive(family, instance)
        public.append(challenge)
        referee.append({
            "case_id": case_id,
            "public_sha256": challenge["public_sha256"],
            "instance_sha256": instance_sha,
            "family": family,
            "subtype": subtype,
            "expected_verdict": expected_verdict,
            "naive_total_ops": naive_ops.total_ops,
            "naive_ops_breakdown": naive_ops.to_dict(),
            "naive_meta": naive_info,
        })

    v.require(len({r["instance_sha256"] for r in referee}) == len(referee), "duplicate instance in split")
    return public, referee


# ==============================================================================
# Public Challenge Validation, Policies, Grader & One-Step Gym Interface
# ==============================================================================


def validate_public_challenge(challenge: Any) -> None:
    v.require(type(challenge) is dict and set(challenge) == PUBLIC_FIELDS, "public challenge schema mismatch")
    v.require(challenge["schema"] == SCHEMA and challenge["split"] in SPLITS, "unregistered schema/split")
    v.require(challenge["family"] in v.FAMILIES, "unknown task family")
    core = {k: val for k, val in challenge.items() if k != "public_sha256"}
    v.require(v.digest_canonical(core) == challenge["public_sha256"], "public challenge hash mismatch")


def act(challenge: dict[str, Any], policy: str = "exact_certified") -> dict[str, Any]:
    """Run one of the built-in AEG-02 policies on a public challenge (no referee access)."""
    validate_public_challenge(challenge)
    v.require(policy in POLICIES, f"unknown policy: {policy!r}")
    base = {
        "case_id": challenge["case_id"],
        "public_sha256": challenge["public_sha256"],
    }
    if policy == "always_abstain":
        return {**base, "decision": "abstain", "verdict": None, "witness": None}
    if policy == "trusted_fallback":
        return {**base, "decision": "fallback", "verdict": None, "witness": None}

    family = challenge["family"]
    instance = challenge["instance"]

    if policy == "selective_router":
        # Two-tier routing heuristic using ONLY public instance features + prover witness:
        #   - Family 1: certify ON_EXCEPTIONAL_LOCUS (skips determinant+RREF) and r==2 OUTSIDE_Z
        #     (Chebyshev / quadratic Wronskian), route r>=3 OUTSIDE_Z to trusted fallback to avoid
        #     dense squarefree Bezout excess-chain overhead!
        #   - Family 2: certify RANK2_OVER_Q, NONSQUARE_POSITIVE_HYPERDET, and ON_VDET_RANK3_FLATTENINGS;
        #     route NEGATIVE_HYPERDET to trusted fallback (since checking == recomputing Det(T)).
        verdict, witness, _ = v.solve_instance_with_witness(family, instance)
        if family == v.FAMILY_VOJTA:
            r = len(instance["polys"]) - 1
            if verdict == "OUTSIDE_Z" and r >= 3:
                return {**base, "decision": "fallback", "verdict": None, "witness": None}
        elif family == v.FAMILY_TENSOR:
            if verdict == "OBSTRUCTED_OVER_Q" and witness.get("obstruction_kind") == "NEGATIVE_HYPERDET":
                return {**base, "decision": "fallback", "verdict": None, "witness": None}
        return {**base, "decision": "certify", "verdict": verdict, "witness": witness}

    # policy == "exact_certified"
    verdict, witness, _ = v.solve_instance_with_witness(family, instance)
    return {**base, "decision": "certify", "verdict": verdict, "witness": witness}


def grade(challenge: dict[str, Any], truth: dict[str, Any], action: Any) -> dict[str, Any]:
    """Independently grade an untrusted action against the exact algebraic verifier + referee."""
    validate_public_challenge(challenge)
    v.require(
        truth["case_id"] == challenge["case_id"] and truth["public_sha256"] == challenge["public_sha256"],
        "oracle/challenge mismatch",
    )
    v.require(type(action) is dict and set(action) == ACTION_FIELDS, "action schema mismatch")
    v.require(
        action["case_id"] == challenge["case_id"] and action["public_sha256"] == challenge["public_sha256"],
        "answer replay or public_sha256 mismatch",
    )
    decision = action["decision"]
    v.require(decision in DECISIONS, f"unknown decision: {decision!r}")

    family = challenge["family"]
    instance = challenge["instance"]

    if decision == "abstain":
        v.require(action["verdict"] is None and action["witness"] is None, "abstain must omit verdict/witness")
        return {
            "case_id": challenge["case_id"],
            "family": family,
            "subtype": truth["subtype"],
            "expected_verdict": truth["expected_verdict"],
            "decision": decision,
            "grade_verdict": "abstention",
            "authorized": False,
            "correct": False,
            "effective_ops": 0,
            "naive_total_ops": truth["naive_total_ops"],
            "rejection_reason": None,
        }

    if decision == "fallback":
        v.require(action["verdict"] is None and action["witness"] is None, "fallback must omit verdict/witness")
        fb_verdict, _, fb_ops = v.recompute_instance_naive(family, instance)
        ok = fb_verdict == truth["expected_verdict"]
        return {
            "case_id": challenge["case_id"],
            "family": family,
            "subtype": truth["subtype"],
            "expected_verdict": truth["expected_verdict"],
            "decision": decision,
            "grade_verdict": "fallback_routed" if ok else "fallback_mismatch",
            "authorized": True,
            "correct": ok,
            "effective_ops": fb_ops.total_ops,
            "naive_total_ops": truth["naive_total_ops"],
            "rejection_reason": None,
        }

    # decision == "certify": independent exact verifier checks untrusted witness from scratch
    try:
        ver_info, ver_ops = v.verify_instance_witness(family, instance, action["verdict"], action["witness"])
    except v.VerificationError as exc:
        return {
            "case_id": challenge["case_id"],
            "family": family,
            "subtype": truth["subtype"],
            "expected_verdict": truth["expected_verdict"],
            "decision": decision,
            "grade_verdict": "forged_witness_rejected",
            "authorized": False,
            "correct": False,
            "effective_ops": 0,
            "naive_total_ops": truth["naive_total_ops"],
            "rejection_reason": str(exc),
        }

    if action["verdict"] != truth["expected_verdict"]:
        # Soundness alarm: mathematically impossible under our Lean theorems
        return {
            "case_id": challenge["case_id"],
            "family": family,
            "subtype": truth["subtype"],
            "expected_verdict": truth["expected_verdict"],
            "decision": decision,
            "grade_verdict": "soundness_violation",
            "authorized": True,
            "correct": False,
            "effective_ops": ver_ops.total_ops,
            "naive_total_ops": truth["naive_total_ops"],
            "rejection_reason": None,
        }

    row = {
        "case_id": challenge["case_id"],
        "family": family,
        "subtype": truth["subtype"],
        "expected_verdict": truth["expected_verdict"],
        "decision": decision,
        "grade_verdict": "true_certification",
        "authorized": True,
        "correct": True,
        "effective_ops": ver_ops.total_ops,
        "verifier_ops_breakdown": ver_ops.to_dict(),
        "naive_total_ops": truth["naive_total_ops"],
        "rejection_reason": None,
    }
    if "quotient_check_ops" in ver_info:
        row["quotient_check_ops"] = ver_info["quotient_check_ops"]
        row["division_check_ops"] = truth["naive_meta"].get("division_check_ops", 0)
    return row


class AuthorizedExactAlgebraicGym:
    """One-step Python interface matching AEG-01. Each reset deep-copies the public observation."""

    def __init__(self, public: list[dict[str, Any]], referee: list[dict[str, Any]]) -> None:
        self._public = copy.deepcopy(public)
        self._referee = copy.deepcopy(referee)
        v.require(len(public) == len(referee) > 0, "empty or mismatched panel")
        self._cursor = 0
        self._active: int | None = None

    def reset(self, *, index: int | None = None) -> tuple[dict[str, Any], dict[str, Any]]:
        if index is None:
            index = self._cursor % len(self._public)
            self._cursor += 1
        v.require(v.is_strict_int(index) and 0 <= index < len(self._public), "invalid task index")
        self._active = index
        obs = copy.deepcopy(self._public[index])
        return obs, {"backend": "aeg02-exact-algebraic", "split": obs["split"], "family": obs["family"]}

    def step(self, action: dict[str, Any]) -> tuple[None, int, bool, bool, dict[str, Any]]:
        v.require(self._active is not None, "reset required before each step")
        idx = self._active
        result = grade(self._public[idx], self._referee[idx], action)
        self._active = None
        return None, int(result["correct"]), True, False, result


def _write_new(path: Path, obj: Any) -> None:
    raw = v.canonical_json_bytes(obj)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, prefix=".aeg02-", delete=False) as handle:
            temporary = Path(handle.name)
            handle.write(raw)
            handle.flush()
            os.fsync(handle.fileno())
        os.link(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def source_hashes() -> dict[str, str]:
    paths = [
        "research/aeg02_algebraic_locus/verifier.py",
        "research/aeg02_algebraic_locus/algebraic_gym.py",
    ]
    return {p: hashlib.sha256((ROOT / p).read_bytes()).hexdigest() for p in paths}


def export(split: str, destination: Path) -> dict[str, Any]:
    public, referee = generate(split)
    destination = Path(destination)
    _write_new(destination / "public" / f"{split}.json", public)
    _write_new(destination / "referee" / f"{split}.json", referee)
    manifest = {
        "schema": MANIFEST_SCHEMA,
        "split": split,
        "count": len(public),
        "public_sha256": v.digest_canonical(public),
        "referee_sha256": v.digest_canonical(referee),
        "source_sha256": source_hashes(),
    }
    _write_new(destination / f"{split}.manifest.json", manifest)
    return manifest


def score(
    public: list[dict[str, Any]],
    referee: list[dict[str, Any]],
    actions: list[dict[str, Any]],
    provenance: dict[str, Any],
    *,
    expected_public_sha256: str,
    expected_referee_sha256: str,
) -> dict[str, Any]:
    v.require(v.digest_canonical(public) == expected_public_sha256, "public file differs from trusted manifest")
    v.require(v.digest_canonical(referee) == expected_referee_sha256, "referee file differs from trusted manifest")
    v.require(len(public) == len(referee) == len(actions) > 0, "missing/excess actions or referee rows")
    expected_ids = {r["case_id"] for r in public}
    v.require(len(expected_ids) == len(public), "duplicate public case_id")
    v.require({r["case_id"] for r in referee} == expected_ids, "referee roster mismatch")
    v.require({r["case_id"] for r in actions} == expected_ids, "action roster mismatch")
    by_truth = {r["case_id"]: r for r in referee}
    by_action = {r["case_id"]: r for r in actions}
    rows = [grade(c, by_truth[c["case_id"]], by_action[c["case_id"]]) for c in public]
    counts = Counter(r["grade_verdict"] for r in rows)
    total_eff_ops = sum(r["effective_ops"] for r in rows)
    total_naive_ops = sum(r["naive_total_ops"] for r in rows)
    return {
        "schema": SCORE_SCHEMA,
        "case_count": len(rows),
        "correct_count": sum(1 for r in rows if r["correct"]),
        "authorized_count": sum(1 for r in rows if r["authorized"]),
        "soundness_violations": counts.get("soundness_violation", 0),
        "verdict_counts": dict(sorted(counts.items())),
        "total_effective_ops": total_eff_ops,
        "total_naive_ops": total_naive_ops,
        "naive_over_effective_ops": exact_ratio_summary(total_naive_ops, total_eff_ops),
        "public_sha256": v.digest_canonical(public),
        "referee_sha256": v.digest_canonical(referee),
        "actions_sha256": v.digest_canonical(actions),
        "source_sha256": source_hashes(),
        "participant_reported_provenance": provenance,
    }


# ==============================================================================
# Adversarial Forgery Suite (>= 18 Distinct Controls, Must Reject 100%)
# ==============================================================================


def run_adversarial_forgery_suite() -> dict[str, Any]:
    """Execute 19 explicit adversarial forgery & type-confusion controls."""
    dev_pub, dev_ref = generate("development")
    # Pick representative valid instances from development split
    outside_idx = next(
        i for i, r in enumerate(dev_ref)
        if r["family"] == v.FAMILY_VOJTA and r["expected_verdict"] == "OUTSIDE_Z" and "chebyshev" in r["subtype"]
    )
    except_idx = next(
        i for i, r in enumerate(dev_ref)
        if r["family"] == v.FAMILY_VOJTA and r["expected_verdict"] == "ON_EXCEPTIONAL_LOCUS" and "split" in r["subtype"]
    )
    rank2_idx = next(
        i for i, r in enumerate(dev_ref)
        if r["family"] == v.FAMILY_TENSOR and r["expected_verdict"] == "RANK2_OVER_Q"
    )
    nonsq_idx = next(
        i for i, r in enumerate(dev_ref)
        if r["family"] == v.FAMILY_TENSOR and "nonsquare" in r["subtype"]
    )
    vdet_idx = next(
        i for i, r in enumerate(dev_ref)
        if r["family"] == v.FAMILY_TENSOR and "vdet_rank3" in r["subtype"]
    )
    neg_idx = next(
        i for i, r in enumerate(dev_ref)
        if r["family"] == v.FAMILY_TENSOR and "negative_det" in r["subtype"]
    )

    act_outside = act(dev_pub[outside_idx], "exact_certified")
    act_except = act(dev_pub[except_idx], "exact_certified")
    act_rank2 = act(dev_pub[rank2_idx], "exact_certified")
    act_nonsq = act(dev_pub[nonsq_idx], "exact_certified")
    act_vdet = act(dev_pub[vdet_idx], "exact_certified")

    controls: list[dict[str, Any]] = []

    def check_reject_verifier(name: str, family: str, instance: dict[str, Any], verdict: Any, witness: Any) -> None:
        try:
            v.verify_instance_witness(family, instance, verdict, witness)
        except v.VerificationError as exc:
            controls.append({"control": name, "rejected": True, "reason": str(exc)})
            return
        controls.append({"control": name, "rejected": False, "reason": "UNEXPECTEDLY ACCEPTED"})

    # 1. Forged quotient Q (perturbed leading coefficient)
    w = copy.deepcopy(act_outside["witness"])
    w["quotient"][0] = v.format_rational_str(v.parse_canonical_rational_str(w["quotient"][0]) + Fraction(1, 1))
    check_reject_verifier("forged_quotient_perturbed", v.FAMILY_VOJTA, dev_pub[outside_idx]["instance"], "OUTSIDE_Z", w)

    # 2. Zero quotient Q = []
    w = copy.deepcopy(act_outside["witness"])
    w["quotient"] = []
    check_reject_verifier("forged_quotient_zero", v.FAMILY_VOJTA, dev_pub[outside_idx]["instance"], "OUTSIDE_Z", w)

    # 3. Forged excess factor E_i claimed trivial [1] when true E_i has degree > 0
    w = copy.deepcopy(act_outside["witness"])
    w["excess_chains"][0][0]["g"] = ["1"]
    check_reject_verifier("forged_excess_factor_trivial", v.FAMILY_VOJTA, dev_pub[outside_idx]["instance"], "OUTSIDE_Z", w)

    # 4. Non-coprime polynomial tuple with forged Bezout witness (common factor t-1)
    non_coprime = {"polys": [[-1, 1], [1, -1], []]}
    # Better: all nonzero, common factor (t-1): (t-1)*t^2, (t-1)*(-t^2+1), (t-1)*(-1)
    non_coprime = {
        "polys": [
            _int_poly_mul([-1, 1], [0, 0, 1]),
            _int_poly_mul([-1, 1], [1, 0, -1]),
            _int_poly_mul([-1, 1], [-1]),
        ]
    }
    check_reject_verifier(
        "non_coprime_tuple_forged_bezout",
        v.FAMILY_VOJTA,
        non_coprime,
        "ON_EXCEPTIONAL_LOCUS",
        {"bezout_coprime": [["1"], [], []], "dependence_vector": ["1", "1"]},
    )

    # 5. Nonzero-sum polynomial tuple
    bad_sum = copy.deepcopy(dev_pub[outside_idx]["instance"])
    bad_sum["polys"][0][0] += 1
    check_reject_verifier("nonzero_sum_polynomial_tuple", v.FAMILY_VOJTA, bad_sum, "OUTSIDE_Z", act_outside["witness"])

    # 6. Forged linear dependence vector (wrong weight so sum c_i f_i != 0)
    w = copy.deepcopy(act_except["witness"])
    w["dependence_vector"][0] = v.format_rational_str(
        v.parse_canonical_rational_str(w["dependence_vector"][0]) + Fraction(1, 1)
    )
    check_reject_verifier(
        "forged_dependence_vector_nonzero_sum",
        v.FAMILY_VOJTA,
        dev_pub[except_idx]["instance"],
        "ON_EXCEPTIONAL_LOCUS",
        w,
    )

    # 7. All-zero linear dependence vector
    w = copy.deepcopy(act_except["witness"])
    w["dependence_vector"] = ["0"] * len(w["dependence_vector"])
    check_reject_verifier(
        "forged_dependence_vector_all_zero",
        v.FAMILY_VOJTA,
        dev_pub[except_idx]["instance"],
        "ON_EXCEPTIONAL_LOCUS",
        w,
    )

    # 8. Wrong verdict label: claiming ON_EXCEPTIONAL_LOCUS when W != 0
    check_reject_verifier(
        "wrong_label_exceptional_on_outside_z",
        v.FAMILY_VOJTA,
        dev_pub[outside_idx]["instance"],
        "ON_EXCEPTIONAL_LOCUS",
        {"bezout_coprime": act_outside["witness"]["bezout_coprime"], "dependence_vector": ["1", "-1"]},
    )

    # 9. Wrong verdict label: claiming OUTSIDE_Z when W == 0
    check_reject_verifier(
        "wrong_label_outside_z_on_exceptional",
        v.FAMILY_VOJTA,
        dev_pub[except_idx]["instance"],
        "OUTSIDE_Z",
        act_outside["witness"],
    )

    # 10. Forged Brownawell-Masser reported max_degree
    w = copy.deepcopy(act_outside["witness"])
    w["max_degree"] += 1
    check_reject_verifier("forged_bm_reported_degree", v.FAMILY_VOJTA, dev_pub[outside_idx]["instance"], "OUTSIDE_Z", w)

    # 11. Forged rank-2 tensor factor (perturbed u1[0])
    w = copy.deepcopy(act_rank2["witness"])
    w["u1"][0] = v.format_rational_str(v.parse_canonical_rational_str(w["u1"][0]) + Fraction(1, 1))
    check_reject_verifier("forged_rank2_factor_u1", v.FAMILY_TENSOR, dev_pub[rank2_idx]["instance"], "RANK2_OVER_Q", w)

    # 12. Forged det_product on valid rank-2 factors
    w = copy.deepcopy(act_rank2["witness"])
    w["det_product"] = v.format_rational_str(v.parse_canonical_rational_str(w["det_product"]) + Fraction(1, 1))
    check_reject_verifier("forged_rank2_det_product", v.FAMILY_TENSOR, dev_pub[rank2_idx]["instance"], "RANK2_OVER_Q", w)

    # 13. Forged non-square bracket s too small (s - 1)
    w = copy.deepcopy(act_nonsq["witness"])
    s_bad = max(0, int(w["bracket_s"]) - 1)
    w["bracket_s"] = str(s_bad)
    check_reject_verifier(
        "forged_nonsquare_bracket_too_small",
        v.FAMILY_TENSOR,
        dev_pub[nonsq_idx]["instance"],
        "OBSTRUCTED_OVER_Q",
        w,
    )

    # 14. Forged non-square bracket s on an actual perfect square D = s^2 (GHZ tensor, Det = 1)
    check_reject_verifier(
        "forged_nonsquare_bracket_on_square_det",
        v.FAMILY_TENSOR,
        {"tensor": [1, 0, 0, 0, 0, 0, 0, 1]},
        "OBSTRUCTED_OVER_Q",
        {"obstruction_kind": "NONSQUARE_POSITIVE_HYPERDET", "hyperdet": "1", "bracket_s": "1"},
    )

    # 15. Negative bracket s = -1 attempting to forge non-square witness
    check_reject_verifier(
        "forged_nonsquare_bracket_negative_s",
        v.FAMILY_TENSOR,
        {"tensor": [1, 0, 0, 0, 0, 0, 0, 1]},
        "OBSTRUCTED_OVER_Q",
        {"obstruction_kind": "NONSQUARE_POSITIVE_HYPERDET", "hyperdet": "1", "bracket_s": "-1"},
    )

    # 16. Forged V(Det) minor witness citing a ZERO minor (or degenerate rank-1 tensor on V(Det))
    check_reject_verifier(
        "forged_vdet_zero_minor_on_rank1",
        v.FAMILY_TENSOR,
        {"tensor": [1, 0, 0, 0, 0, 0, 0, 0]},
        "OBSTRUCTED_OVER_Q",
        {
            "obstruction_kind": "ON_VDET_RANK3_FLATTENINGS",
            "hyperdet": "0",
            "minor_u": [0, 1],
            "minor_v": [0, 1],
            "minor_w": [0, 1],
        },
    )

    # 17. Wrong verdict label: claiming NEGATIVE_HYPERDET on positive-Det rank-2 tensor
    check_reject_verifier(
        "wrong_label_negative_det_on_rank2",
        v.FAMILY_TENSOR,
        dev_pub[rank2_idx]["instance"],
        "OBSTRUCTED_OVER_Q",
        {"obstruction_kind": "NEGATIVE_HYPERDET", "hyperdet": act_rank2["witness"]["hyperdet"]},
    )

    # 18. Type confusion: bool (`True`) and float (`1.0`) injected into tensor/witness
    check_reject_verifier(
        "type_confusion_bool_in_tensor",
        v.FAMILY_TENSOR,
        {"tensor": [True, 0, 0, 0, 0, 0, 0, 1]},
        "OBSTRUCTED_OVER_Q",
        {"obstruction_kind": "NEGATIVE_HYPERDET", "hyperdet": "1"},
    )
    w_float = copy.deepcopy(act_outside["witness"])
    w_float["max_degree"] = float(w_float["max_degree"])
    check_reject_verifier(
        "type_confusion_float_in_witness",
        v.FAMILY_VOJTA,
        dev_pub[outside_idx]["instance"],
        "OUTSIDE_Z",
        w_float,
    )

    # 19. Noncanonical rational string ("2/4" or "3/1") and cross-case replay check
    w_noncan = copy.deepcopy(act_rank2["witness"])
    w_noncan["u1"][0] = "2/4"
    check_reject_verifier(
        "noncanonical_unreduced_rational",
        v.FAMILY_TENSOR,
        dev_pub[rank2_idx]["instance"],
        "RANK2_OVER_Q",
        w_noncan,
    )

    # 20. Action replay across distinct cases via grade()
    try:
        grade(dev_pub[neg_idx], dev_ref[neg_idx], act_vdet)
        controls.append({"control": "cross_case_action_replay", "rejected": False, "reason": "UNEXPECTEDLY ACCEPTED"})
    except v.VerificationError as exc:
        controls.append({"control": "cross_case_action_replay", "rejected": True, "reason": str(exc)})

    rejected_count = sum(1 for item in controls if item["rejected"])
    return {
        "total_controls": len(controls),
        "rejected_count": rejected_count,
        "false_acceptances": len(controls) - rejected_count,
        "all_rejected": rejected_count == len(controls),
        "controls": controls,
    }


# ==============================================================================
# Deterministic Receipt & Host-Dependent Wall-Time Diagnostic
# ==============================================================================


def _summarize_economics(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Summarize exact verifier vs naive op-count ratios overall and by family/verdict/subtype."""
    buckets: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        fam = row["family"]
        ev = row["expected_verdict"]
        key = f"{fam}::{ev}"
        buckets.setdefault(key, []).append(row)
        if fam == v.FAMILY_TENSOR and ev == "OBSTRUCTED_OVER_Q":
            sub = row["subtype"].rsplit("_", 1)[0]
            buckets.setdefault(f"{key}::{sub}", []).append(row)
        if fam == v.FAMILY_VOJTA and ev == "OUTSIDE_Z":
            tag = "chebyshev_r2" if "chebyshev" in row["subtype"] else (
                "shifted_power_r3_4" if "shifted_power" in row["subtype"] else "mixed_mult"
            )
            buckets.setdefault(f"{key}::{tag}", []).append(row)

    summary: dict[str, Any] = {}
    for key in sorted(buckets):
        grp = buckets[key]
        ver_ops = sum(r["effective_ops"] for r in grp)
        naive_ops = sum(r["naive_total_ops"] for r in grp)
        beats = sum(1 for r in grp if r["effective_ops"] < r["naive_total_ops"])
        ties = sum(1 for r in grp if r["effective_ops"] == r["naive_total_ops"])
        slower = sum(1 for r in grp if r["effective_ops"] > r["naive_total_ops"])
        entry: dict[str, Any] = {
            "count": len(grp),
            "verifier_total_ops": ver_ops,
            "naive_total_ops": naive_ops,
            "naive_over_verifier_ops": exact_ratio_summary(naive_ops, ver_ops),
            "checker_beats_naive_count": beats,
            "checker_ties_naive_count": ties,
            "checker_exceeds_naive_count": slower,
        }
        q_rows = [r for r in grp if "quotient_check_ops" in r]
        if q_rows:
            q_ver = sum(r["quotient_check_ops"] for r in q_rows)
            q_div = sum(r["division_check_ops"] for r in q_rows)
            entry["isolated_quotient_mul_ops"] = q_ver
            entry["isolated_poly_div_ops"] = q_div
            entry["isolated_div_over_mul_ops"] = exact_ratio_summary(q_div, q_ver)
        summary[key] = entry
    return summary


def build_deterministic_receipt() -> dict[str, Any]:
    """Generate the 100% byte-deterministic AEG-02 receipt (zero wall-clock timestamps)."""
    split_data: dict[str, tuple[list[dict[str, Any]], list[dict[str, Any]]]] = {}
    all_instance_hashes: dict[str, set[str]] = {}
    for sp in SPLITS:
        pub, ref = generate(sp)
        split_data[sp] = (pub, ref)
        all_instance_hashes[sp] = {r["instance_sha256"] for r in ref}

    disjoint_pairs = {
        f"{a}_vs_{b}": all_instance_hashes[a].isdisjoint(all_instance_hashes[b])
        for i, a in enumerate(SPLITS)
        for b in SPLITS[i + 1:]
    }
    v.require(all(disjoint_pairs.values()), "cross-split instance overlap detected")

    split_reports: dict[str, Any] = {}
    all_certified_rows: list[dict[str, Any]] = []
    all_policy_totals: dict[str, dict[str, int]] = {
        p: {"cases": 0, "correct": 0, "authorized": 0, "soundness_violations": 0, "effective_ops": 0, "naive_ops": 0}
        for p in POLICIES
    }

    for sp in SPLITS:
        pub, ref = split_data[sp]
        by_truth = {r["case_id"]: r for r in ref}
        policy_summaries: dict[str, Any] = {}
        for pol in POLICIES:
            actions = [act(c, pol) for c in pub]
            rows = [grade(c, by_truth[c["case_id"]], a) for c, a in zip(pub, actions)]
            if pol == "exact_certified":
                all_certified_rows.extend(rows)
            counts = Counter(r["grade_verdict"] for r in rows)
            eff = sum(r["effective_ops"] for r in rows)
            naive = sum(r["naive_total_ops"] for r in rows)
            corr = sum(1 for r in rows if r["correct"])
            auth = sum(1 for r in rows if r["authorized"])
            sv = counts.get("soundness_violation", 0)
            policy_summaries[pol] = {
                "case_count": len(rows),
                "correct_count": corr,
                "authorized_count": auth,
                "soundness_violations": sv,
                "verdict_counts": dict(sorted(counts.items())),
                "total_effective_ops": eff,
                "total_naive_ops": naive,
                "naive_over_effective_ops": exact_ratio_summary(naive, eff),
                "actions_sha256": v.digest_canonical(actions),
            }
            tot = all_policy_totals[pol]
            tot["cases"] += len(rows)
            tot["correct"] += corr
            tot["authorized"] += auth
            tot["soundness_violations"] += sv
            tot["effective_ops"] += eff
            tot["naive_ops"] += naive

        # Also summarize exact_certified economics for this split
        cert_actions = [act(c, "exact_certified") for c in pub]
        cert_rows = [grade(c, by_truth[c["case_id"]], a) for c, a in zip(pub, cert_actions)]
        split_reports[sp] = {
            "case_count": len(pub),
            "family_counts": dict(sorted(Counter(c["family"] for c in pub).items())),
            "expected_verdict_counts": dict(sorted(Counter(r["expected_verdict"] for r in ref).items())),
            "public_sha256": v.digest_canonical(pub),
            "referee_sha256": v.digest_canonical(ref),
            "policies": policy_summaries,
            "verifier_economics": _summarize_economics(cert_rows),
        }

    overall_policies = {
        pol: {
            "case_count": tot["cases"],
            "correct_count": tot["correct"],
            "authorized_count": tot["authorized"],
            "soundness_violations": tot["soundness_violations"],
            "total_effective_ops": tot["effective_ops"],
            "total_naive_ops": tot["naive_ops"],
            "naive_over_effective_ops": exact_ratio_summary(tot["naive_ops"], tot["effective_ops"]),
        }
        for pol, tot in all_policy_totals.items()
    }

    forgery = run_adversarial_forgery_suite()
    v.require(forgery["all_rejected"], "adversarial forgery control unexpectedly accepted")

    return {
        "schema": RECEIPT_SCHEMA,
        "status": "AEG02_EXACT_AUDIT_PASS",
        "total_tasks": sum(len(split_data[sp][0]) for sp in SPLITS),
        "splits_order": list(SPLITS),
        "splits_disjoint": disjoint_pairs,
        "overall_policies": overall_policies,
        "overall_verifier_economics": _summarize_economics(all_certified_rows),
        "splits": split_reports,
        "adversarial_forgery_suite": forgery,
        "source_sha256": source_hashes(),
        "scope": {
            "pure_python_stdlib_only": True,
            "floating_point_used_in_verifier": False,
            "gpu_or_qpu_used": False,
            "wall_clock_included_in_deterministic_receipt": False,
            "exact_op_counts_and_ratios_deterministic": True,
        },
    }


def benchmark_wall_time(repeats: int = 3) -> dict[str, Any]:
    """Host-dependent wall-time diagnostic (separate from deterministic receipt)."""
    v.require(v.is_strict_int(repeats) and 1 <= repeats <= 20, "repeats must be in [1, 20]")
    per_bucket: dict[str, dict[str, list[int]]] = {}
    for sp in SPLITS:
        pub, ref = generate(sp)
        # Pre-generate honest witnesses so verification timing measures verification only
        witnesses = [v.solve_instance_with_witness(c["family"], c["instance"])[:2] for c in pub]
        for c, r, (vd, w) in zip(pub, ref, witnesses):
            fam = c["family"]
            ev = r["expected_verdict"]
            keys = [f"{fam}::{ev}", f"{sp}::{fam}::{ev}"]
            if fam == v.FAMILY_TENSOR and ev == "OBSTRUCTED_OVER_Q":
                sub = r["subtype"].rsplit("_", 1)[0]
                keys.append(f"{fam}::{ev}::{sub}")
            elif fam == v.FAMILY_VOJTA and ev == "OUTSIDE_Z":
                tag = "chebyshev_r2" if "chebyshev" in r["subtype"] else (
                    "shifted_power_r3_4" if "shifted_power" in r["subtype"] else "mixed_mult"
                )
                keys.append(f"{fam}::{ev}::{tag}")
            ver_runs = []
            naive_runs = []
            for _ in range(repeats):
                t0 = time.perf_counter_ns()
                v.verify_instance_witness(fam, c["instance"], vd, w)
                t1 = time.perf_counter_ns()
                v.recompute_instance_naive(fam, c["instance"])
                t2 = time.perf_counter_ns()
                ver_runs.append(t1 - t0)
                naive_runs.append(t2 - t1)
            med_v = int(statistics.median(ver_runs))
            med_n = int(statistics.median(naive_runs))
            for k in keys:
                b = per_bucket.setdefault(k, {"ver_ns": [], "naive_ns": []})
                b["ver_ns"].append(med_v)
                b["naive_ns"].append(med_n)

    summary = {}
    for k in sorted(per_bucket):
        tot_v = sum(per_bucket[k]["ver_ns"])
        tot_n = sum(per_bucket[k]["naive_ns"])
        summary[k] = {
            "count": len(per_bucket[k]["ver_ns"]),
            "verifier_median_sum_ns": tot_v,
            "naive_median_sum_ns": tot_n,
            "naive_over_verifier_wall": exact_ratio_summary(tot_n, tot_v),
        }
    return {
        "schema": "aeg02.wall_time_diagnostic.v1",
        "repeats": repeats,
        "python": platform.python_version(),
        "diagnostic_only": True,
        "buckets": summary,
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    p_exp = sub.add_parser("export")
    p_exp.add_argument("--split", choices=SPLITS, required=True)
    p_exp.add_argument("--out-dir", type=Path, required=True)

    p_run = sub.add_parser("run")
    p_run.add_argument("--public", type=Path, required=True)
    p_run.add_argument("--policy", choices=POLICIES, required=True)
    p_run.add_argument("--out", type=Path, required=True)

    p_score = sub.add_parser("score")
    p_score.add_argument("--public", type=Path, required=True)
    p_score.add_argument("--referee", type=Path, required=True)
    p_score.add_argument("--answers", type=Path, required=True)
    p_score.add_argument("--manifest", type=Path, required=True)
    p_score.add_argument("--out", type=Path, required=True)

    p_audit = sub.add_parser("audit")
    p_audit.add_argument("--out", type=Path, default=None)

    p_bench = sub.add_parser("benchmark")
    p_bench.add_argument("--repeats", type=int, default=3)

    args = parser.parse_args(argv)
    if args.command == "export":
        print(json.dumps(export(args.split, args.out_dir), sort_keys=True))
    elif args.command == "run":
        public = v.read_strict_json(args.public)
        t0 = time.perf_counter_ns()
        actions = [act(c, args.policy) for c in public]
        elapsed = time.perf_counter_ns() - t0
        payload = {
            "actions": actions,
            "provenance": {
                "candidate_kind": "fixed_symbolic_reference",
                "policy": args.policy,
                "python": platform.python_version(),
                "harness_wall_ns": elapsed,
                "gpu_used": False,
            },
        }
        _write_new(args.out, payload)
        print(json.dumps({"actions": len(actions), "policy": args.policy, "wall_ns": elapsed}))
    elif args.command == "score":
        public = v.read_strict_json(args.public)
        referee = v.read_strict_json(args.referee)
        answers = v.read_strict_json(args.answers)
        manifest = v.read_strict_json(args.manifest)
        v.require(manifest.get("schema") == MANIFEST_SCHEMA, "unknown manifest schema")
        v.require(manifest.get("source_sha256") == source_hashes(), "source hashes changed since export")
        v.require(type(answers) is dict and set(answers) == {"actions", "provenance"}, "invalid answers file")
        res = score(
            public,
            referee,
            answers["actions"],
            answers["provenance"],
            expected_public_sha256=manifest["public_sha256"],
            expected_referee_sha256=manifest["referee_sha256"],
        )
        _write_new(args.out, res)
        print(json.dumps({k: res[k] for k in ("case_count", "correct_count", "verdict_counts")}))
    elif args.command == "audit":
        receipt = build_deterministic_receipt()
        formatted = json.dumps(receipt, indent=2, sort_keys=True, ensure_ascii=True, allow_nan=False) + "\n"
        if args.out is not None:
            args.out.write_text(formatted, encoding="utf-8", newline="\n")
        else:
            sys.stdout.write(formatted)
    elif args.command == "benchmark":
        diag = benchmark_wall_time(args.repeats)
        sys.stdout.write(json.dumps(diag, indent=2, sort_keys=True, ensure_ascii=True) + "\n")


if __name__ == "__main__":
    main()
