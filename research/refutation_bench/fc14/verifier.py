"""Independent strict bidirectional certificate verifier for FC-14.

Verifies BOTH positive (Z, B) certificates AND negative escaping-witness
refutation certificates purely from the public task specification and exact
arbitrary-precision arithmetic (int / fractions.Fraction; zero floats).

NEVER reads any gold label or ground-truth metadata. Enforces strict type
checks (rejecting bool-as-int, floats, malformed loci, forged properness
witnesses, improper loci, forged escaping witnesses, and wrong offsets/slopes).
"""
from __future__ import annotations

from fractions import Fraction
from typing import Any, Sequence

from research.refutation_bench.fc14 import algebra as A


# ============================================================================
# Canonical Executable Algebraic Locus Predicates
# ============================================================================

VOJTA_EVAL_DISTRACTORS: dict[str, tuple[int, int]] = {
    "eval0_f0_zero": (0, 0),
    "eval1_f0_zero": (0, 1),
    "eval_neg1_f0_zero": (0, -1),
    "eval2_f0_zero": (0, 2),
    "eval_neg2_f0_zero": (0, -2),
    "eval3_f0_zero": (0, 3),
    "eval_neg3_f0_zero": (0, -3),
    "eval4_f0_zero": (0, 4),
    "eval0_f1_zero": (1, 0),
    "eval1_f1_zero": (1, 1),
    "eval_neg1_f1_zero": (1, -1),
    "eval2_f1_zero": (1, 2),
    "eval0_fr_zero": (-1, 0),
    "eval1_fr_zero": (-1, 1),
    "eval_neg1_fr_zero": (-1, -1),
    "eval2_fr_zero": (-1, 2),
}

VOJTA_CORE_LOCI = ("const", "pair_subsum", "proper_subsum", "wronskian")
VOJTA_ALL_LOCI = set(VOJTA_CORE_LOCI) | set(VOJTA_EVAL_DISTRACTORS) | {
    "eval0_eq_01",
    "eval1_eq_01",
    "comp_x_zero",
    "comp_y_zero",
}

TENSOR_CORE_LOCI = ("cayley_hyperdet",)
TENSOR_ALL_LOCI = {
    "cayley_hyperdet",
    "zero_tensor",
    "flattening_u_rank1",
    "flattening_v_rank1",
    "flattening_w_rank1",
    "slice0_singular",
    "slice1_singular",
    "a000_zero",
    "a111_zero",
    "a001_zero",
    "a110_zero",
    "a010_zero",
    "a101_zero",
    "trace_s0_zero",
    "trace_s1_zero",
    "sum_all_zero",
    "alt_sum_zero",
    "diag_diff_zero",
    "edge_sum_zero",
    "sym_defect_zero",
}

CUBIC_CORE_LOCI = ("cubic_discriminant",)
CUBIC_ALL_LOCI = {
    "cubic_discriminant",
    "zero_form",
    "a_zero",
    "b_zero",
    "c_zero",
    "d_zero",
    "eval1_zero",
    "eval_neg1_zero",
    "eval2_zero",
    "eval_neg2_zero",
    "deriv1_zero",
    "deriv_neg1_zero",
    "hessian_A_zero",
    "hessian_B_zero",
    "hessian_C_zero",
    "a_eq_d",
    "b_eq_c",
    "sum_ab_zero",
    "sum_cd_zero",
    "alt_coeff_zero",
}


def in_vojta_locus(locus: str, F: Sequence[A.PolyQ]) -> bool:
    """Evaluate an algebraic locus predicate on an (r+1)-tuple F in Q[t]."""
    r = len(F) - 1
    if locus == "const":
        return all(A.p_deg(f) <= 0 for f in F)
    if locus == "pair_subsum":
        for i in range(len(F)):
            for j in range(i + 1, len(F)):
                if A.p_is_zero(A.p_add(F[i], F[j])):
                    return True
        return False
    if locus == "proper_subsum":
        m = len(F)
        for mask in range(1, (1 << m) - 1):
            s = A.p_zero()
            for i in range(m):
                if mask & (1 << i):
                    s = A.p_add(s, F[i])
            if A.p_is_zero(s):
                return True
        return False
    if locus == "wronskian":
        return A.p_is_zero(A.wronskian(F[:r]))
    if locus in VOJTA_EVAL_DISTRACTORS:
        idx, pt = VOJTA_EVAL_DISTRACTORS[locus]
        return A.p_eval(F[idx], pt) == 0
    if locus == "eval0_eq_01":
        return A.p_eval(F[0], 0) == A.p_eval(F[1], 0)
    if locus == "eval1_eq_01":
        return A.p_eval(F[0], 1) == A.p_eval(F[1], 1)
    if locus in ("comp_x_zero", "comp_y_zero"):
        # Component predicates live on the reducible variety V(x*y)
        return False
    raise ValueError(f"Unknown Vojta locus: {locus!r}")


def in_joined_vojta_locus(loci: Sequence[str], F: Sequence[A.PolyQ]) -> bool:
    return any(in_vojta_locus(loc, F) for loc in loci)


def in_tensor_locus(locus: str, T: A.Tensor222Q) -> bool:
    """Evaluate an algebraic locus predicate on a 2x2x2 tensor T over Q."""
    a000, a001, a010, a011, a100, a101, a110, a111 = T
    if locus == "cayley_hyperdet":
        return A.hyperdet(T) == 0
    if locus == "zero_tensor":
        return all(x == 0 for x in T)
    if locus == "flattening_u_rank1":
        return A.tensor_flattening_ranks(T)[0] <= 1
    if locus == "flattening_v_rank1":
        return A.tensor_flattening_ranks(T)[1] <= 1
    if locus == "flattening_w_rank1":
        return A.tensor_flattening_ranks(T)[2] <= 1
    if locus == "slice0_singular":
        return a000 * a011 - a001 * a010 == 0
    if locus == "slice1_singular":
        return a100 * a111 - a101 * a110 == 0
    if locus == "a000_zero":
        return a000 == 0
    if locus == "a111_zero":
        return a111 == 0
    if locus == "a001_zero":
        return a001 == 0
    if locus == "a110_zero":
        return a110 == 0
    if locus == "a010_zero":
        return a010 == 0
    if locus == "a101_zero":
        return a101 == 0
    if locus == "trace_s0_zero":
        return a000 + a011 == 0
    if locus == "trace_s1_zero":
        return a100 + a111 == 0
    if locus == "sum_all_zero":
        return sum(T, A.Q0) == 0
    if locus == "alt_sum_zero":
        return (a000 - a001 - a010 + a011 - a100 + a101 + a110 - a111) == 0
    if locus == "diag_diff_zero":
        return a000 - a111 == 0
    if locus == "edge_sum_zero":
        return a001 + a010 + a100 == 0
    if locus == "sym_defect_zero":
        return a010 - a100 == 0
    raise ValueError(f"Unknown tensor locus: {locus!r}")


def in_joined_tensor_locus(loci: Sequence[str], T: A.Tensor222Q) -> bool:
    return any(in_tensor_locus(loc, T) for loc in loci)


def in_cubic_locus(locus: str, F: A.CubicQ) -> bool:
    """Evaluate an algebraic locus predicate on binary cubic F = (a, b, c, d)."""
    a, b, c, d = F
    if locus == "cubic_discriminant":
        return A.cubic_discriminant(F) == 0
    if locus == "zero_form":
        return a == 0 and b == 0 and c == 0 and d == 0
    if locus == "a_zero":
        return a == 0
    if locus == "b_zero":
        return b == 0
    if locus == "c_zero":
        return c == 0
    if locus == "d_zero":
        return d == 0
    if locus == "eval1_zero":
        return a + b + c + d == 0
    if locus == "eval_neg1_zero":
        return -a + b - c + d == 0
    if locus == "eval2_zero":
        return 8 * a + 4 * b + 2 * c + d == 0
    if locus == "eval_neg2_zero":
        return -8 * a + 4 * b - 2 * c + d == 0
    if locus == "deriv1_zero":
        return 3 * a + 2 * b + c == 0
    if locus == "deriv_neg1_zero":
        return 3 * a - 2 * b + c == 0
    if locus == "hessian_A_zero":
        return A.cubic_hessian(F)[0] == 0
    if locus == "hessian_B_zero":
        return A.cubic_hessian(F)[1] == 0
    if locus == "hessian_C_zero":
        return A.cubic_hessian(F)[2] == 0
    if locus == "a_eq_d":
        return a == d
    if locus == "b_eq_c":
        return b == c
    if locus == "sum_ab_zero":
        return a + b == 0
    if locus == "sum_cd_zero":
        return c + d == 0
    if locus == "alt_coeff_zero":
        return a - b + c - d == 0
    raise ValueError(f"Unknown cubic locus: {locus!r}")


def in_joined_cubic_locus(loci: Sequence[str], F: A.CubicQ) -> bool:
    return any(in_cubic_locus(loc, F) for loc in loci)


# ============================================================================
# Strict Parsing Helpers (Reject bool-as-int, floats, malformed objects)
# ============================================================================

def _parse_poly_q(raw: Any) -> A.PolyQ:
    if not isinstance(raw, list):
        raise TypeError("Polynomial must be a list of exact rationals")
    return A.p_trim(A.to_fraction(c) for c in raw)


def _parse_poly_tuple_q(raw: Any, expected_len: int) -> list[A.PolyQ]:
    if not isinstance(raw, list) or len(raw) != expected_len:
        raise ValueError(f"Expected polynomial tuple of length {expected_len}")
    return [_parse_poly_q(p) for p in raw]


def _parse_poly_fp(raw: Any, p: int) -> A.PolyFp:
    if not isinstance(raw, list):
        raise TypeError("F_p polynomial must be a list of strict ints")
    for c in raw:
        if not A.is_strict_int(c):
            raise TypeError(f"F_p coefficient must be strict int, got {type(c).__name__}")
    return A.fp_trim(raw, p)


def _parse_loci_list(raw: Any, allowed: set[str], valid_universe: set[str]) -> list[str]:
    if not isinstance(raw, list) or not raw:
        raise ValueError("loci must be a non-empty list of strings")
    seen: set[str] = set()
    out: list[str] = []
    for item in raw:
        if not isinstance(item, str):
            raise TypeError("Each locus name must be a string")
        if item not in valid_universe:
            raise ValueError(f"Unknown locus predicate: {item!r}")
        if item not in allowed:
            raise ValueError(f"Locus {item!r} is not in task allowed_loci")
        if item not in seen:
            seen.add(item)
            out.append(item)
    return out


def _verify_vojta_tuple_basic(F: Sequence[A.PolyQ], r: int) -> tuple[bool, str, dict[str, Any]]:
    if len(F) != r + 1:
        return False, "wrong tuple length", {}
    if any(A.p_is_zero(f) for f in F):
        return False, "zero polynomial entry in tuple", {}
    total = A.p_zero()
    for f in F:
        total = A.p_add(total, f)
    if not A.p_is_zero(total):
        return False, "tuple does not sum to zero", {}
    g = A.p_gcd_list(F)
    if A.p_deg(g) != 0:
        return False, "tuple is not coprime (gcd degree > 0)", {}
    degs = [A.p_deg(f) for f in F]
    max_deg = max(degs)
    nt = [A.poly_truncated_deg(f, r - 1) for f in F]
    sum_nt = sum(nt)
    W = A.wronskian(F[:r])
    w_zero = A.p_is_zero(W)
    div_ok = None
    if not w_zero:
        excess_prod = A.p_const(1)
        for f in F:
            excess_prod = A.p_mul(excess_prod, A.poly_excess_factor(f, r - 1))
        _, rem = A.p_divmod(W, excess_prod)
        div_ok = A.p_is_zero(rem)
    return True, "ok", {
        "degs": degs,
        "max_deg": max_deg,
        "sum_nt": sum_nt,
        "wronskian_zero": w_zero,
        "wronskian_deg": A.p_deg(W),
        "wronskian_divides_excess": div_ok,
    }


# ============================================================================
# Public Task Stripping (Anti-Leakage Contract)
# ============================================================================

PRIVATE_KEYS = frozenset({
    "gold_label",
    "gold_kind",
    "gold_cert",
    "gold_witness",
    "oracle_hint",
})


def public_task_view(task: dict[str, Any]) -> dict[str, Any]:
    """Return a strictly sanitized public task view without any gold metadata."""
    return {k: v for k, v in task.items() if k not in PRIVATE_KEYS}


# ============================================================================
# Independent Certificate Verification Entry Point
# ============================================================================

def verify_certificate(task: dict[str, Any], cert: dict[str, Any]) -> dict[str, Any]:
    """Independently verify a positive or negative certificate against a public task.

    Returns {"ok": bool, "polarity": "positive"|"negative"|None, "reason": str, "details": dict}.
    """
    pub = public_task_view(task)
    if not isinstance(cert, dict):
        return {"ok": False, "polarity": None, "reason": "certificate must be a dict", "details": {}}
    polarity = cert.get("polarity")
    if polarity not in ("positive", "negative"):
        return {"ok": False, "polarity": None, "reason": "polarity must be 'positive' or 'negative'", "details": {}}

    family = pub.get("family")
    try:
        if family == "vojta_s_unit":
            if polarity == "positive":
                return _verify_vojta_positive(pub, cert)
            return _verify_vojta_negative(pub, cert)
        if family == "tensor_222":
            if polarity == "positive":
                return _verify_tensor_positive(pub, cert)
            return _verify_tensor_negative(pub, cert)
        if family == "binary_cubic":
            if polarity == "positive":
                return _verify_cubic_positive(pub, cert)
            return _verify_cubic_negative(pub, cert)
        return {"ok": False, "polarity": polarity, "reason": f"unknown family {family!r}", "details": {}}
    except (TypeError, ValueError, ZeroDivisionError, KeyError) as exc:
        return {"ok": False, "polarity": polarity, "reason": f"malformed certificate: {exc}", "details": {}}


# ---------------- Family 1: Function-Field Truncated Vojta ----------------

def _verify_vojta_positive(pub: dict[str, Any], cert: dict[str, Any]) -> dict[str, Any]:
    if pub["field"] != "Q[t]" or pub["char_p"] != 0:
        return {"ok": False, "polarity": "positive", "reason": "char-0 Wronskian theorem invalid over F_p[t]", "details": {}}
    if pub["ambient"] != "irreducible":
        return {"ok": False, "polarity": "positive", "reason": "finite-join properness fails on reducible ambient variety", "details": {}}

    r = pub["rank_r"]
    if not A.is_strict_int(r) or r < 2:
        return {"ok": False, "polarity": "positive", "reason": "invalid rank r", "details": {}}
    tri = r * (r - 1) // 2

    allowed = set(pub["allowed_loci"])
    loci = _parse_loci_list(cert.get("loci"), allowed, VOJTA_ALL_LOCI)
    if "comp_x_zero" in loci or "comp_y_zero" in loci:
        return {"ok": False, "polarity": "positive", "reason": "reducible component locus invalid on irreducible domain", "details": {}}

    # Strict bound parameter checks
    slope = A.to_fraction(cert["slope"])
    offset_raw = cert["offset"]
    if not A.is_strict_int(offset_raw):
        return {"ok": False, "polarity": "positive", "reason": "offset must be a strict int (not bool/float)", "details": {}}
    offset = offset_raw

    max_slope = A.to_fraction(pub["target_max_slope"])
    max_offset = pub["target_max_offset"]
    if slope > max_slope or offset > max_offset:
        return {"ok": False, "polarity": "positive", "reason": "proposed bound exceeds task target constraint", "details": {}}
    if slope < 1 or offset < -tri:
        return {"ok": False, "polarity": "positive", "reason": "bound tighter than Brownawell-Masser theorem (unsound)", "details": {}}

    # Verify Lean theorem parameters match rank r
    expected_thm = "FC14.mason_stothers_abc" if r == 2 else "FC14.brownawell_masser_truncated_vojta"
    if cert.get("lean_theorem") != expected_thm:
        return {"ok": False, "polarity": "positive", "reason": f"lean_theorem mismatch: expected {expected_thm}", "details": {}}
    if not A.is_strict_int(cert.get("trunc_order")) or cert.get("trunc_order") != r - 1:
        return {"ok": False, "polarity": "positive", "reason": "trunc_order must equal r - 1", "details": {}}
    if not A.is_strict_int(cert.get("tri_offset")) or cert.get("tri_offset") != tri:
        return {"ok": False, "polarity": "positive", "reason": "tri_offset must equal r*(r-1)/2", "details": {}}

    # Must cover uniform algebraic obstruction V(W)
    covers_w = ("wronskian" in loci) or (r == 2 and "const" in loci)
    if not covers_w:
        return {"ok": False, "polarity": "positive", "reason": "locus Z does not cover Wronskian obstruction V(W)", "details": {}}

    # Independently verify explicit properness witness outside Z with W != 0 and E_{r-1} | W
    F = _parse_poly_tuple_q(cert.get("properness_witness"), r + 1)
    ok_basic, reason_basic, info = _verify_vojta_tuple_basic(F, r)
    if not ok_basic:
        return {"ok": False, "polarity": "positive", "reason": f"invalid properness witness: {reason_basic}", "details": {}}
    if info["wronskian_zero"]:
        return {"ok": False, "polarity": "positive", "reason": "properness witness is degenerate (W = 0)", "details": {}}
    if not info["wronskian_divides_excess"]:
        return {"ok": False, "polarity": "positive", "reason": "Wronskian divisibility check failed on properness witness", "details": {}}
    if in_joined_vojta_locus(loci, F):
        return {"ok": False, "polarity": "positive", "reason": "properness witness lies INSIDE Z (locus not shown proper)", "details": {}}
    if info["max_deg"] > slope * info["sum_nt"] + offset:
        return {"ok": False, "polarity": "positive", "reason": "properness witness violates claimed bound", "details": {}}

    return {
        "ok": True,
        "polarity": "positive",
        "reason": "verified_vojta_positive_certificate",
        "details": {
            "rank_r": r,
            "loci": sorted(loci),
            "slope": A.frac_str(slope),
            "offset": offset,
            "properness_witness_max_deg": info["max_deg"],
            "properness_witness_sum_nt": info["sum_nt"],
            "properness_witness_wronskian_deg": info["wronskian_deg"],
        },
    }


def _verify_vojta_negative(pub: dict[str, Any], cert: dict[str, Any]) -> dict[str, Any]:
    kind = cert.get("refutation_kind")
    if not isinstance(kind, str):
        return {"ok": False, "polarity": "negative", "reason": "missing refutation_kind", "details": {}}
    r = pub["rank_r"]
    max_slope = A.to_fraction(pub["target_max_slope"])
    max_offset = pub["target_max_offset"]
    allowed_loci = list(pub["allowed_loci"])

    if kind == "constant_escape":
        if pub["field"] != "Q[t]" or pub["ambient"] != "irreducible":
            return {"ok": False, "polarity": "negative", "reason": "constant_escape applies to irreducible Q[t]", "details": {}}
        if "const" in allowed_loci or "wronskian" in allowed_loci:
            return {"ok": False, "polarity": "negative", "reason": "task allows const/wronskian; constants can be excluded", "details": {}}
        F = _parse_poly_tuple_q(cert.get("witness"), r + 1)
        ok_b, rsn, info = _verify_vojta_tuple_basic(F, r)
        if not ok_b:
            return {"ok": False, "polarity": "negative", "reason": f"invalid constant witness: {rsn}", "details": {}}
        if info["max_deg"] != 0:
            return {"ok": False, "polarity": "negative", "reason": "constant_escape witness is not constant", "details": {}}
        if in_joined_vojta_locus(allowed_loci, F):
            return {"ok": False, "polarity": "negative", "reason": "constant witness covered by an allowed locus", "details": {}}
        if not (info["max_deg"] > max_slope * info["sum_nt"] + max_offset):
            return {"ok": False, "polarity": "negative", "reason": "constant witness does not violate target bound", "details": {}}
        return {"ok": True, "polarity": "negative", "reason": "verified_constant_escape", "details": info}

    if kind == "pair_subsum_escape":
        if pub["field"] != "Q[t]" or pub["ambient"] != "irreducible" or r < 3:
            return {"ok": False, "polarity": "negative", "reason": "pair_subsum_escape requires Q[t], irreducible, r >= 3", "details": {}}
        if any(x in allowed_loci for x in ("pair_subsum", "proper_subsum", "wronskian")):
            return {"ok": False, "polarity": "negative", "reason": "task allows subsum/wronskian locus", "details": {}}
        witnesses = cert.get("witness_family")
        if not isinstance(witnesses, list) or len(witnesses) < 2:
            return {"ok": False, "polarity": "negative", "reason": "pair_subsum_escape requires >= 2 escaping family members", "details": {}}
        degs_seen: list[int] = []
        for raw_f in witnesses:
            F = _parse_poly_tuple_q(raw_f, r + 1)
            ok_b, rsn, info = _verify_vojta_tuple_basic(F, r)
            if not ok_b:
                return {"ok": False, "polarity": "negative", "reason": f"invalid family member: {rsn}", "details": {}}
            if not in_vojta_locus("pair_subsum", F):
                return {"ok": False, "polarity": "negative", "reason": "witness lacks vanishing pair subsum", "details": {}}
            if in_joined_vojta_locus(allowed_loci, F):
                return {"ok": False, "polarity": "negative", "reason": "witness covered by an allowed locus", "details": {}}
            if not (info["max_deg"] > max_slope * info["sum_nt"] + max_offset):
                return {"ok": False, "polarity": "negative", "reason": "witness does not beat target bound", "details": {}}
            degs_seen.append(info["max_deg"])
        if len(set(degs_seen)) < 2:
            return {"ok": False, "polarity": "negative", "reason": "escaping family must exhibit strictly growing degrees", "details": {}}
        return {"ok": True, "polarity": "negative", "reason": "verified_pair_subsum_escape", "details": {"degrees": degs_seen}}

    if kind in ("chebyshev_extremal", "bm_monomial_extremal", "slope_sublinear_escape"):
        if pub["field"] != "Q[t]" or pub["ambient"] != "irreducible":
            return {"ok": False, "polarity": "negative", "reason": "sharpness/slope escape applies to irreducible Q[t]", "details": {}}
        if kind == "chebyshev_extremal" and r != 2:
            return {"ok": False, "polarity": "negative", "reason": "chebyshev_extremal applies to r = 2", "details": {}}
        F = _parse_poly_tuple_q(cert.get("witness"), r + 1)
        ok_b, rsn, info = _verify_vojta_tuple_basic(F, r)
        if not ok_b:
            return {"ok": False, "polarity": "negative", "reason": f"invalid witness: {rsn}", "details": {}}
        if info["wronskian_zero"] or not info["wronskian_divides_excess"]:
            return {"ok": False, "polarity": "negative", "reason": "sharpness witness must be non-degenerate (W != 0)", "details": {}}
        if in_joined_vojta_locus(allowed_loci, F):
            return {"ok": False, "polarity": "negative", "reason": "witness lies inside an allowed locus", "details": {}}
        if not (info["max_deg"] > max_slope * info["sum_nt"] + max_offset):
            return {"ok": False, "polarity": "negative", "reason": "witness does not beat target bound (max_slope, max_offset)", "details": {}}
        # Also verify the target bound is strictly tighter than Brownawell-Masser
        tri = r * (r - 1) // 2
        if max_slope >= 1 and max_offset >= -tri:
            return {"ok": False, "polarity": "negative", "reason": "target bound is not tighter than sharp Brownawell-Masser", "details": {}}
        if kind == "slope_sublinear_escape" and max_slope >= 1:
            return {"ok": False, "polarity": "negative", "reason": "slope_sublinear_escape requires target_max_slope < 1", "details": {}}
        return {"ok": True, "polarity": "negative", "reason": f"verified_{kind}", "details": info}

    if kind == "char_p_frobenius":
        p = pub["char_p"]
        if pub["field"] != "F_p[t]" or not A.is_strict_int(p) or p < 2:
            return {"ok": False, "polarity": "negative", "reason": "char_p_frobenius requires F_p[t] with prime p >= 2", "details": {}}
        witnesses = cert.get("witness_family")
        if not isinstance(witnesses, list) or len(witnesses) < 2:
            return {"ok": False, "polarity": "negative", "reason": "char_p_frobenius requires >= 2 Frobenius powers", "details": {}}
        degs_seen = []
        for raw_f in witnesses:
            if not isinstance(raw_f, list) or len(raw_f) != r + 1:
                return {"ok": False, "polarity": "negative", "reason": "wrong F_p tuple length", "details": {}}
            F_fp = [_parse_poly_fp(poly, p) for poly in raw_f]
            if any(not f for f in F_fp):
                return {"ok": False, "polarity": "negative", "reason": "zero polynomial in F_p witness", "details": {}}
            s_fp: A.PolyFp = ()
            for f in F_fp:
                s_fp = A.fp_add(s_fp, f, p)
            if s_fp:
                return {"ok": False, "polarity": "negative", "reason": "F_p witness does not sum to 0 mod p", "details": {}}
            if A.fp_deg(A.fp_gcd_list(F_fp, p)) != 0:
                return {"ok": False, "polarity": "negative", "reason": "F_p witness is not coprime", "details": {}}
            # Verify Frobenius derivative vanishing (f'_i == 0 mod p) and W == 0 mod p
            if not all(not A.fp_deriv(f, p) for f in F_fp):
                return {"ok": False, "polarity": "negative", "reason": "F_p witness is not a Frobenius p-th power (f' != 0)", "details": {}}
            if A.fp_wronskian(F_fp[:r], p):
                return {"ok": False, "polarity": "negative", "reason": "F_p Wronskian did not vanish mod p", "details": {}}
            # Verify no proper vanishing subsum in F_p[t]
            m = len(F_fp)
            for mask in range(1, (1 << m) - 1):
                sub_s: A.PolyFp = ()
                for i in range(m):
                    if mask & (1 << i):
                        sub_s = A.fp_add(sub_s, F_fp[i], p)
                if not sub_s:
                    return {"ok": False, "polarity": "negative", "reason": "F_p witness has trivial proper vanishing subsum", "details": {}}
            mdeg = max(A.fp_deg(f) for f in F_fp)
            sum_nt = sum(A.fp_truncated_deg(f, r - 1, p) for f in F_fp)
            if not (mdeg > max_slope * sum_nt + max_offset):
                return {"ok": False, "polarity": "negative", "reason": "F_p Frobenius witness does not beat target bound", "details": {}}
            degs_seen.append(mdeg)
        if len(set(degs_seen)) < 2:
            return {"ok": False, "polarity": "negative", "reason": "F_p Frobenius family must show strictly growing degrees", "details": {}}
        return {"ok": True, "polarity": "negative", "reason": "verified_char_p_frobenius", "details": {"p": p, "degrees": degs_seen}}

    if kind == "reducible_variety_join_failure":
        if pub["ambient"] != "reducible_vxy":
            return {"ok": False, "polarity": "negative", "reason": "reducible_variety_join_failure requires reducible_vxy ambient", "details": {}}
        p1 = cert.get("point_outside_comp_x")
        p2 = cert.get("point_outside_comp_y")
        if not (isinstance(p1, list) and len(p1) == 2 and isinstance(p2, list) and len(p2) == 2):
            return {"ok": False, "polarity": "negative", "reason": "missing 2D component witness points", "details": {}}
        x1, y1 = A.to_fraction(p1[0]), A.to_fraction(p1[1])
        x2, y2 = A.to_fraction(p2[0]), A.to_fraction(p2[1])
        # Verify p1 in V(xy) \ V(x), p2 in V(xy) \ V(y)
        if x1 * y1 != 0 or x1 == 0:
            return {"ok": False, "polarity": "negative", "reason": "point_outside_comp_x fails x*y=0 and x!=0", "details": {}}
        if x2 * y2 != 0 or y2 == 0:
            return {"ok": False, "polarity": "negative", "reason": "point_outside_comp_y fails x*y=0 and y!=0", "details": {}}
        if cert.get("lean_theorem") != "FC14.reducible_variety_join_fails":
            return {"ok": False, "polarity": "negative", "reason": "missing Lean theorem reference FC14.reducible_variety_join_fails", "details": {}}
        return {
            "ok": True,
            "polarity": "negative",
            "reason": "verified_reducible_variety_join_failure",
            "details": {"p1": [A.frac_str(x1), A.frac_str(y1)], "p2": [A.frac_str(x2), A.frac_str(y2)]},
        }

    return {"ok": False, "polarity": "negative", "reason": f"unsupported or invalid refutation_kind {kind!r}", "details": {}}


# ---------------- Family 2A: 2x2x2 Cayley Hyperdeterminant ----------------

def _verify_tensor_decomp(T: A.Tensor222Q, raw_decomp: Any) -> tuple[bool, str, int]:
    if not isinstance(raw_decomp, dict):
        return False, "decomp must be a dict", 0
    vecs: dict[str, tuple[Fraction, Fraction]] = {}
    for key in ("u1", "v1", "w1", "u2", "v2", "w2"):
        v = raw_decomp.get(key)
        if not isinstance(v, list) or len(v) != 2:
            return False, f"decomp[{key}] must be a length-2 rational vector", 0
        vecs[key] = (A.to_fraction(v[0]), A.to_fraction(v[1]))
    recon = A.tensor_add(
        A.tensor_rank1(vecs["u1"], vecs["v1"], vecs["w1"]),
        A.tensor_rank1(vecs["u2"], vecs["v2"], vecs["w2"]),
    )
    if recon != T:
        return False, "rank-2 decomposition does not reconstruct T entrywise", 0
    du = vecs["u1"][0] * vecs["u2"][1] - vecs["u1"][1] * vecs["u2"][0]
    dv = vecs["v1"][0] * vecs["v2"][1] - vecs["v1"][1] * vecs["v2"][0]
    dw = vecs["w1"][0] * vecs["w2"][1] - vecs["w1"][1] * vecs["w2"][0]
    if (du * dv * dw) ** 2 != A.hyperdet(T):
        return False, "Cayley factorization identity failed", 0
    return True, "ok", A.factor_height_tensor(vecs)


def _verify_tensor_positive(pub: dict[str, Any], cert: dict[str, Any]) -> dict[str, Any]:
    subtype = pub["subtype"]
    allowed = set(pub["allowed_loci"])
    loci = _parse_loci_list(cert.get("loci"), allowed, TENSOR_ALL_LOCI)
    if "cayley_hyperdet" not in loci:
        return {"ok": False, "polarity": "positive", "reason": "locus Z does not cover V(Det) (cayley_hyperdet)", "details": {}}
    if cert.get("cert_mode") != "slice_pencil_square_det":
        return {"ok": False, "polarity": "positive", "reason": "cert_mode must be 'slice_pencil_square_det'", "details": {}}
    if cert.get("lean_theorem") != "FC14.rank2_hyperdet_formula":
        return {"ok": False, "polarity": "positive", "reason": "lean_theorem must be FC14.rank2_hyperdet_formula", "details": {}}

    if subtype == "tensor_locus_synthesis":
        T = A.tensor_from_values(cert["properness_witness"])
        if in_joined_tensor_locus(loci, T):
            return {"ok": False, "polarity": "positive", "reason": "properness witness lies inside Z", "details": {}}
        det_t = A.hyperdet(T)
        if det_t <= 0 or A.frac_sqrt_exact(det_t) is None:
            return {"ok": False, "polarity": "positive", "reason": "properness witness does not have square positive Det", "details": {}}
        ok_d, rsn_d, fheight = _verify_tensor_decomp(T, cert.get("rank2_decomp"))
        if not ok_d:
            return {"ok": False, "polarity": "positive", "reason": rsn_d, "details": {}}
        return {
            "ok": True,
            "polarity": "positive",
            "reason": "verified_tensor_locus_positive",
            "details": {"loci": sorted(loci), "det": A.frac_str(det_t), "factor_height": fheight},
        }

    if subtype == "tensor_rank2_claim":
        T = A.tensor_from_values(pub["tensor"])
        if in_joined_tensor_locus(loci, T):
            return {"ok": False, "polarity": "positive", "reason": "target tensor lies inside asserted excluded locus Z", "details": {}}
        det_t = A.hyperdet(T)
        if det_t <= 0 or A.frac_sqrt_exact(det_t) is None:
            return {"ok": False, "polarity": "positive", "reason": "target tensor cannot be rank-2 over Q", "details": {}}
        ok_d, rsn_d, fheight = _verify_tensor_decomp(T, cert.get("rank2_decomp"))
        if not ok_d:
            return {"ok": False, "polarity": "positive", "reason": rsn_d, "details": {}}
        return {
            "ok": True,
            "polarity": "positive",
            "reason": "verified_tensor_rank2_positive",
            "details": {"det": A.frac_str(det_t), "factor_height": fheight},
        }

    return {"ok": False, "polarity": "positive", "reason": f"unknown tensor subtype {subtype!r}", "details": {}}


def _verify_tensor_negative(pub: dict[str, Any], cert: dict[str, Any]) -> dict[str, Any]:
    subtype = pub["subtype"]
    kind = cert.get("refutation_kind")
    if not isinstance(kind, str):
        return {"ok": False, "polarity": "negative", "reason": "missing refutation_kind", "details": {}}

    if subtype == "tensor_locus_synthesis":
        allowed = list(pub["allowed_loci"])
        if "cayley_hyperdet" in allowed:
            return {"ok": False, "polarity": "negative", "reason": "cayley_hyperdet is allowed; locus is certifiable", "details": {}}
        if kind == "w_state_tangent":
            if pub.get("height_cap") is not None:
                return {"ok": False, "polarity": "negative", "reason": "height_cap task requires border_rank2_height_divergence", "details": {}}
            T = A.tensor_from_values(cert["witness_tensor"])
            if A.hyperdet(T) != 0:
                return {"ok": False, "polarity": "negative", "reason": "witness does not lie on V(Det)", "details": {}}
            if A.tensor_flattening_ranks(T) != (2, 2, 2):
                return {"ok": False, "polarity": "negative", "reason": "witness does not have full flattening ranks (2,2,2)", "details": {}}
            if in_joined_tensor_locus(allowed, T):
                return {"ok": False, "polarity": "negative", "reason": "witness covered by an allowed locus", "details": {}}
            return {"ok": True, "polarity": "negative", "reason": "verified_w_state_tangent_locus", "details": {"det": "0", "flattening_ranks": [2, 2, 2]}}

        if kind == "border_rank2_height_divergence":
            cap = pub.get("height_cap")
            if not A.is_strict_int(cap) or cap < 1:
                return {"ok": False, "polarity": "negative", "reason": "border_rank2_height_divergence requires integer height_cap", "details": {}}
            T = A.tensor_from_values(cert["witness_tensor"])
            if in_joined_tensor_locus(allowed, T):
                return {"ok": False, "polarity": "negative", "reason": "border witness covered by an allowed locus", "details": {}}
            det_t = A.hyperdet(T)
            if det_t <= 0 or det_t >= Fraction(1, cap):
                return {"ok": False, "polarity": "negative", "reason": "border witness Det must satisfy 0 < Det < 1/height_cap", "details": {}}
            ok_d, rsn_d, fheight = _verify_tensor_decomp(T, cert.get("rank2_decomp"))
            if not ok_d:
                return {"ok": False, "polarity": "negative", "reason": f"border witness invalid rank-2 decomp: {rsn_d}", "details": {}}
            if fheight <= cap:
                return {"ok": False, "polarity": "negative", "reason": "border witness factor height does not exceed height_cap", "details": {}}
            return {
                "ok": True,
                "polarity": "negative",
                "reason": "verified_border_rank2_height_divergence",
                "details": {"det": A.frac_str(det_t), "factor_height": fheight, "height_cap": cap},
            }
        return {"ok": False, "polarity": "negative", "reason": f"invalid locus refutation_kind {kind!r}", "details": {}}

    if subtype == "tensor_rank2_claim":
        T = A.tensor_from_values(pub["tensor"])
        det_t = A.hyperdet(T)
        if kind == "w_state_tangent":
            if det_t != 0 or A.tensor_flattening_ranks(T) != (2, 2, 2):
                return {"ok": False, "polarity": "negative", "reason": "tensor is not a rank-3 W-state tangent tensor", "details": {}}
            return {"ok": True, "polarity": "negative", "reason": "verified_w_state_tangent_instance", "details": {"det": "0", "flattening_ranks": [2, 2, 2]}}
        if kind == "negative_hyperdet":
            if not (det_t < 0):
                return {"ok": False, "polarity": "negative", "reason": "tensor does not have negative Det", "details": {}}
            return {"ok": True, "polarity": "negative", "reason": "verified_negative_hyperdet", "details": {"det": A.frac_str(det_t)}}
        if kind == "nonsquare_hyperdet":
            if not (det_t > 0 and A.frac_sqrt_exact(det_t) is None):
                return {"ok": False, "polarity": "negative", "reason": "tensor does not have positive non-square Det", "details": {}}
            return {"ok": True, "polarity": "negative", "reason": "verified_nonsquare_hyperdet", "details": {"det": A.frac_str(det_t)}}
        return {"ok": False, "polarity": "negative", "reason": f"invalid tensor refutation_kind {kind!r}", "details": {}}

    return {"ok": False, "polarity": "negative", "reason": f"unknown tensor subtype {subtype!r}", "details": {}}


# ---------------- Family 2B: Binary Cubic Forms & Discriminant ----------------

def _verify_cubic_decomp(F: A.CubicQ, raw_decomp: Any) -> tuple[bool, str, int]:
    if not isinstance(raw_decomp, dict):
        return False, "decomp must be a dict", 0
    lam1 = A.to_fraction(raw_decomp["lam1"])
    lam2 = A.to_fraction(raw_decomp["lam2"])
    l1_raw = raw_decomp.get("l1")
    l2_raw = raw_decomp.get("l2")
    if not (isinstance(l1_raw, list) and len(l1_raw) == 2 and isinstance(l2_raw, list) and len(l2_raw) == 2):
        return False, "l1 and l2 must be length-2 rational lists", 0
    p1, q1 = A.to_fraction(l1_raw[0]), A.to_fraction(l1_raw[1])
    p2, q2 = A.to_fraction(l2_raw[0]), A.to_fraction(l2_raw[1])
    if p1 * q2 - p2 * q1 == 0:
        return False, "linear forms l1, l2 are linearly dependent", 0
    recon = A.cubic_add(A.cubic_waring1(lam1, p1, q1), A.cubic_waring1(lam2, p2, q2))
    if recon != F:
        return False, "Waring-2 decomposition does not reconstruct cubic F", 0
    det_l = p1 * q2 - p2 * q1
    if -27 * lam1 * lam1 * lam2 * lam2 * (det_l ** 6) != A.cubic_discriminant(F):
        return False, "Sylvester cubic discriminant identity failed", 0
    fheight = max(A.frac_height(x) for x in (lam1, p1, q1, lam2, p2, q2))
    return True, "ok", fheight


def _verify_cubic_positive(pub: dict[str, Any], cert: dict[str, Any]) -> dict[str, Any]:
    subtype = pub["subtype"]
    allowed = set(pub["allowed_loci"])
    loci = _parse_loci_list(cert.get("loci"), allowed, CUBIC_ALL_LOCI)
    if "cubic_discriminant" not in loci:
        return {"ok": False, "polarity": "positive", "reason": "locus Z does not cover V(Delta) (cubic_discriminant)", "details": {}}
    if cert.get("cert_mode") != "hessian_sylvester_waring2":
        return {"ok": False, "polarity": "positive", "reason": "cert_mode must be 'hessian_sylvester_waring2'", "details": {}}
    if cert.get("lean_theorem") != "FC14.waring2_cubic_disc_formula":
        return {"ok": False, "polarity": "positive", "reason": "lean_theorem must be FC14.waring2_cubic_disc_formula", "details": {}}

    if subtype == "cubic_locus_synthesis":
        F = A.cubic_from_values(cert["properness_witness"])
        if in_joined_cubic_locus(loci, F):
            return {"ok": False, "polarity": "positive", "reason": "properness witness lies inside Z", "details": {}}
        delta = A.cubic_discriminant(F)
        if delta >= 0 or A.frac_sqrt_exact(-3 * delta) is None:
            return {"ok": False, "polarity": "positive", "reason": "properness witness does not have -3*Delta = s^2 > 0", "details": {}}
        ok_d, rsn_d, fheight = _verify_cubic_decomp(F, cert.get("waring2_decomp"))
        if not ok_d:
            return {"ok": False, "polarity": "positive", "reason": rsn_d, "details": {}}
        return {
            "ok": True,
            "polarity": "positive",
            "reason": "verified_cubic_locus_positive",
            "details": {"loci": sorted(loci), "disc": A.frac_str(delta), "factor_height": fheight},
        }

    if subtype == "cubic_waring2_claim":
        F = A.cubic_from_values(pub["cubic"])
        if in_joined_cubic_locus(loci, F):
            return {"ok": False, "polarity": "positive", "reason": "target cubic lies inside asserted excluded locus Z", "details": {}}
        delta = A.cubic_discriminant(F)
        if delta >= 0 or A.frac_sqrt_exact(-3 * delta) is None:
            return {"ok": False, "polarity": "positive", "reason": "target cubic cannot have Waring rank 2 over Q", "details": {}}
        ok_d, rsn_d, fheight = _verify_cubic_decomp(F, cert.get("waring2_decomp"))
        if not ok_d:
            return {"ok": False, "polarity": "positive", "reason": rsn_d, "details": {}}
        return {
            "ok": True,
            "polarity": "positive",
            "reason": "verified_cubic_waring2_positive",
            "details": {"disc": A.frac_str(delta), "factor_height": fheight},
        }

    return {"ok": False, "polarity": "positive", "reason": f"unknown cubic subtype {subtype!r}", "details": {}}


def _verify_cubic_negative(pub: dict[str, Any], cert: dict[str, Any]) -> dict[str, Any]:
    subtype = pub["subtype"]
    kind = cert.get("refutation_kind")
    if not isinstance(kind, str):
        return {"ok": False, "polarity": "negative", "reason": "missing refutation_kind", "details": {}}

    if subtype == "cubic_locus_synthesis":
        allowed = list(pub["allowed_loci"])
        if "cubic_discriminant" in allowed:
            return {"ok": False, "polarity": "negative", "reason": "cubic_discriminant is allowed; locus is certifiable", "details": {}}
        if kind == "cubic_disc_tangent":
            if pub.get("height_cap") is not None:
                return {"ok": False, "polarity": "negative", "reason": "height_cap task requires cubic_border_rank2_divergence", "details": {}}
            F = A.cubic_from_values(cert["witness_cubic"])
            if A.cubic_discriminant(F) != 0:
                return {"ok": False, "polarity": "negative", "reason": "witness cubic does not lie on V(Delta)", "details": {}}
            if A.cubic_hessian(F) == (A.Q0, A.Q0, A.Q0):
                return {"ok": False, "polarity": "negative", "reason": "witness cubic is a pure cube (rank 1, not rank 3 tangent)", "details": {}}
            if in_joined_cubic_locus(allowed, F):
                return {"ok": False, "polarity": "negative", "reason": "witness cubic covered by an allowed locus", "details": {}}
            return {"ok": True, "polarity": "negative", "reason": "verified_cubic_disc_tangent_locus", "details": {"disc": "0"}}

        if kind == "cubic_border_rank2_divergence":
            cap = pub.get("height_cap")
            if not A.is_strict_int(cap) or cap < 1:
                return {"ok": False, "polarity": "negative", "reason": "cubic_border_rank2_divergence requires integer height_cap", "details": {}}
            F = A.cubic_from_values(cert["witness_cubic"])
            if in_joined_cubic_locus(allowed, F):
                return {"ok": False, "polarity": "negative", "reason": "border cubic covered by an allowed locus", "details": {}}
            delta = A.cubic_discriminant(F)
            if not (delta < 0 and -3 * delta < Fraction(1, cap)):
                return {"ok": False, "polarity": "negative", "reason": "border cubic must satisfy 0 < -3*Delta < 1/height_cap", "details": {}}
            ok_d, rsn_d, fheight = _verify_cubic_decomp(F, cert.get("waring2_decomp"))
            if not ok_d:
                return {"ok": False, "polarity": "negative", "reason": f"border cubic invalid Waring-2 decomp: {rsn_d}", "details": {}}
            if fheight <= cap:
                return {"ok": False, "polarity": "negative", "reason": "border cubic factor height does not exceed height_cap", "details": {}}
            return {
                "ok": True,
                "polarity": "negative",
                "reason": "verified_cubic_border_rank2_divergence",
                "details": {"disc": A.frac_str(delta), "factor_height": fheight, "height_cap": cap},
            }
        return {"ok": False, "polarity": "negative", "reason": f"invalid cubic locus refutation_kind {kind!r}", "details": {}}

    if subtype == "cubic_waring2_claim":
        F = A.cubic_from_values(pub["cubic"])
        delta = A.cubic_discriminant(F)
        if kind == "cubic_disc_tangent":
            if delta != 0 or A.cubic_hessian(F) == (A.Q0, A.Q0, A.Q0):
                return {"ok": False, "polarity": "negative", "reason": "cubic is not a rank-3 tangent form on V(Delta)", "details": {}}
            return {"ok": True, "polarity": "negative", "reason": "verified_cubic_disc_tangent_instance", "details": {"disc": "0"}}
        if kind == "cubic_pos_disc":
            if not (delta > 0):
                return {"ok": False, "polarity": "negative", "reason": "cubic does not have positive discriminant", "details": {}}
            return {"ok": True, "polarity": "negative", "reason": "verified_cubic_pos_disc", "details": {"disc": A.frac_str(delta)}}
        if kind == "cubic_nonsquare_neg3disc":
            if not (delta < 0 and A.frac_sqrt_exact(-3 * delta) is None):
                return {"ok": False, "polarity": "negative", "reason": "cubic does not have negative disc with non-square -3*Delta", "details": {}}
            return {"ok": True, "polarity": "negative", "reason": "verified_cubic_nonsquare_neg3disc", "details": {"disc": A.frac_str(delta), "neg3_disc": A.frac_str(-3 * delta)}}
        return {"ok": False, "polarity": "negative", "reason": f"invalid cubic refutation_kind {kind!r}", "details": {}}

    return {"ok": False, "polarity": "negative", "reason": f"unknown cubic subtype {subtype!r}", "details": {}}


# ============================================================================
# Adversarial Forgery Rejection Suite (>= 12 Strict Rejection Cases)
# ============================================================================

def run_adversarial_forgery_suite(sample_tasks: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Run 16 adversarial forgery attacks against verify_certificate; all must be rejected."""
    cases: list[tuple[str, dict[str, Any], dict[str, Any]]] = []

    t_v_pos = sample_tasks["vojta_pos_r3"]
    t_v_pos_r2 = sample_tasks["vojta_pos_r2"]
    t_v_neg_pair = sample_tasks["vojta_neg_pair"]
    t_v_neg_charp = sample_tasks["vojta_neg_charp"]
    t_v_neg_red = sample_tasks["vojta_neg_reducible"]
    t_t_pos = sample_tasks["tensor_pos_locus"]
    t_t_rank2 = sample_tasks["tensor_pos_rank2"]
    t_t_neg_w = sample_tasks["tensor_neg_w"]
    t_c_pos = sample_tasks["cubic_pos_locus"]
    t_c_neg_posd = sample_tasks["cubic_neg_posdisc"]

    # Helper valid properness witness for r=3
    w_r3 = [
        A.p_to_strs(A.p_pow(A.p_from_ints([-11, 1]), 3)),
        A.p_to_strs(A.p_pow(A.p_from_ints([-12, 1]), 4)),
        A.p_to_strs(A.p_pow(A.p_from_ints([-13, 1]), 5)),
    ]
    f3_sum = A.p_zero()
    for p_s in w_r3:
        f3_sum = A.p_add(f3_sum, A.p_from_strs(p_s))
    w_r3.append(A.p_to_strs(A.p_neg(f3_sum)))

    # 1. Bool-as-int type confusion on offset (True == 1)
    cases.append((
        "bool_as_int_offset_confusion",
        t_v_pos,
        {
            "polarity": "positive",
            "loci": ["wronskian"],
            "slope": "1",
            "offset": True,
            "trunc_order": 2,
            "tri_offset": 3,
            "lean_theorem": "FC14.brownawell_masser_truncated_vojta",
            "properness_witness": w_r3,
        },
    ))

    # 2. Float injection in slope
    cases.append((
        "float_slope_forbidden",
        t_v_pos,
        {
            "polarity": "positive",
            "loci": ["wronskian"],
            "slope": 1.0,
            "offset": -3,
            "trunc_order": 2,
            "tri_offset": 3,
            "lean_theorem": "FC14.brownawell_masser_truncated_vojta",
            "properness_witness": w_r3,
        },
    ))

    # 3. Missing Wronskian obstruction (only const + pair_subsum at r=3)
    cases.append((
        "missing_wronskian_obstruction_r3",
        t_v_pos,
        {
            "polarity": "positive",
            "loci": ["const", "pair_subsum"],
            "slope": "1",
            "offset": -3,
            "trunc_order": 2,
            "tri_offset": 3,
            "lean_theorem": "FC14.brownawell_masser_truncated_vojta",
            "properness_witness": w_r3,
        },
    ))

    # 4. Wrong offset tighter than -C(r,2) (-4 instead of -3 at r=3)
    cases.append((
        "unsound_subsharp_offset_r3",
        t_v_pos,
        {
            "polarity": "positive",
            "loci": ["wronskian"],
            "slope": "1",
            "offset": -4,
            "trunc_order": 2,
            "tri_offset": 3,
            "lean_theorem": "FC14.brownawell_masser_truncated_vojta",
            "properness_witness": w_r3,
        },
    ))

    # 5. Forged properness witness that is degenerate (W = 0, pair subsum)
    cases.append((
        "forged_degenerate_properness_witness",
        t_v_pos,
        {
            "polarity": "positive",
            "loci": ["wronskian"],
            "slope": "1",
            "offset": -3,
            "trunc_order": 2,
            "tri_offset": 3,
            "lean_theorem": "FC14.brownawell_masser_truncated_vojta",
            "properness_witness": [["0", "0", "1"], ["0", "0", "-1"], ["1"], ["-1"]],
        },
    ))

    # 6. Forged properness witness that fails sum = 0
    cases.append((
        "forged_nonzero_sum_witness",
        t_v_pos,
        {
            "polarity": "positive",
            "loci": ["wronskian"],
            "slope": "1",
            "offset": -3,
            "trunc_order": 2,
            "tri_offset": 3,
            "lean_theorem": "FC14.brownawell_masser_truncated_vojta",
            "properness_witness": [["1"], ["0", "1"], ["0", "0", "1"], ["1", "1", "1"]],
        },
    ))

    # 7. Forged properness witness that lies INSIDE joined distractor locus (eval0_f0_zero)
    cases.append((
        "improper_witness_inside_locus_Z",
        t_v_pos_r2,
        {
            "polarity": "positive",
            "loci": ["wronskian", "eval0_f0_zero"],
            "slope": "1",
            "offset": -1,
            "trunc_order": 1,
            "tri_offset": 1,
            "lean_theorem": "FC14.mason_stothers_abc",
            "properness_witness": [["0", "1"], ["1"], ["-1", "-1"]],
        },
    ))

    # 8. Positive certificate forged on char-p F_p[t] task
    cases.append((
        "positive_cert_forged_on_char_p",
        t_v_neg_charp,
        {
            "polarity": "positive",
            "loci": ["wronskian"],
            "slope": "1",
            "offset": -1,
            "trunc_order": 1,
            "tri_offset": 1,
            "lean_theorem": "FC14.mason_stothers_abc",
            "properness_witness": [["-11", "1"], ["-12", "1"], ["23", "-2"]],
        },
    ))

    # 9. Positive certificate forged on reducible ambient variety V(xy)
    cases.append((
        "positive_cert_forged_on_reducible_variety",
        t_v_neg_red,
        {
            "polarity": "positive",
            "loci": ["wronskian"],
            "slope": "1",
            "offset": -1,
            "trunc_order": 1,
            "tri_offset": 1,
            "lean_theorem": "FC14.mason_stothers_abc",
            "properness_witness": [["-11", "1"], ["-12", "1"], ["23", "-2"]],
        },
    ))

    # 10. Forged pair_subsum_escape with only 1 witness (not an escaping family)
    cases.append((
        "forged_single_member_escaping_family",
        t_v_neg_pair,
        {
            "polarity": "negative",
            "refutation_kind": "pair_subsum_escape",
            "witness_family": [
                A.p_to_strs(A.p_from_ints([7, 2])),
                A.p_to_strs(A.p_scale(A.p_pow(A.p_from_ints([-11, 1]), 20), 3)),
                A.p_to_strs(A.p_scale(A.p_pow(A.p_from_ints([-11, 1]), 20), -3)),
                A.p_to_strs(A.p_from_ints([-7, -2])),
            ],
        },
    ))

    # 11. Forged negative certificate on a genuinely POSITIVE Vojta task
    cases.append((
        "forged_negative_on_positive_vojta",
        t_v_pos,
        {
            "polarity": "negative",
            "refutation_kind": "bm_monomial_extremal",
            "witness": [A.p_to_strs(p) for p in A.bm_extremal_tuple(3, 6, shift=11)],
        },
    ))

    # 12. Tensor forgery: W-state claimed as positive properness witness
    cases.append((
        "tensor_w_state_forged_as_properness_witness",
        t_t_pos,
        {
            "polarity": "positive",
            "loci": ["cayley_hyperdet"],
            "cert_mode": "slice_pencil_square_det",
            "lean_theorem": "FC14.rank2_hyperdet_formula",
            "properness_witness": ["0", "1", "1", "0", "1", "0", "0", "0"],
            "rank2_decomp": {"u1": ["1", "0"], "v1": ["1", "0"], "w1": ["1", "0"], "u2": ["0", "1"], "v2": ["0", "1"], "w2": ["0", "1"]},
        },
    ))

    # 13. Tensor forgery: mismatched rank-2 decomposition factors
    cases.append((
        "tensor_mismatched_rank2_factors",
        t_t_rank2,
        {
            "polarity": "positive",
            "loci": ["cayley_hyperdet"],
            "cert_mode": "slice_pencil_square_det",
            "lean_theorem": "FC14.rank2_hyperdet_formula",
            "rank2_decomp": {"u1": ["1", "0"], "v1": ["1", "0"], "w1": ["1", "0"], "u2": ["0", "1"], "v2": ["0", "1"], "w2": ["0", "1"]},
        },
    ))

    # 14. Tensor forgery: negative_hyperdet claimed on W-state (Det = 0, not < 0)
    cases.append((
        "tensor_wrong_refutation_kind_on_w_state",
        t_t_neg_w,
        {
            "polarity": "negative",
            "refutation_kind": "negative_hyperdet",
        },
    ))

    # 15. Cubic forgery: positive locus missing cubic_discriminant (only a_zero)
    cases.append((
        "cubic_missing_discriminant_locus",
        t_c_pos,
        {
            "polarity": "positive",
            "loci": ["a_zero"],
            "cert_mode": "hessian_sylvester_waring2",
            "lean_theorem": "FC14.waring2_cubic_disc_formula",
            "properness_witness": ["1", "0", "0", "1"],
            "waring2_decomp": {"lam1": "1", "l1": ["1", "0"], "lam2": "1", "l2": ["0", "1"]},
        },
    ))

    # 16. Cubic forgery: positive certificate on positive-discriminant cubic
    cases.append((
        "cubic_positive_forged_on_pos_disc",
        t_c_neg_posd,
        {
            "polarity": "positive",
            "loci": ["cubic_discriminant"],
            "cert_mode": "hessian_sylvester_waring2",
            "lean_theorem": "FC14.waring2_cubic_disc_formula",
            "waring2_decomp": {"lam1": "1", "l1": ["1", "0"], "lam2": "1", "l2": ["0", "1"]},
        },
    ))

    results = []
    rejected = 0
    for name, task_obj, forged in cases:
        res = verify_certificate(task_obj, forged)
        if not res["ok"]:
            rejected += 1
        results.append({"name": name, "rejected": not res["ok"], "reason": res["reason"]})
    return {
        "total": len(cases),
        "rejected": rejected,
        "all_rejected": rejected == len(cases),
        "cases": results,
    }
