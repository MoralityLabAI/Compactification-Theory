"""AEG-02 Independent Exact Algebraic Verifier, Metered Arithmetic, and Naive Baselines.

Pure Python 3.12 standard library only (exact `int` and `fractions.Fraction`).
Zero floating-point arithmetic anywhere in verification or solving.

Implements two symbolic (Z, B) algebraic certificate families:
  1. `vojta_wronskian`: Coprime zero-sum polynomial tuples (f_0, ..., f_r) in Q[t]
     - `OUTSIDE_Z`: Bezout coprimality + certified excess-factor GCD chains E_{r-1}(f_i)
       + exact quotient multiplication prod_i E_{r-1}(f_i) * Q == W(f_0, ..., f_{r-1})
       + exact Brownawell-Masser bound max_deg + r(r-1)/2 <= sum_i N^{(r-1)}(f_i).
     - `ON_EXCEPTIONAL_LOCUS`: Bezout coprimality + nonzero Q-linear dependence vector
       c = (c_0, ..., c_{r-1}) satisfying sum_{i=0}^{r-1} c_i f_i == 0 (which forces
       W(f_0, ..., f_{r-1}) == 0 identically without computing the r x r determinant).
  2. `cayley_tensor`: Integer 2x2x2 tensors T in Z^8
     - `RANK2_OVER_Q`: Explicit rational factors (u1, v1, w1, u2, v2, w2) reconstructing
       T identically and satisfying Det(T) == det(u)^2 * det(v)^2 * det(w)^2.
     - `OBSTRUCTED_OVER_Q`: Exact certificate of one of three mutually exclusive
       obstructions over Q:
         * `NEGATIVE_HYPERDET`: Det(T) < 0
         * `NONSQUARE_POSITIVE_HYPERDET`: s >= 0 with s^2 < Det(T) < (s + 1)^2
         * `ON_VDET_RANK3_FLATTENINGS`: Det(T) == 0 with explicit nonzero 2x2 minor
           witnesses in all three 2x4 mode flattenings (proving rank_Q(T) = 3).
"""
from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
import hashlib
import json
import math
from pathlib import Path
import re
from typing import Any


FAMILY_VOJTA = "vojta_wronskian"
FAMILY_TENSOR = "cayley_tensor"
FAMILIES = (FAMILY_VOJTA, FAMILY_TENSOR)

VERDICTS_BY_FAMILY = {
    FAMILY_VOJTA: ("OUTSIDE_Z", "ON_EXCEPTIONAL_LOCUS"),
    FAMILY_TENSOR: ("RANK2_OVER_Q", "OBSTRUCTED_OVER_Q"),
}

OUTSIDE_Z_WITNESS_FIELDS = {
    "bezout_coprime",
    "excess_chains",
    "quotient",
    "max_degree",
    "sum_truncated_degree",
    "triangle_offset",
}
EXCESS_STEP_FIELDS = {"g", "q", "p", "u", "v"}
EXCEPTIONAL_WITNESS_FIELDS = {"bezout_coprime", "dependence_vector"}

RANK2_WITNESS_FIELDS = {"u1", "v1", "w1", "u2", "v2", "w2", "hyperdet", "det_product"}
OBSTRUCTED_NEG_FIELDS = {"obstruction_kind", "hyperdet"}
OBSTRUCTED_NONSQ_FIELDS = {"obstruction_kind", "hyperdet", "bracket_s"}
OBSTRUCTED_VDET_FIELDS = {"obstruction_kind", "hyperdet", "minor_u", "minor_v", "minor_w"}

_CANONICAL_INT_RE = re.compile(r"^(?:0|-?[1-9][0-9]*)$")
_CANONICAL_POS_INT_RE = re.compile(r"^[1-9][0-9]*$")
MAX_STR_LEN = 20000
MAX_POLY_DEGREE = 128
MAX_TUPLE_LEN = 8


class VerificationError(ValueError):
    """Raised when an untrusted algebraic witness or input schema fails exact verification."""


def require(condition: bool, message: str) -> None:
    if not condition:
        raise VerificationError(message)


def is_strict_int(value: Any) -> bool:
    return type(value) is int


def canonical_json_bytes(value: Any) -> bytes:
    return (
        json.dumps(
            value,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=True,
            allow_nan=False,
        )
        + "\n"
    ).encode("ascii")


def digest_canonical(value: Any) -> str:
    return hashlib.sha256(canonical_json_bytes(value)).hexdigest()


def read_strict_json(path: Path) -> Any:
    def pairs(items: list[tuple[str, Any]]) -> dict[str, Any]:
        result: dict[str, Any] = {}
        for key, value in items:
            require(key not in result, "duplicate JSON key")
            result[key] = value
        return result

    def reject_constant(token: str) -> Any:
        raise VerificationError(f"nonfinite JSON constant: {token}")

    return json.loads(
        Path(path).read_bytes(),
        object_pairs_hook=pairs,
        parse_constant=reject_constant,
    )


def format_int_str(n: int) -> str:
    require(is_strict_int(n), "expected strict int")
    return str(n)


def parse_canonical_int_str(raw: Any) -> int:
    require(type(raw) is str and 1 <= len(raw) <= MAX_STR_LEN, "expected canonical integer string")
    require(_CANONICAL_INT_RE.fullmatch(raw) is not None, f"noncanonical integer string: {raw!r}")
    return int(raw)


def format_rational_str(q: Fraction) -> str:
    require(type(q) is Fraction, "expected Fraction")
    if q.denominator == 1:
        return str(q.numerator)
    return f"{q.numerator}/{q.denominator}"


def parse_canonical_rational_str(raw: Any) -> Fraction:
    require(type(raw) is str and 1 <= len(raw) <= MAX_STR_LEN, "expected canonical rational string")
    if "/" not in raw:
        require(_CANONICAL_INT_RE.fullmatch(raw) is not None, f"noncanonical rational string: {raw!r}")
        return Fraction(int(raw), 1)
    parts = raw.split("/")
    require(len(parts) == 2, f"malformed rational string: {raw!r}")
    num_s, den_s = parts
    require(_CANONICAL_INT_RE.fullmatch(num_s) is not None, f"noncanonical numerator: {raw!r}")
    require(_CANONICAL_POS_INT_RE.fullmatch(den_s) is not None, f"noncanonical denominator: {raw!r}")
    num = int(num_s)
    den = int(den_s)
    require(den >= 2, f"denominator must be >= 2 when slash is present: {raw!r}")
    require(num != 0, f"zero must be formatted as '0': {raw!r}")
    require(math.gcd(abs(num), den) == 1, f"unreduced rational string: {raw!r}")
    return Fraction(num, den)


def parse_int_poly(raw: Any) -> list[int]:
    require(type(raw) is list and len(raw) <= MAX_POLY_DEGREE + 1, "invalid integer polynomial")
    for c in raw:
        require(is_strict_int(c), "polynomial coefficient must be strict int")
    if raw:
        require(raw[-1] != 0, "integer polynomial must be canonical (nonzero leading coeff)")
    return list(raw)


def parse_rat_poly(raw: Any) -> list[Fraction]:
    require(type(raw) is list and len(raw) <= 2 * MAX_POLY_DEGREE + 1, "invalid rational polynomial")
    coeffs = [parse_canonical_rational_str(c) for c in raw]
    if coeffs:
        require(coeffs[-1] != 0, "rational polynomial must be canonical (nonzero leading coeff)")
    return coeffs


def format_rat_poly(poly: list[Fraction]) -> list[str]:
    trimmed = poly_trim_q(poly)
    return [format_rational_str(c) for c in trimmed]


def parse_tensor(raw: Any) -> list[int]:
    require(type(raw) is list and len(raw) == 8, "tensor must be a length-8 list of strict ints")
    for entry in raw:
        require(is_strict_int(entry), "tensor entry must be strict int")
    return list(raw)


# ==============================================================================
# Exact Arithmetic Cost Meter (100% deterministic, zero floating point)
# ==============================================================================


@dataclass
class OpCounter:
    """Deterministic counter of exact scalar arithmetic operations."""

    int_add_sub: int = 0
    int_mul: int = 0
    int_div_mod: int = 0
    int_gcd: int = 0
    int_isqrt_steps: int = 0
    q_add_sub: int = 0
    q_mul: int = 0
    q_div: int = 0

    @property
    def int_ops(self) -> int:
        return self.int_add_sub + self.int_mul + self.int_div_mod + self.int_gcd

    @property
    def q_ops(self) -> int:
        return self.q_add_sub + self.q_mul + self.q_div

    @property
    def total_ops(self) -> int:
        return self.int_ops + self.q_ops

    def to_dict(self) -> dict[str, int]:
        return {
            "int_add_sub": self.int_add_sub,
            "int_mul": self.int_mul,
            "int_div_mod": self.int_div_mod,
            "int_gcd": self.int_gcd,
            "int_isqrt_steps": self.int_isqrt_steps,
            "q_add_sub": self.q_add_sub,
            "q_mul": self.q_mul,
            "q_div": self.q_div,
            "int_ops": self.int_ops,
            "q_ops": self.q_ops,
            "total_ops": self.total_ops,
        }

    def add_from(self, other: "OpCounter") -> None:
        self.int_add_sub += other.int_add_sub
        self.int_mul += other.int_mul
        self.int_div_mod += other.int_div_mod
        self.int_gcd += other.int_gcd
        self.int_isqrt_steps += other.int_isqrt_steps
        self.q_add_sub += other.q_add_sub
        self.q_mul += other.q_mul
        self.q_div += other.q_div


def _iadd(a: int, b: int, c: OpCounter) -> int:
    c.int_add_sub += 1
    return a + b


def _isub(a: int, b: int, c: OpCounter) -> int:
    c.int_add_sub += 1
    return a - b


def _imul(a: int, b: int, c: OpCounter) -> int:
    c.int_mul += 1
    return a * b


def _idiv(a: int, b: int, c: OpCounter) -> int:
    c.int_div_mod += 1
    return a // b


def _qadd(a: Fraction, b: Fraction, c: OpCounter) -> Fraction:
    c.q_add_sub += 1
    return a + b


def _qsub(a: Fraction, b: Fraction, c: OpCounter) -> Fraction:
    c.q_add_sub += 1
    return a - b


def _qmul(a: Fraction, b: Fraction, c: OpCounter) -> Fraction:
    c.q_mul += 1
    return a * b


def _qdiv(a: Fraction, b: Fraction, c: OpCounter) -> Fraction:
    require(b != 0, "rational division by zero")
    c.q_div += 1
    return a / b


def metered_isqrt(n: int, c: OpCounter) -> int:
    """Exact Newton integer square root floor(sqrt(n)) for n >= 0, fully metered."""
    require(is_strict_int(n) and n >= 0, "isqrt requires nonnegative strict int")
    if n < 2:
        return n
    # Initial upper bound 2^ceil(bit_length/2)
    x = 1 << ((n.bit_length() + 1) >> 1)
    while True:
        c.int_isqrt_steps += 1
        q = _idiv(n, x, c)
        s = _iadd(x, q, c)
        y = _idiv(s, 2, c)
        if y >= x:
            return x
        x = y


# ==============================================================================
# Exact Polynomial Arithmetic over Z[t] and Q[t]
# ==============================================================================


def poly_trim_int(p: list[int]) -> list[int]:
    out = list(p)
    while out and out[-1] == 0:
        out.pop()
    return out


def poly_trim_q(p: list[Fraction]) -> list[Fraction]:
    out = list(p)
    while out and out[-1] == 0:
        out.pop()
    return out


def poly_deg(p: list[Any]) -> int:
    return len(p) - 1


def poly_int_to_q(p: list[int]) -> list[Fraction]:
    return [Fraction(x, 1) for x in poly_trim_int(p)]


def poly_add_int(a: list[int], b: list[int], c: OpCounter) -> list[int]:
    n = max(len(a), len(b))
    out = []
    for i in range(n):
        ai = a[i] if i < len(a) else 0
        bi = b[i] if i < len(b) else 0
        out.append(_iadd(ai, bi, c))
    return poly_trim_int(out)


def poly_sub_int(a: list[int], b: list[int], c: OpCounter) -> list[int]:
    n = max(len(a), len(b))
    out = []
    for i in range(n):
        ai = a[i] if i < len(a) else 0
        bi = b[i] if i < len(b) else 0
        out.append(_isub(ai, bi, c))
    return poly_trim_int(out)


def poly_mul_int(a: list[int], b: list[int], c: OpCounter) -> list[int]:
    if not a or not b:
        return []
    out = [0] * (len(a) + len(b) - 1)
    for i, ai in enumerate(a):
        if ai == 0:
            continue
        for j, bj in enumerate(b):
            if bj == 0:
                continue
            prod = _imul(ai, bj, c)
            out[i + j] = _iadd(out[i + j], prod, c)
    return poly_trim_int(out)


def poly_deriv_int(a: list[int], c: OpCounter) -> list[int]:
    if len(a) <= 1:
        return []
    out = [_imul(a[i], i, c) for i in range(1, len(a))]
    return poly_trim_int(out)


def poly_det_int(mat: list[list[list[int]]], c: OpCounter) -> list[int]:
    n = len(mat)
    if n == 0:
        return [1]
    if n == 1:
        return list(mat[0][0])
    if n == 2:
        t1 = poly_mul_int(mat[0][0], mat[1][1], c)
        t2 = poly_mul_int(mat[0][1], mat[1][0], c)
        return poly_sub_int(t1, t2, c)
    acc: list[int] = []
    for col in range(n):
        entry = mat[0][col]
        if not entry:
            continue
        sub = [
            [mat[r][k] for k in range(n) if k != col]
            for r in range(1, n)
        ]
        term = poly_mul_int(entry, poly_det_int(sub, c), c)
        if col % 2 == 0:
            acc = poly_add_int(acc, term, c) if acc else term
        else:
            acc = poly_sub_int(acc, term, c)
    return acc


def poly_wronskian_int(polys: list[list[int]], c: OpCounter) -> list[int]:
    r = len(polys)
    mat: list[list[list[int]]] = []
    for i in range(r):
        row = []
        cur = poly_trim_int(polys[i])
        for j in range(r):
            row.append(cur)
            if j + 1 < r:
                cur = poly_deriv_int(cur, c)
        mat.append(row)
    return poly_det_int(mat, c)


def poly_monic_q(p: list[Fraction], c: OpCounter) -> list[Fraction]:
    p = poly_trim_q(p)
    if not p:
        return []
    lc = p[-1]
    if lc == 1:
        return list(p)
    return [_qdiv(x, lc, c) for x in p]


def poly_add_q(a: list[Fraction], b: list[Fraction], c: OpCounter) -> list[Fraction]:
    n = max(len(a), len(b))
    out = []
    zero = Fraction(0, 1)
    for i in range(n):
        ai = a[i] if i < len(a) else zero
        bi = b[i] if i < len(b) else zero
        out.append(_qadd(ai, bi, c))
    return poly_trim_q(out)


def poly_sub_q(a: list[Fraction], b: list[Fraction], c: OpCounter) -> list[Fraction]:
    n = max(len(a), len(b))
    out = []
    zero = Fraction(0, 1)
    for i in range(n):
        ai = a[i] if i < len(a) else zero
        bi = b[i] if i < len(b) else zero
        out.append(_qsub(ai, bi, c))
    return poly_trim_q(out)


def poly_scale_q(p: list[Fraction], s: Fraction, c: OpCounter) -> list[Fraction]:
    if not p or s == 0:
        return []
    if s == 1:
        return list(p)
    return [_qmul(x, s, c) for x in p]


def poly_mul_q(a: list[Fraction], b: list[Fraction], c: OpCounter) -> list[Fraction]:
    if not a or not b:
        return []
    zero = Fraction(0, 1)
    out = [zero] * (len(a) + len(b) - 1)
    for i, ai in enumerate(a):
        if ai == 0:
            continue
        for j, bj in enumerate(b):
            if bj == 0:
                continue
            prod = _qmul(ai, bj, c)
            out[i + j] = _qadd(out[i + j], prod, c)
    return poly_trim_q(out)


def poly_deriv_q(a: list[Fraction], c: OpCounter) -> list[Fraction]:
    if len(a) <= 1:
        return []
    out = [_qmul(a[i], Fraction(i, 1), c) for i in range(1, len(a))]
    return poly_trim_q(out)


def poly_divmod_q(a: list[Fraction], b: list[Fraction], c: OpCounter) -> tuple[list[Fraction], list[Fraction]]:
    b = poly_trim_q(b)
    require(len(b) > 0, "polynomial division by zero")
    rem = poly_trim_q(a)
    db = poly_deg(b)
    lcb = b[-1]
    if poly_deg(rem) < db:
        return [], rem
    zero = Fraction(0, 1)
    quot = [zero] * (poly_deg(rem) - db + 1)
    while rem and poly_deg(rem) >= db:
        shift = poly_deg(rem) - db
        factor = _qdiv(rem[-1], lcb, c)
        quot[shift] = factor
        for i in range(db + 1):
            if b[i] != 0:
                rem[shift + i] = _qsub(rem[shift + i], _qmul(factor, b[i], c), c)
        rem = poly_trim_q(rem)
    return poly_trim_q(quot), rem


def poly_gcd_q(a: list[Fraction], b: list[Fraction], c: OpCounter) -> list[Fraction]:
    x = poly_monic_q(a, c)
    y = poly_monic_q(b, c)
    while y:
        _, r = poly_divmod_q(x, y, c)
        x = y
        y = poly_monic_q(r, c)
    return x


def poly_xgcd_q(
    a: list[Fraction], b: list[Fraction], c: OpCounter
) -> tuple[list[Fraction], list[Fraction], list[Fraction]]:
    """Extended Euclidean GCD over Q[t]: returns (g, u, v) with g monic and u*a + v*b == g."""
    old_r, r = poly_trim_q(a), poly_trim_q(b)
    old_s, s = [Fraction(1, 1)], []
    old_t, t = [], [Fraction(1, 1)]
    while r:
        q, rem = poly_divmod_q(old_r, r, c)
        old_r, r = r, rem
        old_s, s = s, poly_sub_q(old_s, poly_mul_q(q, s, c), c)
        old_t, t = t, poly_sub_q(old_t, poly_mul_q(q, t, c), c)
    if not old_r:
        return [], [], []
    lc = old_r[-1]
    if lc != 1:
        inv = _qdiv(Fraction(1, 1), lc, c)
        old_r = poly_scale_q(old_r, inv, c)
        old_s = poly_scale_q(old_s, inv, c)
        old_t = poly_scale_q(old_t, inv, c)
    return old_r, old_s, old_t


def poly_gcd_list_q(polys: list[list[Fraction]], c: OpCounter) -> list[Fraction]:
    g: list[Fraction] = []
    for p in polys:
        g = poly_gcd_q(g, p, c)
        if poly_deg(g) == 0:
            break
    return g


def poly_bezout_list_q(polys: list[list[Fraction]], c: OpCounter) -> tuple[list[Fraction], list[list[Fraction]]]:
    """Compute (g, [b_0, ..., b_m]) with g monic and sum_i b_i * polys[i] == g.

    Uses a degree-sorted order to discover sparse low-degree Bezout witnesses early.
    """
    n = len(polys)
    nonzero_indices = [i for i in range(n) if polys[i]]
    require(len(nonzero_indices) > 0, "all polynomials are zero")
    # Degree-ascending order finds constant or low-degree coprime pairs immediately
    order = sorted(nonzero_indices, key=lambda idx: (poly_deg(polys[idx]), idx))
    bezout: list[list[Fraction]] = [[] for _ in range(n)]
    first = order[0]
    lc0 = polys[first][-1]
    inv0 = _qdiv(Fraction(1, 1), lc0, c) if lc0 != 1 else Fraction(1, 1)
    g = poly_scale_q(polys[first], inv0, c)
    bezout[first] = [inv0]
    active = [first]
    for idx in order[1:]:
        if poly_deg(g) == 0:
            break
        g_new, u, v = poly_xgcd_q(g, polys[idx], c)
        for prev in active:
            bezout[prev] = poly_mul_q(u, bezout[prev], c)
        bezout[idx] = v
        active.append(idx)
        g = g_new
    return g, bezout


def nullspace_vector_q(polys: list[list[Fraction]], c: OpCounter) -> list[Fraction] | None:
    """Find a nonzero rational vector (c_0, ..., c_{r-1}) with sum_i c_i * polys[i] == 0 via exact RREF."""
    r = len(polys)
    if r == 0:
        return None
    max_len = max((len(p) for p in polys), default=0)
    if max_len == 0:
        out = [Fraction(0, 1)] * r
        out[0] = Fraction(1, 1)
        return out
    zero = Fraction(0, 1)
    mat: list[list[Fraction]] = [
        [polys[col][row] if row < len(polys[col]) else zero for col in range(r)]
        for row in range(max_len)
    ]
    pivot_cols: list[int] = []
    pivot_row = 0
    for col in range(r):
        if pivot_row >= max_len:
            break
        found = None
        for row in range(pivot_row, max_len):
            if mat[row][col] != 0:
                found = row
                break
        if found is None:
            continue
        if found != pivot_row:
            mat[pivot_row], mat[found] = mat[found], mat[pivot_row]
        piv = mat[pivot_row][col]
        if piv != 1:
            for k in range(col, r):
                if mat[pivot_row][k] != 0:
                    mat[pivot_row][k] = _qdiv(mat[pivot_row][k], piv, c)
        for row in range(max_len):
            if row != pivot_row and mat[row][col] != 0:
                factor = mat[row][col]
                for k in range(col, r):
                    if mat[pivot_row][k] != 0:
                        mat[row][k] = _qsub(mat[row][k], _qmul(factor, mat[pivot_row][k], c), c)
        pivot_cols.append(col)
        pivot_row += 1
    pivot_set = set(pivot_cols)
    free_cols = [col for col in range(r) if col not in pivot_set]
    if not free_cols:
        return None
    free = free_cols[0]
    vec = [zero] * r
    vec[free] = Fraction(1, 1)
    for row_idx, pcol in enumerate(pivot_cols):
        if mat[row_idx][free] != 0:
            vec[pcol] = -mat[row_idx][free]
    # Clear denominators to smallest integer dependence vector for compact canonical witnesses
    den_lcm = 1
    for val in vec:
        den_lcm = math.lcm(den_lcm, val.denominator)
    if den_lcm != 1:
        vec = [val * den_lcm for val in vec]
    num_gcd = 0
    for val in vec:
        num_gcd = math.gcd(num_gcd, abs(val.numerator))
    if num_gcd > 1:
        vec = [val / num_gcd for val in vec]
    return vec


# ==============================================================================
# Task Family 1: Exact Polynomial Wronskian & Truncated-Vojta Verifier + Baselines
# ==============================================================================


def _validate_vojta_instance(polys_raw: Any, counter: OpCounter) -> tuple[list[list[int]], list[list[Fraction]]]:
    require(type(polys_raw) is list and 3 <= len(polys_raw) <= MAX_TUPLE_LEN, "tuple length must be in [3, 8]")
    polys_int = [parse_int_poly(p) for p in polys_raw]
    # Check sum_i f_i == 0 over Z[t]
    total: list[int] = []
    for f in polys_int:
        total = poly_add_int(total, f, counter) if total else list(f)
    require(len(total) == 0, "polynomial tuple does not sum to zero")
    polys_q = [poly_int_to_q(f) for f in polys_int]
    return polys_int, polys_q


def verify_vojta_witness(
    polys_raw: Any, verdict: Any, witness: Any
) -> tuple[dict[str, Any], OpCounter]:
    """Independently verify a Family 1 (`vojta_wronskian`) witness from scratch."""
    counter = OpCounter()
    require(verdict in VERDICTS_BY_FAMILY[FAMILY_VOJTA], f"unknown Vojta verdict: {verdict!r}")
    require(type(witness) is dict, "witness must be a JSON object")

    polys_int, polys_q = _validate_vojta_instance(polys_raw, counter)
    r = len(polys_int) - 1

    # Helper: verify Bezout coprimality certificate sum_i b_i * f_i == [1]
    def check_bezout_coprime(raw_bezout: Any) -> None:
        require(type(raw_bezout) is list and len(raw_bezout) == r + 1, "bezout_coprime length mismatch")
        bezout = [parse_rat_poly(b) for b in raw_bezout]
        comb: list[Fraction] = []
        for b, f in zip(bezout, polys_q):
            if b and f:
                term = poly_mul_q(b, f, counter)
                comb = poly_add_q(comb, term, counter) if comb else term
        require(comb == [Fraction(1, 1)], "Bezout coprimality identity sum(b_i * f_i) == 1 failed")

    if verdict == "ON_EXCEPTIONAL_LOCUS":
        require(set(witness) == EXCEPTIONAL_WITNESS_FIELDS, "ON_EXCEPTIONAL_LOCUS witness schema mismatch")
        check_bezout_coprime(witness["bezout_coprime"])
        raw_dep = witness["dependence_vector"]
        require(type(raw_dep) is list and len(raw_dep) == r, "dependence_vector must have length r")
        dep = [parse_canonical_rational_str(x) for x in raw_dep]
        require(any(x != 0 for x in dep), "dependence_vector must be nonzero")
        lincomb: list[Fraction] = []
        for coeff, f in zip(dep, polys_q[:r]):
            if coeff != 0 and f:
                term = poly_scale_q(f, coeff, counter)
                lincomb = poly_add_q(lincomb, term, counter) if lincomb else term
        require(len(lincomb) == 0, "linear dependence identity sum_{i<r} c_i f_i == 0 failed")
        return {
            "family": FAMILY_VOJTA,
            "verdict": verdict,
            "r": r,
            "max_degree": max(poly_deg(f) for f in polys_int),
            "verified": True,
        }, counter

    # verdict == "OUTSIDE_Z"
    require(set(witness) == OUTSIDE_Z_WITNESS_FIELDS, "OUTSIDE_Z witness schema mismatch")
    for field in ("max_degree", "sum_truncated_degree", "triangle_offset"):
        require(is_strict_int(witness[field]), f"witness[{field!r}] must be strict int")

    # Every f_i must be nonzero outside V(W) (if f_i=0 for i<r then W=0; if f_r=0 then sum_{i<r} f_i = 0 => W=0)
    for f in polys_int:
        require(len(f) > 0, "zero polynomial cannot lie outside V(W)")

    check_bezout_coprime(witness["bezout_coprime"])

    # Verify certified excess-factor GCD chains for each f_i at truncation order t = r - 1
    raw_chains = witness["excess_chains"]
    require(type(raw_chains) is list and len(raw_chains) == r + 1, "excess_chains length mismatch")
    excess_polys: list[list[Fraction]] = []
    truncated_degrees: list[int] = []
    for f_q, chain in zip(polys_q, raw_chains):
        require(type(chain) is list and len(chain) <= r - 1, "invalid excess chain length")
        g_cur = poly_monic_q(f_q, counter)
        steps_done = 0
        for step in chain:
            require(poly_deg(g_cur) > 0, "excess chain continued past constant polynomial")
            require(type(step) is dict and set(step) == EXCESS_STEP_FIELDS, "excess chain step schema mismatch")
            g_next = parse_rat_poly(step["g"])
            q_poly = parse_rat_poly(step["q"])
            p_poly = parse_rat_poly(step["p"])
            u_poly = parse_rat_poly(step["u"])
            v_poly = parse_rat_poly(step["v"])
            require(len(g_next) > 0 and g_next[-1] == 1, "excess GCD factor g must be monic")
            g_deriv = poly_deriv_q(g_cur, counter)
            require(poly_mul_q(g_next, q_poly, counter) == g_cur, "excess certificate g*q == g_prev failed")
            require(poly_mul_q(g_next, p_poly, counter) == g_deriv, "excess certificate g*p == g_prev' failed")
            bez = poly_add_q(poly_mul_q(u_poly, q_poly, counter), poly_mul_q(v_poly, p_poly, counter), counter)
            require(bez == [Fraction(1, 1)], "excess certificate u*q + v*p == 1 failed")
            g_cur = g_next
            steps_done += 1
        if steps_done < r - 1:
            require(poly_deg(g_cur) == 0, "excess chain terminated early before truncation order r-1")
        excess_polys.append(g_cur)
        truncated_degrees.append(poly_deg(f_q) - poly_deg(g_cur))

    # Compute exact Wronskian W(f_0, ..., f_{r-1}) and check prod_i E_i * Q == W (multiplication only!)
    w_int = poly_wronskian_int(polys_int[:r], counter)
    require(len(w_int) > 0, "Wronskian vanishes identically; cannot certify OUTSIDE_Z")
    w_q = poly_int_to_q(w_int)

    quotient = parse_rat_poly(witness["quotient"])
    require(len(quotient) > 0, "quotient polynomial Q must be nonzero")

    excess_prod: list[Fraction] = [Fraction(1, 1)]
    for e_poly in excess_polys:
        if poly_deg(e_poly) > 0:
            excess_prod = poly_mul_q(excess_prod, e_poly, counter)

    q_check_counter = OpCounter()
    product_check = poly_mul_q(excess_prod, quotient, q_check_counter)
    counter.add_from(q_check_counter)
    require(product_check == w_q, "exact divisibility identity prod(E_i) * Q == W failed")

    # Verify exact Brownawell-Masser inequality: max_deg + r(r-1)/2 <= sum_i N^{(r-1)}(f_i)
    max_deg = max(poly_deg(f) for f in polys_int)
    sum_trunc = sum(truncated_degrees)
    tri = r * (r - 1) // 2
    require(witness["max_degree"] == max_deg, "reported max_degree mismatch")
    require(witness["sum_truncated_degree"] == sum_trunc, "reported sum_truncated_degree mismatch")
    require(witness["triangle_offset"] == tri, "reported triangle_offset mismatch")
    require(max_deg + tri <= sum_trunc, "Brownawell-Masser truncated Vojta bound failed")

    return {
        "family": FAMILY_VOJTA,
        "verdict": verdict,
        "r": r,
        "max_degree": max_deg,
        "sum_truncated_degree": sum_trunc,
        "triangle_offset": tri,
        "wronskian_degree": poly_deg(w_int),
        "quotient_check_ops": q_check_counter.total_ops,
        "verified": True,
    }, counter


def recompute_vojta_naive(polys_raw: Any) -> tuple[str, dict[str, Any], OpCounter]:
    """Leanest honest from-scratch decision+check baseline WITHOUT untrusted witness."""
    counter = OpCounter()
    polys_int, polys_q = _validate_vojta_instance(polys_raw, counter)
    r = len(polys_int) - 1

    # 1. Coprimality via plain multi-polynomial Euclidean GCD (no Bezout extraction)
    g_all = poly_gcd_list_q(polys_q, counter)
    require(poly_deg(g_all) == 0, "polynomial tuple is not coprime")

    # 2. Compute exact Wronskian W(f_0, ..., f_{r-1})
    w_int = poly_wronskian_int(polys_int[:r], counter)
    if not w_int:
        # 3a. Discover nonzero linear dependence vector via exact rational RREF
        dep = nullspace_vector_q(polys_q[:r], counter)
        require(dep is not None, "Wronskian vanished yet no linear dependence found")
        return "ON_EXCEPTIONAL_LOCUS", {
            "r": r,
            "dependence_vector": [format_rational_str(x) for x in dep],
            "division_check_ops": 0,
        }, counter

    # 3b. Compute exact E_{r-1}(f_i) via plain repeated Euclidean GCD (no extended Bezout)
    excess_polys: list[list[Fraction]] = []
    truncated_degrees: list[int] = []
    for f_q in polys_q:
        g = poly_monic_q(f_q, counter)
        for _ in range(r - 1):
            if poly_deg(g) <= 0:
                break
            g = poly_gcd_q(g, poly_deriv_q(g, counter), counter)
        excess_polys.append(g)
        truncated_degrees.append(poly_deg(f_q) - poly_deg(g))

    excess_prod: list[Fraction] = [Fraction(1, 1)]
    for e_poly in excess_polys:
        if poly_deg(e_poly) > 0:
            excess_prod = poly_mul_q(excess_prod, e_poly, counter)

    div_counter = OpCounter()
    quotient, rem = poly_divmod_q(poly_int_to_q(w_int), excess_prod, div_counter)
    counter.add_from(div_counter)
    require(len(rem) == 0 and len(quotient) > 0, "Wronskian divisibility check failed")

    max_deg = max(poly_deg(f) for f in polys_int)
    sum_trunc = sum(truncated_degrees)
    tri = r * (r - 1) // 2
    require(max_deg + tri <= sum_trunc, "Brownawell-Masser bound unexpectedly failed")

    return "OUTSIDE_Z", {
        "r": r,
        "max_degree": max_deg,
        "sum_truncated_degree": sum_trunc,
        "triangle_offset": tri,
        "wronskian_degree": poly_deg(w_int),
        "division_check_ops": div_counter.total_ops,
    }, counter


def solve_vojta_with_witness(polys_raw: Any) -> tuple[str, dict[str, Any], OpCounter]:
    """Prover / untrusted solver: computes verdict + compact verifiable algebraic witness."""
    counter = OpCounter()
    polys_int, polys_q = _validate_vojta_instance(polys_raw, counter)
    r = len(polys_int) - 1

    g_all, bezout = poly_bezout_list_q(polys_q, counter)
    require(poly_deg(g_all) == 0, "polynomial tuple is not coprime")
    bezout_fmt = [format_rat_poly(b) for b in bezout]

    # Fast path: check linear dependence over Q first via RREF (also detects W == 0 directly!)
    dep = nullspace_vector_q(polys_q[:r], counter)
    if dep is not None:
        return "ON_EXCEPTIONAL_LOCUS", {
            "bezout_coprime": bezout_fmt,
            "dependence_vector": [format_rational_str(x) for x in dep],
        }, counter

    # Non-degenerate branch: build certified excess chains + exact quotient Q
    excess_chains = []
    excess_polys: list[list[Fraction]] = []
    truncated_degrees: list[int] = []
    for f_q in polys_q:
        g_cur = poly_monic_q(f_q, counter)
        chain = []
        for _ in range(r - 1):
            if poly_deg(g_cur) <= 0:
                break
            g_deriv = poly_deriv_q(g_cur, counter)
            g_next, u_tmp, v_tmp = poly_xgcd_q(g_cur, g_deriv, counter)
            q_poly, r1 = poly_divmod_q(g_cur, g_next, counter)
            p_poly, r2 = poly_divmod_q(g_deriv, g_next, counter)
            require(not r1 and not r2, "internal excess division mismatch")
            # u_tmp * g_cur + v_tmp * g_deriv == g_next  ==>  u_tmp * q_poly + v_tmp * p_poly == 1
            chain.append({
                "g": format_rat_poly(g_next),
                "q": format_rat_poly(q_poly),
                "p": format_rat_poly(p_poly),
                "u": format_rat_poly(u_tmp),
                "v": format_rat_poly(v_tmp),
            })
            g_cur = g_next
        excess_chains.append(chain)
        excess_polys.append(g_cur)
        truncated_degrees.append(poly_deg(f_q) - poly_deg(g_cur))

    w_int = poly_wronskian_int(polys_int[:r], counter)
    require(len(w_int) > 0, "independent tuple unexpectedly had vanishing Wronskian")

    excess_prod: list[Fraction] = [Fraction(1, 1)]
    for e_poly in excess_polys:
        if poly_deg(e_poly) > 0:
            excess_prod = poly_mul_q(excess_prod, e_poly, counter)
    quotient, rem = poly_divmod_q(poly_int_to_q(w_int), excess_prod, counter)
    require(len(rem) == 0 and len(quotient) > 0, "Wronskian divisibility unexpectedly failed")

    max_deg = max(poly_deg(f) for f in polys_int)
    sum_trunc = sum(truncated_degrees)
    tri = r * (r - 1) // 2
    return "OUTSIDE_Z", {
        "bezout_coprime": bezout_fmt,
        "excess_chains": excess_chains,
        "quotient": format_rat_poly(quotient),
        "max_degree": max_deg,
        "sum_truncated_degree": sum_trunc,
        "triangle_offset": tri,
    }, counter


# ==============================================================================
# Task Family 2: Exact 2x2x2 Cayley Hyperdeterminant & Rank-2 Slice-Pencil
# ==============================================================================


def cayley_hyperdet(tensor: list[int], c: OpCounter) -> int:
    """Exact degree-4 Cayley hyperdeterminant Det(T) over Z (convention: Det(GHZ) = +1)."""
    a000, a001, a010, a011, a100, a101, a110, a111 = tensor
    p0 = _imul(a000, a111, c)
    p1 = _imul(a001, a110, c)
    p2 = _imul(a010, a101, c)
    p3 = _imul(a011, a100, c)

    sq_sum = _iadd(
        _iadd(_imul(p0, p0, c), _imul(p1, p1, c), c),
        _iadd(_imul(p2, p2, c), _imul(p3, p3, c), c),
        c,
    )
    cross = _iadd(
        _iadd(_imul(p0, p1, c), _imul(p0, p2, c), c),
        _iadd(
            _iadd(_imul(p0, p3, c), _imul(p1, p2, c), c),
            _iadd(_imul(p1, p3, c), _imul(p2, p3, c), c),
            c,
        ),
        c,
    )
    four_term = _iadd(
        _imul(_imul(a000, a011, c), _imul(a101, a110, c), c),
        _imul(_imul(a001, a010, c), _imul(a100, a111, c), c),
        c,
    )
    return _iadd(_isub(sq_sum, _imul(2, cross, c), c), _imul(4, four_term, c), c)


def flattening_rows(tensor: list[int], mode: str) -> tuple[list[int], list[int]]:
    a000, a001, a010, a011, a100, a101, a110, a111 = tensor
    if mode == "u":
        return [a000, a001, a010, a011], [a100, a101, a110, a111]
    if mode == "v":
        return [a000, a001, a100, a101], [a010, a011, a110, a111]
    if mode == "w":
        return [a000, a010, a100, a110], [a001, a011, a101, a111]
    raise VerificationError(f"unknown flattening mode: {mode!r}")


def eval_flattening_minor(tensor: list[int], mode: str, col_pair: tuple[int, int], c: OpCounter) -> int:
    c1, c2 = col_pair
    r0, r1 = flattening_rows(tensor, mode)
    return _isub(_imul(r0[c1], r1[c2], c), _imul(r0[c2], r1[c1], c), c)


def _parse_minor_pair(raw: Any, label: str) -> tuple[int, int]:
    require(type(raw) is list and len(raw) == 2, f"{label} must be a 2-element list")
    c1, c2 = raw
    require(is_strict_int(c1) and is_strict_int(c2), f"{label} column indices must be strict ints")
    require(0 <= c1 < c2 < 4, f"{label} column indices must satisfy 0 <= c1 < c2 < 4")
    return c1, c2


def _parse_vec2_q(raw: Any, label: str) -> tuple[Fraction, Fraction]:
    require(type(raw) is list and len(raw) == 2, f"{label} must be a length-2 rational vector")
    return parse_canonical_rational_str(raw[0]), parse_canonical_rational_str(raw[1])


def reconstruct_rank2_q(
    u1: tuple[Fraction, Fraction],
    v1: tuple[Fraction, Fraction],
    w1: tuple[Fraction, Fraction],
    u2: tuple[Fraction, Fraction],
    v2: tuple[Fraction, Fraction],
    w2: tuple[Fraction, Fraction],
    c: OpCounter,
) -> list[Fraction]:
    # Share u_m[i] * v_m[j] intermediates: 4 + 8 = 12 rational muls per rank-1 term + 8 adds
    uv1 = [
        _qmul(u1[0], v1[0], c),
        _qmul(u1[0], v1[1], c),
        _qmul(u1[1], v1[0], c),
        _qmul(u1[1], v1[1], c),
    ]
    uv2 = [
        _qmul(u2[0], v2[0], c),
        _qmul(u2[0], v2[1], c),
        _qmul(u2[1], v2[0], c),
        _qmul(u2[1], v2[1], c),
    ]
    out: list[Fraction] = []
    for idx in range(4):
        out.append(_qadd(_qmul(uv1[idx], w1[0], c), _qmul(uv2[idx], w2[0], c), c))
        out.append(_qadd(_qmul(uv1[idx], w1[1], c), _qmul(uv2[idx], w2[1], c), c))
    return out


def verify_tensor_witness(
    tensor_raw: Any, verdict: Any, witness: Any
) -> tuple[dict[str, Any], OpCounter]:
    """Independently verify a Family 2 (`cayley_tensor`) witness from scratch."""
    counter = OpCounter()
    require(verdict in VERDICTS_BY_FAMILY[FAMILY_TENSOR], f"unknown tensor verdict: {verdict!r}")
    require(type(witness) is dict, "witness must be a JSON object")
    tensor = parse_tensor(tensor_raw)

    if verdict == "RANK2_OVER_Q":
        require(set(witness) == RANK2_WITNESS_FIELDS, "RANK2_OVER_Q witness schema mismatch")
        u1 = _parse_vec2_q(witness["u1"], "u1")
        v1 = _parse_vec2_q(witness["v1"], "v1")
        w1 = _parse_vec2_q(witness["w1"], "w1")
        u2 = _parse_vec2_q(witness["u2"], "u2")
        v2 = _parse_vec2_q(witness["v2"], "v2")
        w2 = _parse_vec2_q(witness["w2"], "w2")
        claimed_det = parse_canonical_int_str(witness["hyperdet"])
        claimed_prod = parse_canonical_rational_str(witness["det_product"])

        recon = reconstruct_rank2_q(u1, v1, w1, u2, v2, w2, counter)
        for idx, (got, want) in enumerate(zip(recon, tensor)):
            require(got == Fraction(want, 1), f"rank-2 reconstruction mismatch at entry {idx}")

        du = _qsub(_qmul(u1[0], u2[1], counter), _qmul(u1[1], u2[0], counter), counter)
        dv = _qsub(_qmul(v1[0], v2[1], counter), _qmul(v1[1], v2[0], counter), counter)
        dw = _qsub(_qmul(w1[0], w2[1], counter), _qmul(w1[1], w2[0], counter), counter)
        det_prod = _qmul(_qmul(du, dv, counter), dw, counter)
        require(det_prod == claimed_prod, "claimed det_product mismatch")
        det_prod_sq = _qmul(det_prod, det_prod, counter)

        det_t = cayley_hyperdet(tensor, counter)
        require(det_t == claimed_det, "claimed hyperdet mismatch")
        require(det_prod_sq == Fraction(det_t, 1), "Cayley identity det(u)^2*det(v)^2*det(w)^2 == Det(T) failed")

        return {
            "family": FAMILY_TENSOR,
            "verdict": verdict,
            "hyperdet": format_int_str(det_t),
            "verified": True,
        }, counter

    # verdict == "OBSTRUCTED_OVER_Q"
    kind = witness.get("obstruction_kind")
    require(type(kind) is str, "obstruction_kind must be a string")
    det_t = cayley_hyperdet(tensor, counter)

    if kind == "NEGATIVE_HYPERDET":
        require(set(witness) == OBSTRUCTED_NEG_FIELDS, "NEGATIVE_HYPERDET schema mismatch")
        claimed_det = parse_canonical_int_str(witness["hyperdet"])
        require(det_t == claimed_det, "claimed hyperdet mismatch")
        require(det_t < 0, "NEGATIVE_HYPERDET requires Det(T) < 0")
    elif kind == "NONSQUARE_POSITIVE_HYPERDET":
        require(set(witness) == OBSTRUCTED_NONSQ_FIELDS, "NONSQUARE_POSITIVE_HYPERDET schema mismatch")
        claimed_det = parse_canonical_int_str(witness["hyperdet"])
        bracket_s = parse_canonical_int_str(witness["bracket_s"])
        require(det_t == claimed_det, "claimed hyperdet mismatch")
        require(bracket_s >= 0, "non-square bracket s must be nonnegative")
        s_sq = _imul(bracket_s, bracket_s, counter)
        s_plus1 = _iadd(bracket_s, 1, counter)
        s1_sq = _imul(s_plus1, s_plus1, counter)
        require(s_sq < det_t < s1_sq, "non-square bracket s^2 < Det(T) < (s+1)^2 failed")
    elif kind == "ON_VDET_RANK3_FLATTENINGS":
        require(set(witness) == OBSTRUCTED_VDET_FIELDS, "ON_VDET_RANK3_FLATTENINGS schema mismatch")
        claimed_det = parse_canonical_int_str(witness["hyperdet"])
        require(det_t == 0 and claimed_det == 0, "ON_VDET_RANK3_FLATTENINGS requires Det(T) == 0")
        mu = _parse_minor_pair(witness["minor_u"], "minor_u")
        mv = _parse_minor_pair(witness["minor_v"], "minor_v")
        mw = _parse_minor_pair(witness["minor_w"], "minor_w")
        require(eval_flattening_minor(tensor, "u", mu, counter) != 0, "cited mode-1 minor vanishes")
        require(eval_flattening_minor(tensor, "v", mv, counter) != 0, "cited mode-2 minor vanishes")
        require(eval_flattening_minor(tensor, "w", mw, counter) != 0, "cited mode-3 minor vanishes")
    else:
        raise VerificationError(f"unknown obstruction_kind: {kind!r}")

    return {
        "family": FAMILY_TENSOR,
        "verdict": verdict,
        "obstruction_kind": kind,
        "hyperdet": format_int_str(det_t),
        "verified": True,
    }, counter


def _factor_rank1_mat_q(
    mat: list[list[Fraction]], c: OpCounter
) -> tuple[tuple[Fraction, Fraction], tuple[Fraction, Fraction]]:
    for r_idx in range(2):
        for c_idx in range(2):
            piv = mat[r_idx][c_idx]
            if piv != 0:
                v = (mat[0][c_idx], mat[1][c_idx])
                w = (_qdiv(mat[r_idx][0], piv, c), _qdiv(mat[r_idx][1], piv, c))
                return v, w
    raise VerificationError("unexpected zero singular slice for Det(T) != 0")


def _decompose_degenerate_rank2_q(
    tensor: list[int], degenerate_mode: str, c: OpCounter
) -> tuple[
    tuple[Fraction, Fraction],
    tuple[Fraction, Fraction],
    tuple[Fraction, Fraction],
    tuple[Fraction, Fraction],
    tuple[Fraction, Fraction],
    tuple[Fraction, Fraction],
]:
    """Exact rank-<=2 factorization when Det(T) == 0 and one mode flattening has rank <= 1."""
    r0_i, r1_i = flattening_rows(tensor, degenerate_mode)
    r0 = [Fraction(x, 1) for x in r0_i]
    r1 = [Fraction(x, 1) for x in r1_i]
    zero = Fraction(0, 1)
    one = Fraction(1, 1)
    if all(x == 0 for x in r0) and all(x == 0 for x in r1):
        z2 = (zero, zero)
        return z2, z2, z2, z2, z2, z2
    if any(x != 0 for x in r0):
        idx = next(i for i, x in enumerate(r0) if x != 0)
        ratio = _qdiv(r1[idx], r0[idx], c)
        axis = (one, ratio)
        mat_vals = r0  # 2x2 matrix [m00, m01, m10, m11]
    else:
        axis = (zero, one)
        mat_vals = r1
    # Decompose 2x2 matrix mat_vals = e0 ⊗ [m00, m01] + e1 ⊗ [m10, m11]
    e0 = (one, zero)
    e1 = (zero, one)
    row_a = (mat_vals[0], mat_vals[1])
    row_b = (mat_vals[2], mat_vals[3])
    if degenerate_mode == "u":
        return axis, e0, row_a, axis, e1, row_b
    if degenerate_mode == "v":
        # v flattening rows are [a000, a001, a100, a101] -> u x w matrix
        return e0, axis, row_a, e1, axis, row_b
    # w flattening rows are [a000, a010, a100, a110] -> u x v matrix
    return e0, row_a, axis, e1, row_b, axis


def solve_tensor_from_scratch(tensor_raw: Any) -> tuple[str, dict[str, Any], OpCounter]:
    """Full exact from-scratch tensor classification + witness discovery (metered)."""
    counter = OpCounter()
    tensor = parse_tensor(tensor_raw)
    det_t = cayley_hyperdet(tensor, counter)

    if det_t < 0:
        return "OBSTRUCTED_OVER_Q", {
            "obstruction_kind": "NEGATIVE_HYPERDET",
            "hyperdet": format_int_str(det_t),
        }, counter

    if det_t == 0:
        minors: dict[str, tuple[int, int] | None] = {}
        pairs = ((0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3))
        for mode in ("u", "v", "w"):
            found_pair = None
            for pair in pairs:
                if eval_flattening_minor(tensor, mode, pair, counter) != 0:
                    found_pair = pair
                    break
            minors[mode] = found_pair
            if found_pair is None:
                # Mode has rank <= 1 -> degenerate rank <= 2 over Q!
                u1, v1, w1, u2, v2, w2 = _decompose_degenerate_rank2_q(tensor, mode, counter)
                return "RANK2_OVER_Q", {
                    "u1": [format_rational_str(x) for x in u1],
                    "v1": [format_rational_str(x) for x in v1],
                    "w1": [format_rational_str(x) for x in w1],
                    "u2": [format_rational_str(x) for x in u2],
                    "v2": [format_rational_str(x) for x in v2],
                    "w2": [format_rational_str(x) for x in w2],
                    "hyperdet": "0",
                    "det_product": "0",
                }, counter
        return "OBSTRUCTED_OVER_Q", {
            "obstruction_kind": "ON_VDET_RANK3_FLATTENINGS",
            "hyperdet": "0",
            "minor_u": list(minors["u"]),  # type: ignore[arg-type]
            "minor_v": list(minors["v"]),  # type: ignore[arg-type]
            "minor_w": list(minors["w"]),  # type: ignore[arg-type]
        }, counter

    # det_t > 0: compute exact integer square root via metered Newton isqrt
    s = metered_isqrt(det_t, counter)
    if _imul(s, s, counter) != det_t:
        return "OBSTRUCTED_OVER_Q", {
            "obstruction_kind": "NONSQUARE_POSITIVE_HYPERDET",
            "hyperdet": format_int_str(det_t),
            "bracket_s": format_int_str(s),
        }, counter

    # det_t == s^2 > 0: exact rational 2x2 slice-pencil decomposition
    tq = [Fraction(x, 1) for x in tensor]
    a000, a001, a010, a011, a100, a101, a110, a111 = tq
    alpha = _qsub(_qmul(a000, a011, counter), _qmul(a001, a010, counter), counter)
    beta = _qsub(
        _qadd(_qmul(a000, a111, counter), _qmul(a100, a011, counter), counter),
        _qadd(_qmul(a001, a110, counter), _qmul(a101, a010, counter), counter),
        counter,
    )
    gamma = _qsub(_qmul(a100, a111, counter), _qmul(a101, a110, counter), counter)

    zero = Fraction(0, 1)
    one = Fraction(1, 1)
    sq = Fraction(s, 1)
    if alpha != 0:
        two_a = _qmul(Fraction(2, 1), alpha, counter)
        p1 = (_qdiv(_qadd(-beta, sq, counter), two_a, counter), one)
        p2 = (_qdiv(_qsub(-beta, sq, counter), two_a, counter), one)
    elif gamma != 0:
        p1 = (one, zero)
        p2 = (-gamma, beta)
    else:
        p1 = (one, zero)
        p2 = (zero, one)

    def slice_mat(p: tuple[Fraction, Fraction]) -> list[list[Fraction]]:
        return [
            [
                _qadd(_qmul(p[0], a000, counter), _qmul(p[1], a100, counter), counter),
                _qadd(_qmul(p[0], a001, counter), _qmul(p[1], a101, counter), counter),
            ],
            [
                _qadd(_qmul(p[0], a010, counter), _qmul(p[1], a110, counter), counter),
                _qadd(_qmul(p[0], a011, counter), _qmul(p[1], a111, counter), counter),
            ],
        ]

    v1, w1 = _factor_rank1_mat_q(slice_mat(p1), counter)
    v2, w2 = _factor_rank1_mat_q(slice_mat(p2), counter)

    det_p = _qsub(_qmul(p1[0], p2[1], counter), _qmul(p1[1], p2[0], counter), counter)
    u1 = (_qdiv(p2[1], det_p, counter), _qdiv(-p2[0], det_p, counter))
    u2 = (_qdiv(-p1[1], det_p, counter), _qdiv(p1[0], det_p, counter))

    # Compute exact det_product for witness + sanity check
    du = _qsub(_qmul(u1[0], u2[1], counter), _qmul(u1[1], u2[0], counter), counter)
    dv = _qsub(_qmul(v1[0], v2[1], counter), _qmul(v1[1], v2[0], counter), counter)
    dw = _qsub(_qmul(w1[0], w2[1], counter), _qmul(w1[1], w2[0], counter), counter)
    det_prod = _qmul(_qmul(du, dv, counter), dw, counter)
    require(_qmul(det_prod, det_prod, counter) == Fraction(det_t, 1), "internal Cayley identity mismatch")

    return "RANK2_OVER_Q", {
        "u1": [format_rational_str(x) for x in u1],
        "v1": [format_rational_str(x) for x in v1],
        "w1": [format_rational_str(x) for x in w1],
        "u2": [format_rational_str(x) for x in u2],
        "v2": [format_rational_str(x) for x in v2],
        "w2": [format_rational_str(x) for x in w2],
        "hyperdet": format_int_str(det_t),
        "det_product": format_rational_str(det_prod),
    }, counter


# ==============================================================================
# Unified Family Dispatch
# ==============================================================================


def verify_instance_witness(
    family: str, instance: dict[str, Any], verdict: Any, witness: Any
) -> tuple[dict[str, Any], OpCounter]:
    require(type(instance) is dict, "instance must be a dict")
    if family == FAMILY_VOJTA:
        require(set(instance) == {"polys"}, "vojta instance schema mismatch")
        return verify_vojta_witness(instance["polys"], verdict, witness)
    if family == FAMILY_TENSOR:
        require(set(instance) == {"tensor"}, "tensor instance schema mismatch")
        return verify_tensor_witness(instance["tensor"], verdict, witness)
    raise VerificationError(f"unknown task family: {family!r}")


def recompute_instance_naive(
    family: str, instance: dict[str, Any]
) -> tuple[str, dict[str, Any], OpCounter]:
    require(type(instance) is dict, "instance must be a dict")
    if family == FAMILY_VOJTA:
        require(set(instance) == {"polys"}, "vojta instance schema mismatch")
        return recompute_vojta_naive(instance["polys"])
    if family == FAMILY_TENSOR:
        require(set(instance) == {"tensor"}, "tensor instance schema mismatch")
        return solve_tensor_from_scratch(instance["tensor"])
    raise VerificationError(f"unknown task family: {family!r}")


def solve_instance_with_witness(
    family: str, instance: dict[str, Any]
) -> tuple[str, dict[str, Any], OpCounter]:
    require(type(instance) is dict, "instance must be a dict")
    if family == FAMILY_VOJTA:
        require(set(instance) == {"polys"}, "vojta instance schema mismatch")
        return solve_vojta_with_witness(instance["polys"])
    if family == FAMILY_TENSOR:
        require(set(instance) == {"tensor"}, "tensor instance schema mismatch")
        return solve_tensor_from_scratch(instance["tensor"])
    raise VerificationError(f"unknown task family: {family!r}")
