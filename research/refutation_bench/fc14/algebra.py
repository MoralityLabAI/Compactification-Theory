"""Exact arbitrary-precision algebraic arithmetic for FC-14.

Pure Python 3.12 standard library only (int and fractions.Fraction; zero floats).
Covers:
  1. Exact polynomials over Q[t] (arithmetic, gcd, derivatives, truncated
     multiplicity N^{(t)}, excess factors E_t, fraction-free Bareiss Wronskians,
     Chebyshev extremal triples, and general-r Brownawell-Masser extremal tuples).
  2. Exact polynomials over F_p[t] (arithmetic, derivatives, exact root
     multiplicity via p-th root extraction, Wronskians, Frobenius escape families).
  3. Exact 2x2x2 tensors over Q (Cayley degree-4 hyperdeterminant, GL_2^3 action,
     flattening ranks, slice-pencil rank-2 decomposition, border-rank-2 tangent
     families).
  4. Exact binary cubic forms over Q (discriminant Delta, Hessian, GL_2 action,
     Sylvester rational Waring rank-2 decomposition, border-rank-2 cubic curve).
"""
from __future__ import annotations

from fractions import Fraction
import math
from typing import Iterable, Sequence

PolyQ = tuple[Fraction, ...]
PolyFp = tuple[int, ...]
Tensor222Q = tuple[Fraction, Fraction, Fraction, Fraction, Fraction, Fraction, Fraction, Fraction]
CubicQ = tuple[Fraction, Fraction, Fraction, Fraction]

Q0 = Fraction(0, 1)
Q1 = Fraction(1, 1)


def is_strict_int(x: object) -> bool:
    """True iff x is an exact int and NOT a bool."""
    return type(x) is int


def is_strict_fraction_or_int(x: object) -> bool:
    """True iff x is an exact int (not bool) or Fraction."""
    return type(x) is int or isinstance(x, Fraction)


def to_fraction(x: int | Fraction | str) -> Fraction:
    """Parse an exact rational strictly (rejecting bool and float)."""
    if type(x) is bool:
        raise TypeError("bool is not a valid exact rational")
    if isinstance(x, float):
        raise TypeError("float is forbidden in exact arithmetic")
    if isinstance(x, Fraction):
        return x
    if type(x) is int:
        return Fraction(x, 1)
    if isinstance(x, str):
        if "." in x or "e" in x or "E" in x:
            raise TypeError(f"Decimal/float string forbidden: {x!r}")
        return Fraction(x)
    raise TypeError(f"Unsupported rational type: {type(x).__name__}")


def frac_str(q: Fraction) -> str:
    return str(q.numerator) if q.denominator == 1 else f"{q.numerator}/{q.denominator}"


def frac_height(q: Fraction) -> int:
    return max(abs(q.numerator), q.denominator)


def isqrt_exact(n: int) -> int | None:
    """Return exact integer square root if n >= 0 is a perfect square, else None."""
    if not is_strict_int(n) or n < 0:
        return None
    r = math.isqrt(n)
    return r if r * r == n else None


def frac_sqrt_exact(q: Fraction) -> Fraction | None:
    """Return exact rational square root if q >= 0 is a rational square, else None."""
    if q < 0:
        return None
    sn = isqrt_exact(q.numerator)
    sd = isqrt_exact(q.denominator)
    if sn is None or sd is None:
        return None
    return Fraction(sn, sd)


# ============================================================================
# 1. Exact Polynomials over Q[t]
# ============================================================================

def p_trim(coeffs: Iterable[Fraction]) -> PolyQ:
    out = list(coeffs)
    while out and out[-1] == 0:
        out.pop()
    return tuple(out)


def p_zero() -> PolyQ:
    return ()


def p_const(c: int | Fraction) -> PolyQ:
    q = to_fraction(c)
    return () if q == 0 else (q,)


def p_from_ints(coeffs: Sequence[int]) -> PolyQ:
    return p_trim(to_fraction(c) for c in coeffs)


def p_from_strs(coeffs: Sequence[str | int]) -> PolyQ:
    return p_trim(to_fraction(c) for c in coeffs)


def p_to_strs(p: PolyQ) -> list[str]:
    return [frac_str(c) for c in p]


def p_is_zero(p: PolyQ) -> bool:
    return len(p) == 0


def p_deg(p: PolyQ) -> int:
    return len(p) - 1


def p_lead(p: PolyQ) -> Fraction:
    return p[-1] if p else Q0


def p_monic(p: PolyQ) -> PolyQ:
    if not p:
        return ()
    lc = p[-1]
    return tuple(c / lc for c in p)


def p_add(a: PolyQ, b: PolyQ) -> PolyQ:
    n = max(len(a), len(b))
    out = []
    for i in range(n):
        ca = a[i] if i < len(a) else Q0
        cb = b[i] if i < len(b) else Q0
        out.append(ca + cb)
    return p_trim(out)


def p_sub(a: PolyQ, b: PolyQ) -> PolyQ:
    n = max(len(a), len(b))
    out = []
    for i in range(n):
        ca = a[i] if i < len(a) else Q0
        cb = b[i] if i < len(b) else Q0
        out.append(ca - cb)
    return p_trim(out)


def p_neg(a: PolyQ) -> PolyQ:
    return tuple(-c for c in a)


def p_scale(a: PolyQ, s: int | Fraction) -> PolyQ:
    q = to_fraction(s)
    if q == 0 or not a:
        return ()
    return tuple(c * q for c in a)


def p_mul(a: PolyQ, b: PolyQ) -> PolyQ:
    if not a or not b:
        return ()
    out = [Q0] * (len(a) + len(b) - 1)
    for i, ca in enumerate(a):
        if ca == 0:
            continue
        for j, cb in enumerate(b):
            if cb == 0:
                continue
            out[i + j] += ca * cb
    return p_trim(out)


def p_pow(a: PolyQ, e: int) -> PolyQ:
    if not is_strict_int(e) or e < 0:
        raise ValueError("Exponent must be a non-negative integer")
    res = p_const(1)
    base = a
    k = e
    while k > 0:
        if k & 1:
            res = p_mul(res, base)
        k >>= 1
        if k > 0:
            base = p_mul(base, base)
    return res


def p_divmod(a: PolyQ, b: PolyQ) -> tuple[PolyQ, PolyQ]:
    if not b:
        raise ZeroDivisionError("Polynomial division by zero")
    rem = list(a)
    db = len(b) - 1
    lcb = b[-1]
    if len(rem) - 1 < db:
        return (), tuple(rem)
    quot = [Q0] * (len(rem) - db)
    while rem and len(rem) - 1 >= db:
        shift = len(rem) - 1 - db
        factor = rem[-1] / lcb
        quot[shift] = factor
        for i in range(db + 1):
            rem[shift + i] -= factor * b[i]
        while rem and rem[-1] == 0:
            rem.pop()
    return p_trim(quot), tuple(rem)


def p_gcd(a: PolyQ, b: PolyQ) -> PolyQ:
    x = p_monic(a)
    y = p_monic(b)
    while y:
        _, r = p_divmod(x, y)
        x = y
        y = p_monic(r)
    return x


def p_gcd_list(polys: Sequence[PolyQ]) -> PolyQ:
    g: PolyQ = ()
    for p in polys:
        g = p_gcd(g, p)
        if p_deg(g) == 0:
            return g
    return g


def p_deriv(a: PolyQ) -> PolyQ:
    if len(a) <= 1:
        return ()
    return p_trim(a[i] * i for i in range(1, len(a)))


def p_eval(a: PolyQ, x: int | Fraction) -> Fraction:
    xv = to_fraction(x)
    acc = Q0
    for c in reversed(a):
        acc = acc * xv + c
    return acc


def poly_excess_factor(f: PolyQ, t: int) -> PolyQ:
    """Excess polynomial E_t(f) whose roots have multiplicity max(0, m_alpha(f) - t)."""
    if p_is_zero(f):
        raise ValueError("Excess factor undefined for zero polynomial")
    g = p_monic(f)
    for _ in range(t):
        if p_deg(g) <= 0:
            break
        g = p_gcd(g, p_deriv(g))
    return g


def poly_truncated_deg(f: PolyQ, t: int) -> int:
    """Exact truncated counting function N^{(t)}(f) = sum_alpha min(m_alpha(f), t)."""
    if p_is_zero(f):
        raise ValueError("Truncated degree undefined for zero polynomial")
    return p_deg(f) - p_deg(poly_excess_factor(f, t))


# ---- Exact Integer-Polynomial Helpers for Fast Fraction-Free Bareiss Wronskian ----

PolyZ = tuple[int, ...]


def _pz_trim(cs: list[int]) -> PolyZ:
    while cs and cs[-1] == 0:
        cs.pop()
    return tuple(cs)


def _pz_sub(a: PolyZ, b: PolyZ) -> PolyZ:
    n = max(len(a), len(b))
    out = [(a[i] if i < len(a) else 0) - (b[i] if i < len(b) else 0) for i in range(n)]
    return _pz_trim(out)


def _pz_mul(a: PolyZ, b: PolyZ) -> PolyZ:
    if not a or not b:
        return ()
    out = [0] * (len(a) + len(b) - 1)
    for i, ca in enumerate(a):
        if ca == 0:
            continue
        for j, cb in enumerate(b):
            if cb == 0:
                continue
            out[i + j] += ca * cb
    return _pz_trim(out)


def _pz_div_exact(a: PolyZ, b: PolyZ) -> PolyZ:
    """Exact polynomial division in Z[t] when b | a."""
    if not b:
        raise ZeroDivisionError("Zero pivot in Bareiss")
    if not a:
        return ()
    rem = list(a)
    db = len(b) - 1
    lcb = b[-1]
    if len(rem) - 1 < db:
        raise ValueError("Non-exact division in Bareiss")
    quot = [0] * (len(rem) - db)
    while rem and len(rem) - 1 >= db:
        shift = len(rem) - 1 - db
        q_coeff, r_coeff = divmod(rem[-1], lcb)
        if r_coeff != 0:
            raise ValueError("Non-exact integer coefficient in Bareiss division")
        quot[shift] = q_coeff
        for i in range(db + 1):
            rem[shift + i] -= q_coeff * b[i]
        while rem and rem[-1] == 0:
            rem.pop()
    if rem:
        raise ValueError("Non-zero remainder in exact Bareiss division")
    return _pz_trim(quot)


def _polyq_to_polyz_row(row: Sequence[PolyQ]) -> tuple[list[PolyZ], int]:
    lcm_d = 1
    for p in row:
        for c in p:
            lcm_d = math.lcm(lcm_d, c.denominator)
    zrow: list[PolyZ] = []
    for p in row:
        zrow.append(_pz_trim([c.numerator * (lcm_d // c.denominator) for c in p]))
    return zrow, lcm_d


def poly_det_bareiss(mat: Sequence[Sequence[PolyQ]]) -> PolyQ:
    """Exact n x n determinant over Q[t] via fraction-free Bareiss elimination in Z[t]."""
    n = len(mat)
    if n == 0:
        return p_const(1)
    if n == 1:
        return mat[0][0]
    if n == 2:
        return p_sub(p_mul(mat[0][0], mat[1][1]), p_mul(mat[0][1], mat[1][0]))

    scale_denom = 1
    M: list[list[PolyZ]] = []
    for row in mat:
        zrow, d = _polyq_to_polyz_row(row)
        M.append(zrow)
        scale_denom *= d

    sign = 1
    prev_pivot: PolyZ = (1,)
    for k in range(n - 1):
        # Find nonzero pivot in column k at or below row k
        piv = -1
        for r in range(k, n):
            if M[r][k]:
                piv = r
                break
        if piv == -1:
            return ()
        if piv != k:
            M[k], M[piv] = M[piv], M[k]
            sign = -sign
        pk = M[k][k]
        for i in range(k + 1, n):
            for j in range(k + 1, n):
                num = _pz_sub(_pz_mul(pk, M[i][j]), _pz_mul(M[i][k], M[k][j]))
                M[i][j] = _pz_div_exact(num, prev_pivot) if k > 0 else num
            M[i][k] = ()
        prev_pivot = pk

    det_z = M[n - 1][n - 1]
    if not det_z:
        return ()
    return p_trim(Fraction(sign * c, scale_denom) for c in det_z)


def poly_det_cofactor(mat: Sequence[Sequence[PolyQ]]) -> PolyQ:
    """Reference cofactor determinant over Q[t] (for cross-verification tests)."""
    n = len(mat)
    if n == 0:
        return p_const(1)
    if n == 1:
        return mat[0][0]
    if n == 2:
        return p_sub(p_mul(mat[0][0], mat[1][1]), p_mul(mat[0][1], mat[1][0]))
    acc: PolyQ = ()
    for col in range(n):
        if p_is_zero(mat[0][col]):
            continue
        sub = [[mat[r][c] for c in range(n) if c != col] for r in range(1, n)]
        term = p_mul(mat[0][col], poly_det_cofactor(sub))
        acc = p_add(acc, term) if col % 2 == 0 else p_sub(acc, term)
    return acc


def wronskian(polys: Sequence[PolyQ]) -> PolyQ:
    """Exact r x r Wronskian determinant W(f_0, ..., f_{r-1}) over Q[t]."""
    r = len(polys)
    mat: list[list[PolyQ]] = [[() for _ in range(r)] for _ in range(r)]
    for i in range(r):
        cur = polys[i]
        for j in range(r):
            mat[i][j] = cur
            if j + 1 < r:
                cur = p_deriv(cur)
    return poly_det_bareiss(mat)


def chebyshev_triple(d: int) -> list[PolyQ]:
    """Sharp Mason-Stothers Chebyshev extremal triple T_d(t)^2 - (t^2-1) U_{d-1}(t)^2 = 1.

    For every d >= 1: deg(a)=deg(b)=2d, deg(c)=0, N^{(1)}(abc)=2d+1 => exact equality!
    """
    if not is_strict_int(d) or d < 1:
        raise ValueError("Chebyshev degree d must be >= 1")
    t_poly = p_from_ints([0, 1])
    two_t = p_from_ints([0, 2])
    t_prev = p_from_ints([1])
    t_cur = t_poly
    u_prev = p_from_ints([1])
    u_cur = two_t
    for _ in range(2, d + 1):
        t_next = p_sub(p_mul(two_t, t_cur), t_prev)
        t_prev, t_cur = t_cur, t_next
        u_next = p_sub(p_mul(two_t, u_cur), u_prev)
        u_prev, u_cur = u_cur, u_next
    a = p_mul(t_cur, t_cur)
    b = p_neg(p_mul(p_from_ints([-1, 0, 1]), p_mul(u_prev, u_prev)))
    c = p_from_ints([-1])
    return [a, b, c]


def bm_extremal_tuple(r: int, d: int, shift: int = 0) -> list[PolyQ]:
    """Exact Brownawell-Masser extremal (r+1)-tuple attaining max_deg + C(r,2) == sum N^{(r-1)}.

    Constructs f_i = (t - shift)^i for i = 0..r-2, f_{r-1} = c*(t - shift)^d,
    and f_r = -(sum_{i=0}^{r-1} f_i) with smallest integer c >= 1 making f_r squarefree.
    Works for EVERY r >= 2 and EVERY d >= r - 1!
    """
    if not is_strict_int(r) or r < 2:
        raise ValueError("Rank r must be >= 2")
    if not is_strict_int(d) or d < r - 1:
        raise ValueError("Degree d must be >= r - 1")
    lin = p_from_ints([-shift, 1])
    base = [p_pow(lin, i) for i in range(r - 1)]
    base_sum = p_zero()
    for p in base:
        base_sum = p_add(base_sum, p)
    lin_d = p_pow(lin, d)
    for c in range(1, 50):
        f_last = p_scale(lin_d, c)
        f_r = p_neg(p_add(base_sum, f_last))
        if p_deg(p_gcd(f_r, p_deriv(f_r))) == 0:
            return base + [f_last, f_r]
    raise RuntimeError(f"Could not find squarefree BM extremal tuple for r={r}, d={d}")


# ============================================================================
# 2. Exact Polynomials over F_p[t] (Characteristic-p Negative Control)
# ============================================================================

def fp_trim(coeffs: Iterable[int], p: int) -> PolyFp:
    out = [int(c) % p for c in coeffs]
    while out and out[-1] == 0:
        out.pop()
    return tuple(out)


def fp_deg(a: PolyFp) -> int:
    return len(a) - 1


def fp_add(a: PolyFp, b: PolyFp, p: int) -> PolyFp:
    n = max(len(a), len(b))
    return fp_trim(((a[i] if i < len(a) else 0) + (b[i] if i < len(b) else 0) for i in range(n)), p)


def fp_sub(a: PolyFp, b: PolyFp, p: int) -> PolyFp:
    n = max(len(a), len(b))
    return fp_trim(((a[i] if i < len(a) else 0) - (b[i] if i < len(b) else 0) for i in range(n)), p)


def fp_neg(a: PolyFp, p: int) -> PolyFp:
    return fp_trim((-c for c in a), p)


def fp_mul(a: PolyFp, b: PolyFp, p: int) -> PolyFp:
    if not a or not b:
        return ()
    out = [0] * (len(a) + len(b) - 1)
    for i, ca in enumerate(a):
        if ca == 0:
            continue
        for j, cb in enumerate(b):
            if cb == 0:
                continue
            out[i + j] = (out[i + j] + ca * cb) % p
    return fp_trim(out, p)


def fp_pow(a: PolyFp, e: int, p: int) -> PolyFp:
    res: PolyFp = (1,)
    base = fp_trim(a, p)
    k = e
    while k > 0:
        if k & 1:
            res = fp_mul(res, base, p)
        k >>= 1
        if k > 0:
            base = fp_mul(base, base, p)
    return res


def fp_monic(a: PolyFp, p: int) -> PolyFp:
    if not a:
        return ()
    inv = pow(a[-1], p - 2, p)
    return tuple((c * inv) % p for c in a)


def fp_divmod(a: PolyFp, b: PolyFp, p: int) -> tuple[PolyFp, PolyFp]:
    if not b:
        raise ZeroDivisionError("F_p polynomial division by zero")
    rem = list(a)
    db = len(b) - 1
    inv_lc = pow(b[-1], p - 2, p)
    if len(rem) - 1 < db:
        return (), tuple(rem)
    quot = [0] * (len(rem) - db)
    while rem and len(rem) - 1 >= db:
        shift = len(rem) - 1 - db
        factor = (rem[-1] * inv_lc) % p
        quot[shift] = factor
        for i in range(db + 1):
            rem[shift + i] = (rem[shift + i] - factor * b[i]) % p
        while rem and rem[-1] == 0:
            rem.pop()
    return fp_trim(quot, p), tuple(rem)


def fp_gcd(a: PolyFp, b: PolyFp, p: int) -> PolyFp:
    x = fp_monic(a, p)
    y = fp_monic(b, p)
    while y:
        _, r = fp_divmod(x, y, p)
        x = y
        y = fp_monic(r, p)
    return x


def fp_gcd_list(polys: Sequence[PolyFp], p: int) -> PolyFp:
    g: PolyFp = ()
    for f in polys:
        g = fp_gcd(g, f, p)
        if fp_deg(g) == 0:
            return g
    return g


def fp_deriv(a: PolyFp, p: int) -> PolyFp:
    if len(a) <= 1:
        return ()
    return fp_trim(((a[i] * i) % p for i in range(1, len(a))), p)


def fp_pth_root(a: PolyFp, p: int) -> PolyFp:
    """Given a(t) in F_p[t^p], return h(t) with h(t)^p = a(t) in F_p[t]."""
    for i, c in enumerate(a):
        if i % p != 0 and c != 0:
            raise ValueError("Polynomial is not a p-th power in F_p[t]")
    # Over F_p, c^p = c by Fermat's Little Theorem!
    return fp_trim((a[i] for i in range(0, len(a), p)), p)


def fp_squarefree_factors(f: PolyFp, p: int) -> list[tuple[PolyFp, int]]:
    """Exact Yun/Musser squarefree decomposition over F_p[t]: returns [(g_i, mult_i)]."""
    f = fp_monic(f, p)
    if fp_deg(f) <= 0:
        return []
    factors: dict[PolyFp, int] = {}

    def _decompose(poly: PolyFp, mult_scale: int) -> None:
        poly = fp_monic(poly, p)
        if fp_deg(poly) <= 0:
            return
        df = fp_deriv(poly, p)
        if not df:
            _decompose(fp_pth_root(poly, p), mult_scale * p)
            return
        c = fp_gcd(poly, df, p)
        w, rem = fp_divmod(poly, c, p)
        assert not rem
        i = 1
        while fp_deg(w) > 0:
            y = fp_gcd(w, c, p)
            z, rem = fp_divmod(w, y, p)
            assert not rem
            if fp_deg(z) > 0:
                zm = fp_monic(z, p)
                factors[zm] = factors.get(zm, 0) + i * mult_scale
            w = y
            c, rem = fp_divmod(c, y, p)
            assert not rem
            i += 1
        if fp_deg(c) > 0:
            _decompose(fp_pth_root(c, p), mult_scale * p)

    _decompose(f, 1)
    return list(factors.items())


def fp_truncated_deg(f: PolyFp, t: int, p: int) -> int:
    """Exact truncated counting function N^{(t)}(f) over algebraic closure of F_p."""
    if not f:
        raise ValueError("Truncated degree undefined for zero polynomial")
    total = 0
    for sqf, mult in fp_squarefree_factors(f, p):
        total += fp_deg(sqf) * min(mult, t)
    return total


def fp_wronskian(polys: Sequence[PolyFp], p: int) -> PolyFp:
    """Exact r x r Wronskian determinant over F_p[t]."""
    r = len(polys)
    mat: list[list[PolyFp]] = [[() for _ in range(r)] for _ in range(r)]
    for i in range(r):
        cur = polys[i]
        for j in range(r):
            mat[i][j] = cur
            if j + 1 < r:
                cur = fp_deriv(cur, p)

    def _det(m: list[list[PolyFp]]) -> PolyFp:
        n = len(m)
        if n == 0:
            return (1,)
        if n == 1:
            return m[0][0]
        if n == 2:
            return fp_sub(fp_mul(m[0][0], m[1][1], p), fp_mul(m[0][1], m[1][0], p), p)
        acc: PolyFp = ()
        for col in range(n):
            if not m[0][col]:
                continue
            sub = [[m[rr][cc] for cc in range(n) if cc != col] for rr in range(1, n)]
            term = fp_mul(m[0][col], _det(sub), p)
            acc = fp_add(acc, term, p) if col % 2 == 0 else fp_sub(acc, term, p)
        return acc

    return _det(mat)


def fp_frobenius_escape_tuple(r: int, p: int, k: int) -> list[PolyFp]:
    """Exact char-p Frobenius escaping (r+1)-tuple over F_p[t].

    Takes u_i = t^i for i = 0..r-1 and u_r = -(1 + t + ... + t^{r-1}),
    and raises every term to the p^k-th power: f_i = u_i(t)^{p^k}.
    Then sum f_i = 0, gcd = 1, no proper vanishing subsum, W = 0 mod p,
    max deg = (r-1)*p^k -> infinity while sum N^{(r-1)} <= O(r^2) is fixed!
    """
    pk = p ** k
    u_list: list[PolyFp] = []
    t_poly: PolyFp = (0, 1)
    u_sum: PolyFp = ()
    for i in range(r):
        ui = fp_pow(t_poly, i, p)
        u_list.append(ui)
        u_sum = fp_add(u_sum, ui, p)
    u_list.append(fp_neg(u_sum, p))
    return [fp_pow(u, pk, p) for u in u_list]


# ============================================================================
# 3. Exact 2x2x2 Tensors & Cayley Hyperdeterminant over Q
# ============================================================================

def tensor_from_values(vals: Sequence[int | Fraction | str]) -> Tensor222Q:
    if len(vals) != 8:
        raise ValueError("2x2x2 tensor requires exactly 8 entries")
    t = tuple(to_fraction(v) for v in vals)
    return t  # type: ignore[return-value]


def tensor_to_strs(T: Tensor222Q) -> list[str]:
    return [frac_str(x) for x in T]


def hyperdet(T: Tensor222Q) -> Fraction:
    """Cayley's degree-4 hyperdeterminant Det(T) with Det(e000 + e111) = +1."""
    a000, a001, a010, a011, a100, a101, a110, a111 = T
    p0 = a000 * a111
    p1 = a001 * a110
    p2 = a010 * a101
    p3 = a011 * a100
    return (
        p0 * p0 + p1 * p1 + p2 * p2 + p3 * p3
        - 2 * (p0 * p1 + p0 * p2 + p0 * p3 + p1 * p2 + p1 * p3 + p2 * p3)
        + 4 * (a000 * a011 * a101 * a110 + a001 * a010 * a100 * a111)
    )


def tensor_apply_u(T: Tensor222Q, m: tuple[int, int, int, int]) -> Tensor222Q:
    m00, m01, m10, m11 = m
    a000, a001, a010, a011, a100, a101, a110, a111 = T
    return (
        m00 * a000 + m01 * a100,
        m00 * a001 + m01 * a101,
        m00 * a010 + m01 * a110,
        m00 * a011 + m01 * a111,
        m10 * a000 + m11 * a100,
        m10 * a001 + m11 * a101,
        m10 * a010 + m11 * a110,
        m10 * a011 + m11 * a111,
    )


def tensor_apply_v(T: Tensor222Q, m: tuple[int, int, int, int]) -> Tensor222Q:
    m00, m01, m10, m11 = m
    a000, a001, a010, a011, a100, a101, a110, a111 = T
    return (
        m00 * a000 + m01 * a010,
        m00 * a001 + m01 * a011,
        m10 * a000 + m11 * a010,
        m10 * a001 + m11 * a011,
        m00 * a100 + m01 * a110,
        m00 * a101 + m01 * a111,
        m10 * a100 + m11 * a110,
        m10 * a101 + m11 * a111,
    )


def tensor_apply_w(T: Tensor222Q, m: tuple[int, int, int, int]) -> Tensor222Q:
    m00, m01, m10, m11 = m
    a000, a001, a010, a011, a100, a101, a110, a111 = T
    return (
        m00 * a000 + m01 * a001,
        m10 * a000 + m11 * a001,
        m00 * a010 + m01 * a011,
        m10 * a010 + m11 * a011,
        m00 * a100 + m01 * a101,
        m10 * a100 + m11 * a101,
        m00 * a110 + m01 * a111,
        m10 * a110 + m11 * a111,
    )


def tensor_apply_gl2(
    T: Tensor222Q,
    mu: tuple[int, int, int, int],
    mv: tuple[int, int, int, int],
    mw: tuple[int, int, int, int],
) -> Tensor222Q:
    return tensor_apply_w(tensor_apply_v(tensor_apply_u(T, mu), mv), mw)


def _rank_2x4(row0: Sequence[Fraction], row1: Sequence[Fraction]) -> int:
    z0 = all(x == 0 for x in row0)
    z1 = all(x == 0 for x in row1)
    if z0 and z1:
        return 0
    for i in range(4):
        for j in range(i + 1, 4):
            if row0[i] * row1[j] - row0[j] * row1[i] != 0:
                return 2
    return 1


def tensor_flattening_ranks(T: Tensor222Q) -> tuple[int, int, int]:
    a000, a001, a010, a011, a100, a101, a110, a111 = T
    ru = _rank_2x4((a000, a001, a010, a011), (a100, a101, a110, a111))
    rv = _rank_2x4((a000, a001, a100, a101), (a010, a011, a110, a111))
    rw = _rank_2x4((a000, a010, a100, a110), (a001, a011, a101, a111))
    return (ru, rv, rw)


def tensor_rank1(u: tuple[Fraction, Fraction], v: tuple[Fraction, Fraction], w: tuple[Fraction, Fraction]) -> Tensor222Q:
    return (
        u[0] * v[0] * w[0],
        u[0] * v[0] * w[1],
        u[0] * v[1] * w[0],
        u[0] * v[1] * w[1],
        u[1] * v[0] * w[0],
        u[1] * v[0] * w[1],
        u[1] * v[1] * w[0],
        u[1] * v[1] * w[1],
    )


def tensor_add(A: Tensor222Q, B: Tensor222Q) -> Tensor222Q:
    return tuple(a + b for a, b in zip(A, B))  # type: ignore[return-value]


def tensor_height(T: Tensor222Q) -> int:
    return max(frac_height(x) for x in T)


def factor_height_tensor(decomp: dict[str, tuple[Fraction, Fraction]]) -> int:
    return max(
        frac_height(x)
        for key in ("u1", "v1", "w1", "u2", "v2", "w2")
        for x in decomp[key]
    )


def decompose_rank2_exact(T: Tensor222Q) -> dict[str, object]:
    """Exact slice-pencil rational rank-2 decomposition when Det(T) = s^2 > 0."""
    det_t = hyperdet(T)
    if det_t == 0:
        return {"ok": False, "reason": "on_exceptional_locus_V_Det", "det": frac_str(det_t)}
    if det_t < 0:
        return {"ok": False, "reason": "negative_hyperdeterminant", "det": frac_str(det_t)}
    s = frac_sqrt_exact(det_t)
    if s is None:
        return {"ok": False, "reason": "nonsquare_hyperdeterminant_over_Q", "det": frac_str(det_t)}

    a000, a001, a010, a011, a100, a101, a110, a111 = T
    alpha = a000 * a011 - a001 * a010
    beta = a000 * a111 + a100 * a011 - a001 * a110 - a101 * a010
    gamma = a100 * a111 - a101 * a110
    assert beta * beta - 4 * alpha * gamma == det_t

    if alpha != 0:
        p1 = ((-beta + s) / (2 * alpha), Q1)
        p2 = ((-beta - s) / (2 * alpha), Q1)
    elif gamma != 0:
        p1 = (Q1, Q0)
        p2 = (-gamma, beta)
    else:
        p1 = (Q1, Q0)
        p2 = (Q0, Q1)

    def _slice_mat(p: tuple[Fraction, Fraction]) -> tuple[tuple[Fraction, Fraction], tuple[Fraction, Fraction]]:
        return (
            (p[0] * a000 + p[1] * a100, p[0] * a001 + p[1] * a101),
            (p[0] * a010 + p[1] * a110, p[0] * a011 + p[1] * a111),
        )

    def _factor_rank1_2x2(M: tuple[tuple[Fraction, Fraction], tuple[Fraction, Fraction]]) -> tuple[tuple[Fraction, Fraction], tuple[Fraction, Fraction]]:
        for r in range(2):
            for c in range(2):
                if M[r][c] != 0:
                    v = (M[0][c], M[1][c])
                    w = (M[r][0] / M[r][c], M[r][1] / M[r][c])
                    return v, w
        raise ValueError("Unexpected zero slice for Det != 0")

    v1, w1 = _factor_rank1_2x2(_slice_mat(p1))
    v2, w2 = _factor_rank1_2x2(_slice_mat(p2))
    det_p = p1[0] * p2[1] - p1[1] * p2[0]
    u1 = (p2[1] / det_p, -p2[0] / det_p)
    u2 = (-p1[1] / det_p, p1[0] / det_p)

    recon = tensor_add(tensor_rank1(u1, v1, w1), tensor_rank1(u2, v2, w2))
    if recon != T:
        raise ValueError("Rank-2 tensor reconstruction mismatch")
    du = u1[0] * u2[1] - u1[1] * u2[0]
    dv = v1[0] * v2[1] - v1[1] * v2[0]
    dw = w1[0] * w2[1] - w1[1] * w2[0]
    if (du * dv * dw) ** 2 != det_t:
        raise ValueError("Cayley identity mismatch")

    decomp = {"u1": u1, "v1": v1, "w1": w1, "u2": u2, "v2": v2, "w2": w2}
    return {
        "ok": True,
        "det": frac_str(det_t),
        "sqrt_det": frac_str(s),
        "tensor_height": tensor_height(T),
        "factor_height": factor_height_tensor(decomp),
        "decomp": {k: [frac_str(x) for x in v] for k, v in decomp.items()},
    }


def border_rank2_tangent_tensor(
    M: int,
    mu: tuple[int, int, int, int] = (1, 0, 0, 1),
    mv: tuple[int, int, int, int] = (1, 0, 0, 1),
    mw: tuple[int, int, int, int] = (1, 0, 0, 1),
) -> Tensor222Q:
    """Scaled border-rank-2 tangent tensor T_M / M^2 approaching g * T_W.

    Has rank 2 over Q, Det = 1 / M^2 (for SL_2 transformations), bounded
    tensor entries near g * T_W, and diverging rational factor height >= M!
    """
    m = Fraction(M, 1)
    m2 = m * m
    base: Tensor222Q = (
        Q0,
        Q1,
        Q1,
        Fraction(1, M),
        Q1,
        Fraction(1, M),
        Fraction(1, M),
        Fraction(1, M * M),
    )
    _ = m2
    return tensor_apply_gl2(base, mu, mv, mw)


# ============================================================================
# 4. Exact Binary Cubic Forms & Discriminant over Q
# ============================================================================

def cubic_from_values(vals: Sequence[int | Fraction | str]) -> CubicQ:
    if len(vals) != 4:
        raise ValueError("Binary cubic requires exactly 4 coefficients (a, b, c, d)")
    return tuple(to_fraction(v) for v in vals)  # type: ignore[return-value]


def cubic_to_strs(F: CubicQ) -> list[str]:
    return [frac_str(x) for x in F]


def cubic_discriminant(F: CubicQ) -> Fraction:
    """Discriminant Delta(a,b,c,d) of a*x^3 + b*x^2*y + c*x*y^2 + d*y^3."""
    a, b, c, d = F
    return b * b * c * c - 4 * a * c * c * c - 4 * b * b * b * d - 27 * a * a * d * d + 18 * a * b * c * d


def cubic_hessian(F: CubicQ) -> tuple[Fraction, Fraction, Fraction]:
    """Hessian quadratic H(x,y) = (b^2-3ac)x^2 + (bc-9ad)xy + (c^2-3bd)y^2.

    Satisfies disc(H) = (bc-9ad)^2 - 4(b^2-3ac)(c^2-3bd) = -3 * Delta(F).
    """
    a, b, c, d = F
    return (b * b - 3 * a * c, b * c - 9 * a * d, c * c - 3 * b * d)


def cubic_apply_gl2(F: CubicQ, m: tuple[int, int, int, int]) -> CubicQ:
    """Substitute x -> m00*x + m01*y, y -> m10*x + m11*y into F(x, y)."""
    a, b, c, d = F
    p, q, r, s = (Fraction(v, 1) for v in m)
    # Expand a(px+qy)^3 + b(px+qy)^2(rx+sy) + c(px+qy)(rx+sy)^2 + d(rx+sy)^3
    na = a * p**3 + b * p**2 * r + c * p * r**2 + d * r**3
    nb = (
        a * 3 * p**2 * q
        + b * (2 * p * q * r + p**2 * s)
        + c * (q * r**2 + 2 * p * r * s)
        + d * 3 * r**2 * s
    )
    nc = (
        a * 3 * p * q**2
        + b * (q**2 * r + 2 * p * q * s)
        + c * (2 * q * r * s + p * s**2)
        + d * 3 * r * s**2
    )
    nd = a * q**3 + b * q**2 * s + c * q * s**2 + d * s**3
    return (na, nb, nc, nd)


def cubic_waring1(lam: Fraction, p: Fraction, q: Fraction) -> CubicQ:
    """Expand lam * (p*x + q*y)^3."""
    return (lam * p**3, 3 * lam * p**2 * q, 3 * lam * p * q**2, lam * q**3)


def cubic_add(F1: CubicQ, F2: CubicQ) -> CubicQ:
    return tuple(x + y for x, y in zip(F1, F2))  # type: ignore[return-value]


def cubic_height(F: CubicQ) -> int:
    return max(frac_height(x) for x in F)


def cubic_decompose_waring2_exact(F: CubicQ) -> dict[str, object]:
    """Exact Sylvester rational Waring rank-2 decomposition of binary cubic F(x,y).

    F(x,y) = lam1 * (p1*x + q1*y)^3 + lam2 * (p2*x + q2*y)^3 over Q exists
    with linearly independent factors iff -3 * Delta(F) = s^2 > 0 is a rational square.
    """
    delta = cubic_discriminant(F)
    if delta == 0:
        return {"ok": False, "reason": "on_discriminant_locus_V_Delta", "disc": frac_str(delta)}
    if delta > 0:
        return {"ok": False, "reason": "positive_discriminant_3_real_roots", "disc": frac_str(delta)}
    neg3d = -3 * delta
    s = frac_sqrt_exact(neg3d)
    if s is None:
        return {"ok": False, "reason": "nonsquare_neg3_disc_over_Q", "disc": frac_str(delta), "neg3_disc": frac_str(neg3d)}

    A, B, C = cubic_hessian(F)
    assert B * B - 4 * A * C == neg3d

    # Factor H(x,y) = A*x^2 + B*x*y + C*y^2 into two distinct rational linear forms
    # l1(x,y) = p1*x + q1*y, l2(x,y) = p2*x + q2*y.
    if A != 0:
        # A*x^2 + B*xy + C*y^2 = A * (x - r1*y)(x - r2*y), r = (-B +- s)/(2A)
        r1 = (-B + s) / (2 * A)
        r2 = (-B - s) / (2 * A)
        p1, q1 = Q1, -r1
        p2, q2 = Q1, -r2
    elif C != 0:
        # y * (B*x + C*y)
        p1, q1 = Q0, Q1
        p2, q2 = B, C
    else:
        # B*x*y
        p1, q1 = Q1, Q0
        p2, q2 = Q0, Q1

    # Solve lam1 * (p1*x + q1*y)^3 + lam2 * (p2*x + q2*y)^3 = F(x,y)
    # Pick any 2x2 non-singular subsystem among the 4 coefficient equations.
    c1 = cubic_waring1(Q1, p1, q1)
    c2 = cubic_waring1(Q1, p2, q2)
    lam1 = lam2 = None
    for i in range(4):
        for j in range(i + 1, 4):
            det_sys = c1[i] * c2[j] - c1[j] * c2[i]
            if det_sys != 0:
                lam1 = (F[i] * c2[j] - F[j] * c2[i]) / det_sys
                lam2 = (c1[i] * F[j] - c1[j] * F[i]) / det_sys
                break
        if lam1 is not None:
            break
    if lam1 is None or lam2 is None:
        raise ValueError("Unexpected singular Waring-2 system for Delta != 0")

    recon = cubic_add(cubic_waring1(lam1, p1, q1), cubic_waring1(lam2, p2, q2))
    if recon != F:
        raise ValueError("Binary cubic Waring-2 reconstruction mismatch")
    det_l = p1 * q2 - p2 * q1
    if -27 * lam1 * lam1 * lam2 * lam2 * (det_l ** 6) != delta:
        raise ValueError("Binary cubic Sylvester discriminant identity mismatch")

    fheight = max(frac_height(x) for x in (lam1, p1, q1, lam2, p2, q2))
    return {
        "ok": True,
        "disc": frac_str(delta),
        "sqrt_neg3_disc": frac_str(s),
        "form_height": cubic_height(F),
        "factor_height": fheight,
        "decomp": {
            "lam1": frac_str(lam1),
            "l1": [frac_str(p1), frac_str(q1)],
            "lam2": frac_str(lam2),
            "l2": [frac_str(p2), frac_str(q2)],
        },
    }


def cubic_border_rank2_family(M: int, m: tuple[int, int, int, int] = (1, 0, 0, 1)) -> CubicQ:
    """Border-rank-2 rational cubic F_M = ((Mx+y)^3 - (Mx)^3)/(3 M^2) approaching x^2 y.

    Has Waring rank 2 over Q, Delta = -1/(3 M^2) -> 0, -3*Delta = 1/M^2 = (1/M)^2,
    bounded form entries near g * (x^2 y), and diverging Waring factor height >= M!
    """
    base: CubicQ = (Q0, Q1, Fraction(1, M), Fraction(1, 3 * M * M))
    return cubic_apply_gl2(base, m)
