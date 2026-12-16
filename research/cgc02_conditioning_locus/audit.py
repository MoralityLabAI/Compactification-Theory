#!/usr/bin/env python3
"""CGC-02: Precision-Conditioning Separation near Algebraic Exceptional Loci.

Pure standard-library exact-rational (`fractions.Fraction`) audit bridging:
- `adapter_bits` ("precision goes to conditioning, not information"),
- `CGC-01` (protected-kernel restricted Jacobian `J|_K` repair), and
- `CHS-01` (algebraic exceptional loci `V(det)` and `V(Det)`).

Source-only exact mathematics and synthetic controls; no Qwen3-0.6B retraining
or pretrained-model execution is performed here.
"""
from __future__ import annotations

from fractions import Fraction
import hashlib
import json
import math
from pathlib import Path
import sys
from typing import Sequence

HERE = Path(__file__).resolve().parent
RECEIPT = HERE / "receipt.json"

M_SWEEP: tuple[int, ...] = tuple(2**k for k in range(13))  # 1, 2, ..., 4096
N_CONTROL_SWEEP: tuple[int, ...] = (2, 4, 8, 16, 32, 64, 128, 256)
BITS_SWEEP_MATRIX: tuple[int, ...] = tuple(range(1, 33))
BITS_SWEEP_TENSOR: tuple[int, ...] = tuple(range(1, 37))


def frac_str(x: Fraction) -> str:
    return f"{x.numerator}/{x.denominator}" if x.denominator != 1 else str(x.numerator)


def ceil_log2_nat(n: int) -> int:
    if n <= 1:
        return 0
    return (n - 1).bit_length()


def binary_entropy(p: float) -> float:
    if p <= 0.0 or p >= 1.0:
        return 0.0
    return -(p * math.log2(p) + (1.0 - p) * math.log2(1.0 - p))


def fano_info_bits(n_items: int, n_errors: int) -> float:
    err = n_errors / n_items
    if err >= 0.5:
        return 0.0
    return round(n_items * (1.0 - binary_entropy(err)), 6)


def quantize_exact(values: Sequence[Fraction], bits: int) -> list[Fraction]:
    """Exact rational symmetric 2^b-level uniform quantizer matching `adapter_bits.py`.

    Maps each entry onto the 2^b evenly spaced levels over [-S, S], where
    `S = max_i |values_i|`, using exact rational arithmetic and round-half-to-even.
    """
    if bits < 1:
        raise ValueError("bits must be >= 1")
    scale = max((abs(v) for v in values), default=Fraction(0))
    if scale == 0:
        return [Fraction(0) for _ in values]
    levels_minus_1 = (1 << bits) - 1
    step = Fraction(2) * scale / levels_minus_1
    out: list[Fraction] = []
    for v in values:
        u = (v + scale) / step
        idx = round(u)
        if idx < 0:
            idx = 0
        elif idx > levels_minus_1:
            idx = levels_minus_1
        out.append(idx * step - scale)
    return out


def exact_rational_rank(matrix: Sequence[Sequence[Fraction]]) -> int:
    """Exact Gaussian-elimination rank over Q."""
    if not matrix:
        return 0
    a = [[Fraction(x) for x in row] for row in matrix]
    nrows = len(a)
    ncols = len(a[0])
    pos = 0
    for col in range(ncols):
        pivot = next((r for r in range(pos, nrows) if a[r][col] != 0), None)
        if pivot is None:
            continue
        a[pos], a[pivot] = a[pivot], a[pos]
        piv = a[pos][col]
        a[pos] = [v / piv for v in a[pos]]
        for r in range(nrows):
            if r != pos and a[r][col] != 0:
                factor = a[r][col]
                a[r] = [v - factor * p for v, p in zip(a[r], a[pos])]
        pos += 1
        if pos == nrows:
            break
    return pos


def solve_2x2_exact(
    a: Fraction, b: Fraction, c: Fraction, d: Fraction, rhs: tuple[Fraction, Fraction]
) -> tuple[Fraction, Fraction]:
    det = a * d - b * c
    if det == 0:
        raise ValueError("singular 2x2 matrix")
    r0, r1 = rhs
    return ((d * r0 - b * r1) / det, (-c * r0 + a * r1) / det)


def mat22_mul_vec(
    mat: tuple[tuple[Fraction, Fraction], tuple[Fraction, Fraction]],
    v: Sequence[Fraction],
) -> tuple[Fraction, Fraction]:
    return (
        mat[0][0] * v[0] + mat[0][1] * v[1],
        mat[1][0] * v[0] + mat[1][1] * v[1],
    )


def least_squares_rank1_1111(e: tuple[Fraction, Fraction]) -> dict[str, object]:
    """Exact orthogonal projection leftover (I - J J^+) e for singular J_inf = [[1,1],[1,1]]."""
    # Column space of J_inf is span{(1, 1)}. Projection onto span{(1,1)} is ((e0+e1)/2, (e0+e1)/2).
    avg = (e[0] + e[1]) / 2
    leftover = (e[0] - avg, e[1] - avg)
    leftover_l2_sq = leftover[0] ** 2 + leftover[1] ** 2
    return {
        "residual": [frac_str(e[0]), frac_str(e[1])],
        "leftover": [frac_str(leftover[0]), frac_str(leftover[1])],
        "leftover_l2_sq": frac_str(leftover_l2_sq),
        "exact_repair_possible": leftover_l2_sq == 0,
    }


def linear_slope(xs: Sequence[float], ys: Sequence[float]) -> float:
    n = len(xs)
    mx = sum(xs) / n
    my = sum(ys) / n
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    den = sum((x - mx) ** 2 for x in xs)
    return round(num / den, 6) if den > 0 else 0.0


# ---------------------------------------------------------------------------
# Model 1: 2x2 Bilinear / LoRA Rank-1 Border Family approaching V(det)
# ---------------------------------------------------------------------------


def run_model1_bilinear_lora() -> dict[str, object]:
    """Border-rank-1 family A_M = [[1, 1], [1, 1 + 1/M]] fitting binary labels (-1, +1)."""
    rows = []
    labels = (Fraction(-1), Fraction(1))

    for m in M_SWEEP:
        inv_m = Fraction(1, m)
        a_mat = ((Fraction(1), Fraction(1)), (Fraction(1), Fraction(1) + inv_m))
        det_a = a_mat[0][0] * a_mat[1][1] - a_mat[0][1] * a_mat[1][0]
        assert det_a == inv_m

        # Exact unit-margin weight vector w* solving A_M w* = (-1, +1)
        w_star = solve_2x2_exact(
            a_mat[0][0], a_mat[0][1], a_mat[1][0], a_mat[1][1], labels
        )
        assert w_star == (Fraction(-2 * m - 1), Fraction(2 * m))
        # Rank-1 LoRA factorization: DeltaW = u v^T with readout r = (1, 0), u = (1, 0), v = w_star
        u_factor = (Fraction(1), Fraction(0))
        v_factor = w_star

        w_inf = max(abs(w_star[0]), abs(w_star[1]))
        # Frobenius condition number squared: ||A_M||_F^2 * ||A_M^-1||_F^2
        a_frob_sq = sum(x * x for row in a_mat for x in row)
        ainv_frob_sq = a_frob_sq / (det_a * det_a)
        kappa_frob_sq = a_frob_sq * ainv_frob_sq

        # First-order worst-case L_inf knee prediction (as in adapter_bits.py):
        # margin_i = 1, |grad z_i|_1 = |x_i|_1 = 2 (item 1) and 2 + 1/M (item 2).
        # Worst-case flip-free condition: |x_i|_1 * (scale / (2^b - 1)) < 1.
        grad_l1_max = Fraction(2) + inv_m
        worst_case_pred_knee = None
        for b in BITS_SWEEP_MATRIX:
            half_step = w_inf / ((1 << b) - 1)
            if grad_l1_max * half_step < Fraction(1):
                worst_case_pred_knee = b
                break

        # Exact fixed-point quantization sweep on both direct w* and rank-1 LoRA (u, v)
        knee_bits = None
        lora_knee_bits = None
        min_margin_at_knee = None
        info_at_knee_minus_1 = None
        info_at_knee = None

        for b in BITS_SWEEP_MATRIX:
            w_q = quantize_exact(w_star, b)
            logits = mat22_mul_vec(a_mat, w_q)
            margins = (labels[0] * logits[0], labels[1] * logits[1])
            n_err = sum(1 for mg in margins if mg <= 0)
            if n_err == 0 and knee_bits is None:
                knee_bits = b
                min_margin_at_knee = min(margins)
                info_at_knee = fano_info_bits(2, n_err)
                # Also record stored info at b - 1
                if b > 1:
                    w_prev = quantize_exact(w_star, b - 1)
                    l_prev = mat22_mul_vec(a_mat, w_prev)
                    m_prev = (labels[0] * l_prev[0], labels[1] * l_prev[1])
                    info_at_knee_minus_1 = fano_info_bits(
                        2, sum(1 for mg in m_prev if mg <= 0)
                    )

            # Rank-1 LoRA per-tensor quantization of u and v
            u_q = quantize_exact(u_factor, b)
            v_q = quantize_exact(v_factor, b)
            # Effective weight r^T (u_q v_q^T) = u_q[0] * v_q
            w_lora_q = (u_q[0] * v_q[0], u_q[0] * v_q[1])
            l_lora = mat22_mul_vec(a_mat, w_lora_q)
            m_lora = (labels[0] * l_lora[0], labels[1] * l_lora[1])
            if all(mg > 0 for mg in m_lora) and lora_knee_bits is None:
                lora_knee_bits = b

        lean_sharp_lb = ceil_log2_nat(2 * m + 4)
        assert knee_bits == lean_sharp_lb
        assert lora_knee_bits == lean_sharp_lb

        # Tube ceiling B(delta) from Lean theorem mat22_outside_tube_precision_ceiling:
        # Cleared A = M * A_M has ||A||_max = M + 1, det = M, rhs = M * (-1, 1) -> Rb = M, mu = M.
        # Better: normalized form R = 2, Rb = 1, mu = 1, delta = 1/M -> 2^b - 1 > 4 * R^2 * Rb / (delta * mu) = 16*M.
        tube_ceiling_bits = ceil_log2_nat(16 * m + 2)

        rows.append(
            {
                "M": m,
                "log2_M": int(round(math.log2(m))),
                "det_A": frac_str(det_a),
                "w_star": [frac_str(w_star[0]), frac_str(w_star[1])],
                "w_inf_norm": frac_str(w_inf),
                "kappa_frob_sq": frac_str(kappa_frob_sq),
                "ambient_dim": 2,
                "cover_capacity_bits": 2,
                "stored_info_bits": info_at_knee,
                "stored_info_bits_at_knee_minus_1": info_at_knee_minus_1,
                "knee_bits": knee_bits,
                "lora_rank1_knee_bits": lora_knee_bits,
                "lean_sharp_lower_bound_bits": lean_sharp_lb,
                "worst_case_lipschitz_pred_bits": worst_case_pred_knee,
                "tube_ceiling_bits": tube_ceiling_bits,
                "min_margin_at_knee": frac_str(min_margin_at_knee),
                "stored_bits_per_parameter_bit": round(2.0 / (2 * knee_bits), 6),
            }
        )

    # Exact singular-locus failure at M = infinity: A_inf = [[1, 1], [1, 1]] in V(det)
    a_inf = ((Fraction(1), Fraction(1)), (Fraction(1), Fraction(1)))
    rank_a_inf = exact_rational_rank(a_inf)
    assert rank_a_inf == 1
    # Any linear w gives identical logits w0 + w1 on both rows, so at least 1 of 2 opposite labels fails
    singular_limit = {
        "matrix": [["1", "1"], ["1", "1"]],
        "det": "0",
        "exact_rational_rank": rank_a_inf,
        "exact_separation_possible": False,
        "max_binary_accuracy": "1/2",
        "stored_info_bits": 0.0,
    }

    # Scaling slope over M >= 2 (where lean_sharp_lb = log2(M) + 2 exactly)
    xs = [r["log2_M"] for r in rows if r["M"] >= 2]
    ys = [r["knee_bits"] for r in rows if r["M"] >= 2]
    ys_all = [r["knee_bits"] for r in rows]
    xs_all = [r["log2_M"] for r in rows]

    return {
        "description": "2x2 border-rank-1 feature family A_M = [[1,1],[1,1+1/M]] -> V(det), direct & rank-1 LoRA",
        "rows": rows,
        "singular_limit_on_V_det": singular_limit,
        "knee_vs_log2M_slope_all": linear_slope(xs_all, ys_all),
        "knee_vs_log2M_slope_M_ge_2": linear_slope(xs, ys),
        "exact_match_with_lean_lower_bound": all(
            r["knee_bits"] == r["lean_sharp_lower_bound_bits"]
            and r["lora_rank1_knee_bits"] == r["lean_sharp_lower_bound_bits"]
            for r in rows
        ),
        "stored_info_constant_2_bits": all(r["stored_info_bits"] == 2.0 for r in rows),
    }


# ---------------------------------------------------------------------------
# Model 2: CGC-01 Restricted Jacobian J|_K Public-Output Repair
# ---------------------------------------------------------------------------


def run_model2_cgc_jacobian() -> dict[str, object]:
    """CGC-01 protected-kernel repair J_M z = -e as J_M -> V(det(J|_K)).

    Physical state h in R^3, protected current readout P_0(h) = h_0,
    exact affine kernel K_0 = span{e_1, e_2}, orthonormal Q_0 = [[0,0],[1,0],[0,1]].
    """
    e_unit = (Fraction(0), Fraction(1))
    e_sym = (Fraction(1), Fraction(-1))
    e_gen = (Fraction(1, 3), Fraction(-1))
    tol_strict = Fraction(1, 10)
    m_u_hessian = Fraction(1)  # Unit Hessian bound M_U = 1 in CGC-01 eq. (9)

    rows = []
    for m in M_SWEEP:
        inv_m = Fraction(1, m)
        j_mat = ((Fraction(1), Fraction(1)), (Fraction(1), Fraction(1) + inv_m))
        det_j = j_mat[0][0] * j_mat[1][1] - j_mat[0][1] * j_mat[1][0]
        assert det_j == inv_m

        # Exact smallest singular value of 2x2 J_M:
        # tr(J^T J) = 4 + 2/M + 1/M^2, det(J)^2 = 1/M^2.
        tr_g = float(Fraction(4) + 2 * inv_m + inv_m * inv_m)
        det_sq = float(inv_m * inv_m)
        disc = math.sqrt(max(0.0, tr_g * tr_g - 4.0 * det_sq))
        sigma_min = math.sqrt((2.0 * det_sq) / (tr_g + disc))

        # Case A: Unit residual e_unit = (0, 1) -> exact z_unit = (M, -M)
        z_unit = solve_2x2_exact(
            j_mat[0][0],
            j_mat[0][1],
            j_mat[1][0],
            j_mat[1][1],
            (-e_unit[0], -e_unit[1]),
        )
        assert z_unit == (Fraction(m), Fraction(-m))
        z_unit_inf = max(abs(z_unit[0]), abs(z_unit[1]))
        z_unit_l2_sq = z_unit[0] ** 2 + z_unit[1] ** 2
        assert z_unit_l2_sq == Fraction(2 * m * m)
        newton_rem_bound = m_u_hessian * z_unit_l2_sq / 2  # M_U/2 * ||z||_2^2 = M^2

        # Case B: Symmetric residual e_sym = (1, -1) -> exact z_sym = (-2M-1, 2M)
        z_sym = solve_2x2_exact(
            j_mat[0][0],
            j_mat[0][1],
            j_mat[1][0],
            j_mat[1][1],
            (-e_sym[0], -e_sym[1]),
        )
        assert z_sym == (Fraction(-2 * m - 1), Fraction(2 * m))

        # Case C: Non-dyadic generic residual e_gen = (1/3, -1) (avoids power-of-2 grid resonance)
        z_gen = solve_2x2_exact(
            j_mat[0][0],
            j_mat[0][1],
            j_mat[1][0],
            j_mat[1][1],
            (-e_gen[0], -e_gen[1]),
        )

        knee_sign_repair = None
        knee_gen_tol_01 = None
        gen_residual_at_knee = None
        gen_residual_at_knee_minus_1 = None

        for b in BITS_SWEEP_MATRIX:
            z_q = quantize_exact(z_sym, b)
            jz = mat22_mul_vec(j_mat, z_q)
            if jz[0] < 0 and jz[1] > 0 and knee_sign_repair is None:
                knee_sign_repair = b

            zg_q = quantize_exact(z_gen, b)
            jzg = mat22_mul_vec(j_mat, zg_q)
            res_g = max(abs(jzg[0] + e_gen[0]), abs(jzg[1] + e_gen[1]))
            if res_g <= tol_strict and knee_gen_tol_01 is None:
                knee_gen_tol_01 = b
                gen_residual_at_knee = res_g
                if b > 1:
                    zg_prev = quantize_exact(z_gen, b - 1)
                    jzg_prev = mat22_mul_vec(j_mat, zg_prev)
                    gen_residual_at_knee_minus_1 = max(
                        abs(jzg_prev[0] + e_gen[0]), abs(jzg_prev[1] + e_gen[1])
                    )

        lean_sharp_lb = ceil_log2_nat(2 * m + 4)
        assert knee_sign_repair == lean_sharp_lb

        rows.append(
            {
                "M": m,
                "log2_M": int(round(math.log2(m))),
                "det_J_K": frac_str(det_j),
                "sigma_min_J_K": round(sigma_min, 10),
                "unit_repair_z": [frac_str(z_unit[0]), frac_str(z_unit[1])],
                "unit_repair_inf_norm": frac_str(z_unit_inf),
                "unit_repair_l2_sq": frac_str(z_unit_l2_sq),
                "newton_quadratic_remainder_bound_MU1": frac_str(newton_rem_bound),
                "sym_repair_z": [frac_str(z_sym[0]), frac_str(z_sym[1])],
                "gen_repair_z": [frac_str(z_gen[0]), frac_str(z_gen[1])],
                "knee_bits_sign_repair": knee_sign_repair,
                "lean_sharp_lower_bound_bits": lean_sharp_lb,
                "knee_bits_gen_residual_le_0p1": knee_gen_tol_01,
                "gen_residual_inf_at_0p1_knee": frac_str(gen_residual_at_knee),
                "gen_residual_inf_at_0p1_knee_minus_1": frac_str(
                    gen_residual_at_knee_minus_1
                ),
            }
        )

    # Exact failure ON V(det(J|_K)): J_inf = [[1, 1], [1, 1]]
    j_inf = ((Fraction(1), Fraction(1)), (Fraction(1), Fraction(1)))
    on_locus = {
        "J_inf": [["1", "1"], ["1", "1"]],
        "det": "0",
        "exact_rational_rank": exact_rational_rank(j_inf),
        "protected_channels": 2,
        "surjective_on_kernel": False,
        "unit_residual_failure": least_squares_rank1_1111(e_unit),
        "symmetric_residual_failure": least_squares_rank1_1111(e_sym),
        "generic_residual_failure": least_squares_rank1_1111(e_gen),
    }

    xs_ge2 = [r["log2_M"] for r in rows if r["M"] >= 2]
    ys_sign_ge2 = [r["knee_bits_sign_repair"] for r in rows if r["M"] >= 2]
    ys_tol_ge2 = [r["knee_bits_gen_residual_le_0p1"] for r in rows if r["M"] >= 2]

    return {
        "description": "CGC-01 restricted public Jacobian J_M = DP_U Q_0 -> V(det) inside protected kernel K_0",
        "rows": rows,
        "exact_failure_on_V_det": on_locus,
        "sign_knee_vs_log2M_slope_M_ge_2": linear_slope(xs_ge2, ys_sign_ge2),
        "tol0p1_knee_vs_log2M_slope_M_ge_2": linear_slope(xs_ge2, ys_tol_ge2),
        "exact_match_with_lean_lower_bound": all(
            r["knee_bits_sign_repair"] == r["lean_sharp_lower_bound_bits"] for r in rows
        ),
    }


# ---------------------------------------------------------------------------
# Model 3: 2x2x2 Trilinear / Gated-Product Border-Rank Family -> V(Det)
# ---------------------------------------------------------------------------


def tensor_hyperdet(t: Sequence[Fraction]) -> Fraction:
    """Cayley's degree-4 hyperdeterminant on 8 entries [a000, a001, a010, a011, a100, a101, a110, a111]."""
    a000, a001, a010, a011, a100, a101, a110, a111 = t
    p0 = a000 * a111
    p1 = a001 * a110
    p2 = a010 * a101
    p3 = a011 * a100
    return (
        p0 * p0
        + p1 * p1
        + p2 * p2
        + p3 * p3
        - 2 * (p0 * p1 + p0 * p2 + p0 * p3 + p1 * p2 + p1 * p3 + p2 * p3)
        + 4 * (a000 * a011 * a101 * a110 + a001 * a010 * a100 * a111)
    )


def reconstruct_rank2(
    u1: Sequence[Fraction],
    v1: Sequence[Fraction],
    w1: Sequence[Fraction],
    u2: Sequence[Fraction],
    v2: Sequence[Fraction],
    w2: Sequence[Fraction],
) -> list[Fraction]:
    out = []
    for i in (0, 1):
        for j in (0, 1):
            for k in (0, 1):
                out.append(u1[i] * v1[j] * w1[k] + u2[i] * v2[j] * w2[k])
    return out


def rational_sqrt(x: Fraction) -> Fraction | None:
    if x < 0:
        return None
    sn = math.isqrt(x.numerator)
    sd = math.isqrt(x.denominator)
    if sn * sn == x.numerator and sd * sd == x.denominator:
        return Fraction(sn, sd)
    return None


def factor_rank1_2x2(m: tuple[tuple[Fraction, Fraction], tuple[Fraction, Fraction]]) -> tuple[list[Fraction], list[Fraction]]:
    """Factor a nonzero rank-1 2x2 rational matrix as u v^T with normalized pivot u[idx]=1."""
    if m[0][0] != 0 or m[0][1] != 0:
        v = [m[0][0], m[0][1]]
        piv = 0 if m[0][0] != 0 else 1
        u = [Fraction(1), m[1][piv] / m[0][piv]]
    else:
        v = [m[1][0], m[1][1]]
        u = [Fraction(0), Fraction(1)]
    # Verify exact rank-1 factorization
    for i in (0, 1):
        for j in (0, 1):
            if u[i] * v[j] != m[i][j]:
                raise ValueError("matrix is not rank-1")
    return u, v


def cayley_slice_pencil_decompose(
    t: Sequence[Fraction],
) -> dict[str, object]:
    """Exact rational Cayley slice-pencil decomposition for a 2x2x2 tensor with Det(T) a nonzero square."""
    a000, a001, a010, a011, a100, a101, a110, a111 = t
    m0 = ((a000, a010), (a100, a110))
    m1 = ((a001, a011), (a101, a111))

    c0 = a000 * a110 - a010 * a100
    c1 = a000 * a111 - a010 * a101 + a001 * a110 - a011 * a100
    c2 = a001 * a111 - a011 * a101
    disc = c1 * c1 - 4 * c0 * c2
    hdet = tensor_hyperdet(t)
    assert disc == hdet

    if disc == 0:
        return {"decomposable_rank2": False, "reason": "Det(T) == 0 (on V(Det))", "hyperdet": "0"}
    s_disc = rational_sqrt(disc)
    if s_disc is None:
        return {"decomposable_rank2": False, "reason": "Det(T) not a rational square", "hyperdet": frac_str(hdet)}

    # Find two projective pencil roots [lam_r : mu_r] with det(lam_r M_0 + mu_r M_1) = 0
    if c0 != 0:
        # c0 * lam^2 + c1 * lam + c2 = 0 (with mu = 1)
        lam1 = (-c1 + s_disc) / (2 * c0)
        lam2 = (-c1 - s_disc) / (2 * c0)
        # Order deterministically so lam1 >= lam2 (gives lam1=0, lam2=-1/M for S_M)
        if lam1 < lam2:
            lam1, lam2 = lam2, lam1
        roots = [(lam1, Fraction(1)), (lam2, Fraction(1))]
    elif c2 != 0:
        mu1 = (-c1 + s_disc) / (2 * c2)
        mu2 = (-c1 - s_disc) / (2 * c2)
        roots = [(Fraction(1), mu1), (Fraction(1), mu2)]
    else:
        # c0 = c2 = 0, c1 != 0 (e.g. GHZ): roots are [1:0] and [0:1]
        roots = [(Fraction(1), Fraction(0)), (Fraction(0), Fraction(1))]

    # Rank-1 matrices P_r = lam_r * M_0 + mu_r * M_1
    p_mats = []
    uv_factors = []
    for lam, mu in roots:
        pr = (
            (lam * m0[0][0] + mu * m1[0][0], lam * m0[0][1] + mu * m1[0][1]),
            (lam * m0[1][0] + mu * m1[1][0], lam * m0[1][1] + mu * m1[1][1]),
        )
        u, v = factor_rank1_2x2(pr)
        p_mats.append(pr)
        uv_factors.append((u, v))

    (u1, v1), (u2, v2) = uv_factors
    # Solve M_0 = w10 (u1 v1^T) + w20 (u2 v2^T) and M_1 = w11 (u1 v1^T) + w21 (u2 v2^T)
    p1_flat = [u1[i] * v1[j] for i in (0, 1) for j in (0, 1)]
    p2_flat = [u2[i] * v2[j] for i in (0, 1) for j in (0, 1)]
    m0_flat = [m0[0][0], m0[0][1], m0[1][0], m0[1][1]]
    m1_flat = [m1[0][0], m1[0][1], m1[1][0], m1[1][1]]

    # Find 2 linearly independent indices of [p1_flat, p2_flat]
    pair = None
    for idx1 in range(4):
        for idx2 in range(idx1 + 1, 4):
            if p1_flat[idx1] * p2_flat[idx2] - p2_flat[idx1] * p1_flat[idx2] != 0:
                pair = (idx1, idx2)
                break
        if pair is not None:
            break
    assert pair is not None
    i1, i2 = pair
    w10, w20 = solve_2x2_exact(
        p1_flat[i1], p2_flat[i1], p1_flat[i2], p2_flat[i2], (m0_flat[i1], m0_flat[i2])
    )
    w11, w21 = solve_2x2_exact(
        p1_flat[i1], p2_flat[i1], p1_flat[i2], p2_flat[i2], (m1_flat[i1], m1_flat[i2])
    )
    w1 = [w10, w11]
    w2 = [w20, w21]

    recon = reconstruct_rank2(u1, v1, w1, u2, v2, w2)
    assert recon == list(t), "exact rank-2 reconstruction mismatch"

    du = u1[0] * u2[1] - u1[1] * u2[0]
    dv = v1[0] * v2[1] - v1[1] * v2[0]
    dw = w1[0] * w2[1] - w1[1] * w2[0]
    assert (du * dv * dw) ** 2 == hdet

    return {
        "decomposable_rank2": True,
        "hyperdet": frac_str(hdet),
        "u1": u1,
        "v1": v1,
        "w1": w1,
        "u2": u2,
        "v2": v2,
        "w2": w2,
        "cancelling_r1_000": u1[0] * v1[0] * w1[0],
        "cancelling_r2_000": u2[0] * v2[0] * w2[0],
    }


def run_model3_trilinear_border() -> dict[str, object]:
    """2x2x2 border-rank-2 family S_M = T_M / M^2 approaching W-state T_W in V(Det)."""
    tol = Fraction(1, 10)
    rows = []

    for m in M_SWEEP:
        inv_m = Fraction(1, m)
        inv_m2 = Fraction(1, m * m)
        s_m = [
            Fraction(0),
            Fraction(1),
            Fraction(1),
            inv_m,
            Fraction(1),
            inv_m,
            inv_m,
            inv_m2,
        ]
        decomp = cayley_slice_pencil_decompose(s_m)
        assert decomp["decomposable_rank2"] is True
        u1, v1, w1 = decomp["u1"], decomp["v1"], decomp["w1"]
        u2, v2, w2 = decomp["u2"], decomp["v2"], decomp["w2"]
        r1_000 = decomp["cancelling_r1_000"]
        r2_000 = decomp["cancelling_r2_000"]
        assert abs(r1_000) == Fraction(m) and r1_000 + r2_000 == 0

        # Flattened 12 factor weights [u1(2), u2(2), v1(2), v2(2), w1(2), w2(2)]
        all_weights = u1 + u2 + v1 + v2 + w1 + w2
        max_w = max(abs(x) for x in all_weights)
        min_nonzero_w = min(abs(x) for x in all_weights if x != 0)
        dynamic_range = max_w / min_nonzero_w
        assert dynamic_range == Fraction(m * m)

        # Sweep 1: Shared-scale fixed-point quantization across all 12 factor weights
        # (dynamic range M^2 -> knee grows as ~2 log2(M) + O(1))
        knee_shared_tol = None
        knee_shared_det_pos = None
        err_shared_at_knee = None

        # Sweep 2: Per-factor-matrix scaling (separate scales S_U, S_V, S_W as in adapter_bits)
        # (each factor has dynamic range M -> knee grows as ~log2(M) + O(1))
        knee_per_factor_tol = None
        err_per_factor_at_knee = None

        for b in BITS_SWEEP_TENSOR:
            q_all = quantize_exact(all_weights, b)
            qu1, qu2, qv1, qv2, qw1, qw2 = (
                q_all[0:2],
                q_all[2:4],
                q_all[4:6],
                q_all[6:8],
                q_all[8:10],
                q_all[10:12],
            )
            recon_s = reconstruct_rank2(qu1, qv1, qw1, qu2, qv2, qw2)
            err_s = max(abs(a - c) for a, c in zip(recon_s, s_m))
            hdet_s = tensor_hyperdet(recon_s)
            if hdet_s > 0 and knee_shared_det_pos is None:
                knee_shared_det_pos = b
            if err_s <= tol and knee_shared_tol is None:
                knee_shared_tol = b
                err_shared_at_knee = err_s

            qu_pf = quantize_exact(u1 + u2, b)
            qv_pf = quantize_exact(v1 + v2, b)
            qw_pf = quantize_exact(w1 + w2, b)
            recon_pf = reconstruct_rank2(
                qu_pf[0:2], qv_pf[0:2], qw_pf[0:2], qu_pf[2:4], qv_pf[2:4], qw_pf[2:4]
            )
            err_pf = max(abs(a - c) for a, c in zip(recon_pf, s_m))
            if err_pf <= tol and knee_per_factor_tol is None:
                knee_per_factor_tol = b
                err_per_factor_at_knee = err_pf

        lean_factor_height_lb = m  # From border_tensor_universal_height_blowup: H >= M
        lean_factor_bits_lb = ceil_log2_nat(2 * m + 1)

        rows.append(
            {
                "M": m,
                "log2_M": int(round(math.log2(m))),
                "hyperdet_S_M": decomp["hyperdet"],
                "ambient_entries": 8,
                "tensor_rank": 2,
                "cancelling_summand_000_amp": frac_str(abs(r1_000)),
                "factor_dynamic_range_shared": frac_str(dynamic_range),
                "lean_universal_factor_height_lb": lean_factor_height_lb,
                "lean_universal_per_factor_bits_lb": lean_factor_bits_lb,
                "knee_bits_shared_scale_err_le_0p1": knee_shared_tol,
                "knee_bits_shared_scale_det_gt_0": knee_shared_det_pos,
                "err_inf_shared_at_knee": frac_str(err_shared_at_knee),
                "knee_bits_per_factor_scale_err_le_0p1": knee_per_factor_tol,
                "err_inf_per_factor_at_knee": frac_str(err_per_factor_at_knee),
            }
        )

    # Exact W-state limit on V(Det)
    w_state = [Fraction(x) for x in (0, 1, 1, 0, 1, 0, 0, 0)]
    w_decomp = cayley_slice_pencil_decompose(w_state)
    assert w_decomp["decomposable_rank2"] is False

    # Well-conditioned GHZ control away from V(Det): Det(GHZ) = 1
    ghz = [Fraction(x) for x in (1, 0, 0, 0, 0, 0, 0, 1)]
    ghz_decomp = cayley_slice_pencil_decompose(ghz)
    assert ghz_decomp["decomposable_rank2"] is True
    ghz_weights = (
        ghz_decomp["u1"]
        + ghz_decomp["u2"]
        + ghz_decomp["v1"]
        + ghz_decomp["v2"]
        + ghz_decomp["w1"]
        + ghz_decomp["w2"]
    )
    ghz_knee = None
    for b in BITS_SWEEP_TENSOR:
        qg = quantize_exact(ghz_weights, b)
        rg = reconstruct_rank2(qg[0:2], qg[4:6], qg[8:10], qg[2:4], qg[6:8], qg[10:12])
        if max(abs(a - c) for a, c in zip(rg, ghz)) <= tol:
            ghz_knee = b
            break

    xs_all = [r["log2_M"] for r in rows]
    xs_ge2 = [r["log2_M"] for r in rows if r["M"] >= 2]
    ys_shared = [r["knee_bits_shared_scale_err_le_0p1"] for r in rows]
    ys_shared_ge2 = [r["knee_bits_shared_scale_err_le_0p1"] for r in rows if r["M"] >= 2]
    ys_pf = [r["knee_bits_per_factor_scale_err_le_0p1"] for r in rows]
    ys_pf_ge4 = [r["knee_bits_per_factor_scale_err_le_0p1"] for r in rows if r["M"] >= 4]
    xs_ge4 = [r["log2_M"] for r in rows if r["M"] >= 4]
    ys_det = [r["knee_bits_shared_scale_det_gt_0"] for r in rows]

    return {
        "description": "2x2x2 border-rank-2 gated/trilinear family S_M = T_M / M^2 -> W-state in V(Det)",
        "rows": rows,
        "w_state_on_V_Det": {
            "entries": [0, 1, 1, 0, 1, 0, 0, 0],
            "hyperdet": w_decomp["hyperdet"],
            "decomposable_rank2": w_decomp["decomposable_rank2"],
            "true_rank": 3,
        },
        "ghz_well_conditioned_control": {
            "entries": [1, 0, 0, 0, 0, 0, 0, 1],
            "hyperdet": ghz_decomp["hyperdet"],
            "decomposable_rank2": True,
            "knee_bits_shared_scale_err_le_0p1": ghz_knee,
        },
        "shared_scale_knee_vs_log2M_slope_all": linear_slope(xs_all, ys_shared),
        "shared_scale_knee_vs_log2M_slope_M_ge_2": linear_slope(xs_ge2, ys_shared_ge2),
        "shared_scale_det_pos_vs_log2M_slope": linear_slope(xs_all, ys_det),
        "per_factor_knee_vs_log2M_slope_all": linear_slope(xs_all, ys_pf),
        "per_factor_knee_vs_log2M_slope_M_ge_4": linear_slope(xs_ge4, ys_pf_ge4),
    }


# ---------------------------------------------------------------------------
# Model 4: Well-Conditioned Orthogonal Negative Control (det = 1, away from Z)
# ---------------------------------------------------------------------------


def deterministic_labels(n: int) -> list[Fraction]:
    """Deterministic pseudo-random {-1, +1} labels via SHA-256."""
    out: list[Fraction] = []
    for i in range(n):
        digest = hashlib.sha256(f"cgc02-orth-label-{n}-{i}".encode("ascii")).digest()
        out.append(Fraction(1) if (digest[0] & 1) else Fraction(-1))
    return out


def run_model4_orthogonal_control() -> dict[str, object]:
    """Well-conditioned orthogonal families (det = 1, away from Z) scaling n = 2..256.

    1. Axis-aligned I_n (n = 2..256): stored info grows 2 -> 256 bits at constant knee = 1 bit/weight.
    2. Non-axis-aligned special-orthogonal Householder blocks Q_4^(n/4) (n = 4..256), where
       Q_4 = diag(-1, 1, 1, 1) * (I_4 - (1/2) 1 1^T) has exact Q_4^T Q_4 = I_4 and det(Q_4) = +1:
       stored info grows 4 -> 256 bits at bounded knee <= 3 bits/weight (zero blowup).
    """
    # Exact 4x4 special-orthogonal block Q_4 = diag(-1,1,1,1) * (I_4 - (1/2) 1 1^T)
    h4 = [
        [Fraction(1 if i == j else 0) - Fraction(1, 2) for j in range(4)]
        for i in range(4)
    ]
    q4 = [
        [(-h4[i][j] if i == 0 else h4[i][j]) for j in range(4)]
        for i in range(4)
    ]
    # Verify exact orthogonality Q_4^T Q_4 = I_4
    for i in range(4):
        for j in range(4):
            dot = sum(q4[k][i] * q4[k][j] for k in range(4))
            assert dot == Fraction(1 if i == j else 0)

    id_rows = []
    house_rows = []

    for n in N_CONTROL_SWEEP:
        y = deterministic_labels(n)

        # 1. Identity orthogonal family I_n
        w_id = list(y)
        knee_id = None
        for b in BITS_SWEEP_MATRIX:
            wq = quantize_exact(w_id, b)
            n_err = sum(1 for yi, wi in zip(y, wq) if yi * wi <= 0)
            if n_err == 0:
                knee_id = b
                break
        assert knee_id == 1
        id_rows.append(
            {
                "dim_n": n,
                "det": "1",
                "stored_info_bits": fano_info_bits(n, 0),
                "knee_bits": knee_id,
                "stored_bits_per_parameter_bit": round(n / (n * knee_id), 6),
            }
        )

        # 2. Non-axis-aligned special-orthogonal Householder family Q_4^(n/4) (n >= 4)
        if n >= 4:
            # Solve Q w = y => w = Q^T y blockwise
            w_house: list[Fraction] = []
            for k in range(0, n, 4):
                yb = y[k : k + 4]
                for j in range(4):
                    w_house.append(sum(q4[i][j] * yb[i] for i in range(4)))

            knee_h = None
            min_margin_h = None
            for b in BITS_SWEEP_MATRIX:
                wq = quantize_exact(w_house, b)
                margins = []
                for k in range(0, n, 4):
                    wb = wq[k : k + 4]
                    for i in range(4):
                        pred = sum(q4[i][j] * wb[j] for j in range(4))
                        margins.append(y[k + i] * pred)
                if all(mg > 0 for mg in margins):
                    knee_h = b
                    min_margin_h = min(margins)
                    break
            assert knee_h is not None and knee_h <= 3
            house_rows.append(
                {
                    "dim_n": n,
                    "det": "1",
                    "stored_info_bits": fano_info_bits(n, 0),
                    "knee_bits": knee_h,
                    "min_margin_at_knee": frac_str(min_margin_h),
                    "stored_bits_per_parameter_bit": round(n / (n * knee_h), 6),
                }
            )

    xs_id = [math.log2(r["dim_n"]) for r in id_rows]
    xs_h = [math.log2(r["dim_n"]) for r in house_rows]
    xs_h16 = [math.log2(r["dim_n"]) for r in house_rows if r["dim_n"] >= 16]
    ys_h16 = [r["knee_bits"] for r in house_rows if r["dim_n"] >= 16]
    return {
        "description": "Well-conditioned orthogonal controls (det = 1, away from V(det)) scaling stored info 2 -> 256 bits",
        "identity_orthogonal_rows": id_rows,
        "householder_special_orthogonal_rows": house_rows,
        "identity_knee_vs_log2n_slope": linear_slope(xs_id, [r["knee_bits"] for r in id_rows]),
        "householder_knee_vs_log2n_slope_all": linear_slope(xs_h, [r["knee_bits"] for r in house_rows]),
        "householder_knee_vs_log2n_slope_n_ge_16": linear_slope(xs_h16, ys_h16),
        "zero_precision_blowup_as_capacity_grows_128x": (
            max(r["knee_bits"] for r in id_rows) == 1
            and max(r["knee_bits"] for r in house_rows) <= 3
        ),
    }


def build_receipt() -> dict[str, object]:
    m1 = run_model1_bilinear_lora()
    m2 = run_model2_cgc_jacobian()
    m3 = run_model3_trilinear_border()
    m4 = run_model4_orthogonal_control()

    return {
        "status": "CGC02_EXACT_AUDIT_PASS",
        "protocol": "CGC-02 Precision-Conditioning Separation near Algebraic Exceptional Loci",
        "scope": {
            "source_only_exact_math_and_synthetic_controls": True,
            "qwen3_retraining_executed": False,
            "exact_rational_arithmetic_only": True,
            "frozen_adapter_bits_reference_runs": ["results/sweep-1", "results/deep-2", "results/deep-3"],
        },
        "m_sweep": list(M_SWEEP),
        "model1_bilinear_lora": m1,
        "model2_cgc_restricted_jacobian": m2,
        "model3_trilinear_border_rank": m3,
        "model4_orthogonal_negative_control": m4,
        "summary_scaling": {
            "model1_bilinear_lora_knee_slope_M_ge_2": m1["knee_vs_log2M_slope_M_ge_2"],
            "model1_stored_info_bits": 2.0,
            "model2_cgc_sign_repair_knee_slope_M_ge_2": m2["sign_knee_vs_log2M_slope_M_ge_2"],
            "model2_cgc_tol0p1_knee_slope_M_ge_2": m2["tol0p1_knee_vs_log2M_slope_M_ge_2"],
            "model3_trilinear_shared_scale_knee_slope_M_ge_2": m3["shared_scale_knee_vs_log2M_slope_M_ge_2"],
            "model3_trilinear_det_pos_knee_slope_all": m3["shared_scale_det_pos_vs_log2M_slope"],
            "model3_trilinear_per_factor_knee_slope_M_ge_4": m3["per_factor_knee_vs_log2M_slope_M_ge_4"],
            "model4_orthogonal_identity_knee_slope": m4["identity_knee_vs_log2n_slope"],
            "model4_orthogonal_householder_knee_slope_n_ge_16": m4["householder_knee_vs_log2n_slope_n_ge_16"],
            "model4_orthogonal_max_knee_bits": max(
                r["knee_bits"] for r in m4["householder_special_orthogonal_rows"]
            ),
        },
    }


def main() -> None:
    receipt = build_receipt()
    text = json.dumps(receipt, indent=2) + "\n"
    if sys.argv[1:] == ["--write"]:
        RECEIPT.write_text(text, encoding="utf-8", newline="\n")
    elif sys.argv[1:]:
        raise SystemExit("usage: python3 audit.py [--write]")
    sys.stdout.write(text)


if __name__ == "__main__":
    main()
