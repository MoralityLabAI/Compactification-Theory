"""NOR-10C: Exact Local Hyperbolic Saddle Geometry & 2nd-Order Stable-Manifold Jet
on the frozen 1,000-parameter RRC-25 trained GRU.

Pure Python 3.12 standard library (80-digit Decimal + exact rational interval
verification via `trained_gru_cert`), ensuring byte-identical cross-OS determinism
on Windows and Linux without BLAS/LAPACK drift.

Computes at the codimension-1 hyperbolic saddle s* on the separatrix Z:
  1. Exact fixed point s* (80-digit Decimal Newton + exact-rational interval residual).
  2. Exact analytical Jacobian J = DF(s*) and 3-tensor Hessian D^2 F(s*)
     (cross-checked against 80-digit central finite differences).
  3. Exact unstable eigenvalue mu_u, left unstable eigenvector v_u (v_u^T J = mu_u v_u^T),
     and right unstable eigenvector r_u (J r_u = mu_u r_u), canonically normalized with
     ||v_u||_2 = 1, v_u^T r_u = 1, and v_u^T (c_2 - c_1) > 0.
  4. Exact orthonormal Householder basis B (12 x 11) of the stable tangent space
     E^s = T_{s*} W^s(s*) = ker(v_u^T), restricted Jacobian J_s = B^T J B, and
     restricted Hessian H_s = B^T (sum_i v_{u,i} D^2 F_i(s*)) B.
  5. Exact 2nd-order invariant-manifold curvature matrix Q_s (11 x 11 symmetric)
     solving the discrete Sylvester / Lyapunov equation:
         mu_u Q_s - J_s^T Q_s J_s = -H_s
     via quadratically convergent Smith doubling (converges to < 1e-75 in 10 steps),
     so W^s(s*) = { s* + B w + xi r_u : xi = 1/2 w^T Q_s w + O(||w||^3) }.
  6. Exact 11 Euclidean principal curvatures kappa_1 <= ... <= kappa_11 of W^s(s*)
     at s* via cyclic Jacobi diagonalization of symmetric Q_s in 50-digit Decimal.
  7. Two zero-training, parameter-free geometric separatrix classifiers:
       - 1st-order tangent hyperplane:    phi_1(h) = v_u^T (h - s*)
       - 2nd-order curved manifold jet:   phi_2(h) = v_u^T (h - s*) - 1/2 y^T Q y
         where y = (h - s*) - phi_1(h) r_u in E^s and y^T Q y = (B^T y)^T Q_s (B^T y).
"""
from __future__ import annotations

from decimal import Decimal, localcontext
from fractions import Fraction as Q
import math
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
NOR01 = ROOT / "research" / "nor01_numerical_orbit_sketch"
for _d in (ROOT, NOR01):
    if str(_d) not in sys.path:
        sys.path.insert(0, str(_d))

from research.nor01_numerical_orbit_sketch import nor07_two_attractors as nor07
from research.nor01_numerical_orbit_sketch import trained_gru_cert as cert
from research.nor10b_separatrix_locus import separatrix_audit as nor10b

N = cert.N  # 12
M = N - 1   # 11 (codimension-1 stable tangent dimension)


def _dsig(x: Decimal) -> Decimal:
    return Decimal(1) / (Decimal(1) + (-x).exp())


def decimal_step_jac_hess(
    h: list[Decimal], weights: dict[str, list]
) -> tuple[list[Decimal], list[list[Decimal]], list[list[list[Decimal]]]]:
    """Compute exact (F(h), J(h), H_tensor(h)) in current Decimal context.
    H_tensor[i][j][k] = d^2 F_i / (dh_j dh_k).
    """
    whh = weights["hh"]
    bi = weights["bi"]
    bh = weights["bh"]
    zero = Decimal(0)
    one = Decimal(1)
    two = Decimal(2)

    vh = [
        bh[k] + sum((whh[k][j] * h[j] for j in range(N)), zero)
        for k in range(3 * N)
    ]
    out: list[Decimal] = []
    J = [[zero] * N for _ in range(N)]
    H = [[[zero] * N for _ in range(N)] for _ in range(N)]

    for i in range(N):
        r = _dsig(bi[i] + vh[i])
        z = _dsig(bi[N + i] + vh[N + i])
        nv = bi[2 * N + i] + r * vh[2 * N + i]
        t = two * _dsig(two * nv) - one
        out.append(z * h[i] + (one - z) * t)

        rp = r * (one - r)
        rpp = rp * (one - two * r)
        zp = z * (one - z)
        zpp = zp * (one - two * z)
        tp = one - t * t
        tpp = -two * t * tp

        dr = [rp * whh[i][j] for j in range(N)]
        dz = [zp * whh[N + i][j] for j in range(N)]
        du = [r * whh[2 * N + i][j] + vh[2 * N + i] * dr[j] for j in range(N)]
        dt = [tp * du[j] for j in range(N)]

        for j in range(N):
            J[i][j] = (z if i == j else zero) + (h[i] - t) * dz[j] + (one - z) * dt[j]

        for j in range(N):
            for k in range(N):
                d2r = rpp * whh[i][j] * whh[i][k]
                d2z = zpp * whh[N + i][j] * whh[N + i][k]
                d2u = (
                    dr[k] * whh[2 * N + i][j]
                    + dr[j] * whh[2 * N + i][k]
                    + vh[2 * N + i] * d2r
                )
                d2t = tpp * du[j] * du[k] + tp * d2u
                H[i][j][k] = (
                    (dz[k] if i == j else zero)
                    + (dz[j] if i == k else zero)
                    - dz[j] * dt[k]
                    - dz[k] * dt[j]
                    + (h[i] - t) * d2z
                    + (one - z) * d2t
                )
    return out, J, H


def _dec_dot(a: list[Decimal], b: list[Decimal]) -> Decimal:
    return sum((x * y for x, y in zip(a, b, strict=True)), Decimal(0))


def _dec_norm(v: list[Decimal]) -> Decimal:
    return _dec_dot(v, v).sqrt()


def _dec_mv(A: list[list[Decimal]], v: list[Decimal]) -> list[Decimal]:
    return [sum((row[j] * v[j] for j in range(len(v))), Decimal(0)) for row in A]


def _dec_matmul(A: list[list[Decimal]], B: list[list[Decimal]]) -> list[list[Decimal]]:
    rows = len(A)
    inner = len(B)
    cols = len(B[0])
    zero = Decimal(0)
    return [
        [sum((A[i][k] * B[k][j] for k in range(inner)), zero) for j in range(cols)]
        for i in range(rows)
    ]


def _dec_transpose(A: list[list[Decimal]]) -> list[list[Decimal]]:
    return [[A[j][i] for j in range(len(A))] for i in range(len(A[0]))]


def decimal_jacobi_eigh(
    sym_mat: list[list[Decimal]], max_sweeps: int = 40
) -> tuple[list[Decimal], list[list[Decimal]]]:
    """Deterministic cyclic Jacobi eigendecomposition of a real symmetric matrix
    in Decimal arithmetic. Returns (eigenvalues_sorted_asc, eigenvectors_as_columns)
    with canonical sign convention (largest-magnitude entry of each eigenvector > 0).
    """
    n = len(sym_mat)
    A = [row[:] for row in sym_mat]
    V = [[Decimal(1) if i == j else Decimal(0) for j in range(n)] for i in range(n)]
    zero = Decimal(0)
    one = Decimal(1)
    two = Decimal(2)
    tol = Decimal("1e-45")

    for _ in range(max_sweeps):
        max_off = zero
        for p in range(n):
            for q in range(p + 1, n):
                apq = abs(A[p][q])
                if apq > max_off:
                    max_off = apq
        if max_off < tol:
            break
        for p in range(n):
            for q in range(p + 1, n):
                apq = A[p][q]
                if abs(apq) < tol:
                    continue
                tau = (A[q][q] - A[p][p]) / (two * apq)
                if tau >= zero:
                    t = one / (tau + (one + tau * tau).sqrt())
                else:
                    t = -one / (-tau + (one + tau * tau).sqrt())
                c = one / (one + t * t).sqrt()
                s = t * c
                app = A[p][p]
                aqq = A[q][q]
                A[p][p] = app - t * apq
                A[q][q] = aqq + t * apq
                A[p][q] = zero
                A[q][p] = zero
                for r in range(n):
                    if r != p and r != q:
                        arp = A[r][p]
                        arq = A[r][q]
                        A[r][p] = c * arp - s * arq
                        A[p][r] = A[r][p]
                        A[r][q] = s * arp + c * arq
                        A[q][r] = A[r][q]
                for r in range(n):
                    vrp = V[r][p]
                    vrq = V[r][q]
                    V[r][p] = c * vrp - s * vrq
                    V[r][q] = s * vrp + c * vrq

    pairs = []
    for j in range(n):
        col = [V[i][j] for i in range(n)]
        # Canonicalize sign: entry of largest magnitude is strictly positive
        idx_max = max(range(n), key=lambda i: abs(col[i]))
        if col[idx_max] < zero:
            col = [-x for x in col]
        pairs.append((A[j][j], col))
    pairs.sort(key=lambda item: item[0])
    evals = [p[0] for p in pairs]
    evecs = [p[1] for p in pairs]  # list of column vectors
    return evals, evecs


def _shifted_inverse_eigenvector(
    A: list[list[Decimal]], mu_init: Decimal, v_init: list[Decimal]
) -> tuple[Decimal, list[Decimal]]:
    """Polish an isolated dominant eigenpair of A to 75+ Decimal digits via
    power warmup + shifted inverse iteration (avoiding exact zero pivots)."""
    v = v_init[:]
    mu = mu_init
    # Fixed tiny offset keeps smallest pivot ~1e-30 >> decimal_solve's 1e-50 guard
    # while gaining ~30 digits per linear solve -> 78+ digits in 3 solves.
    for offset in (Decimal("1e-12"), Decimal("1e-25"), Decimal("1e-30"), Decimal("1e-30")):
        shift = mu + offset
        M_mat = [
            [A[i][j] - (shift if i == j else Decimal(0)) for j in range(N)]
            for i in range(N)
        ]
        w = nor07.decimal_solve(M_mat, v)
        nw = _dec_norm(w)
        v = [x / nw for x in w]
        Av = _dec_mv(A, v)
        mu = _dec_dot(v, Av)
        res = _dec_norm([Av[i] - mu * v[i] for i in range(N)])
        if res < Decimal("1e-76"):
            break
    return mu, v


def compute_saddle_geometry(sys_data: dict, verify_fd_hessian: bool = True) -> dict:
    """Compute exact 80-digit local geometry of the hyperbolic saddle s* on the
    frozen RRC-25 GRU, including exact right/left unstable eigenvectors, 11D
    stable tangent basis, exact 2nd-order Sylvester curvature tensor Q_s,
    11 Euclidean principal curvatures, and nonlinear 1-step invariance checks.
    """
    s_dict = sys_data["checkpoint"]["state_dict"]

    with localcontext() as ctx:
        ctx.prec = 80
        weights = {
            "hh": [[Decimal(str(x)) for x in row] for row in s_dict["rnn.weight_hh_l0"]],
            "bi": [Decimal(str(x)) for x in s_dict["rnn.bias_ih_l0"]],
            "bh": [Decimal(str(x)) for x in s_dict["rnn.bias_hh_l0"]],
        }
        hd = [Decimal(x) for x in nor10b.SADDLE_SEED]
        for _ in range(15):
            y, J = nor07.decimal_step_and_jacobian(hd, weights)
            f = [v - x for v, x in zip(y, hd, strict=True)]
            if max(map(abs, f)) < Decimal("1e-65"):
                break
            M_mat = [[J[i][j] - (1 if i == j else 0) for j in range(N)] for i in range(N)]
            delta = nor07.decimal_solve(M_mat, [-x for x in f])
            hd = [x + dx for x, dx in zip(hd, delta, strict=True)]

        y, J, H_tensor = decimal_step_jac_hess(hd, weights)
        newton_res = max(abs(v - x) for v, x in zip(y, hd, strict=True))
        if newton_res >= Decimal("1e-60"):
            raise AssertionError(f"Saddle Newton failed to converge: {newton_res}")

        s_literals = [format(x.quantize(Decimal("1e-55")), "f") for x in hd]

        # Optional 80-digit central finite-difference Hessian verification
        fd_hess_max_err = None
        if verify_fd_hessian:
            eps = Decimal("1e-25")
            max_err = Decimal(0)
            for k in range(N):
                hp = hd[:]
                hm = hd[:]
                hp[k] += eps
                hm[k] -= eps
                _, Jp = nor07.decimal_step_and_jacobian(hp, weights)
                _, Jm = nor07.decimal_step_and_jacobian(hm, weights)
                for i in range(N):
                    for j in range(N):
                        fd = (Jp[i][j] - Jm[i][j]) / (Decimal(2) * eps)
                        err = abs(fd - H_tensor[i][j][k])
                        if err > max_err:
                            max_err = err
            if max_err >= Decimal("1e-45"):
                raise AssertionError(f"Hessian FD mismatch: {max_err}")
            fd_hess_max_err = f"{max_err:.3e}"

        # Fast power warmup (60 steps) + shifted inverse iteration polish -> < 1e-75 residual
        ru = [Decimal(1)] * N
        for _ in range(60):
            ru = _dec_mv(J, ru)
            nr = _dec_norm(ru)
            ru = [x / nr for x in ru]
        mu_u = _dec_dot(ru, _dec_mv(J, ru))
        mu_u, ru = _shifted_inverse_eigenvector(J, mu_u, ru)

        Jt = _dec_transpose(J)
        vu = [Decimal(1)] * N
        for _ in range(60):
            vu = _dec_mv(Jt, vu)
            nv = _dec_norm(vu)
            vu = [x / nv for x in vu]
        mu_l = _dec_dot(vu, _dec_mv(Jt, vu))
        mu_l, vu = _shifted_inverse_eigenvector(Jt, mu_l, vu)

        # Canonical normalization:
        #   ||v_u||_2 = 1,  v_u^T (c_2 - c_1) > 0,  v_u^T r_u = 1.
        # Under this normalization, phi_1(h) = v_u^T (h - s*) is the exact signed
        # Euclidean perpendicular distance to T_{s*} W^s(s*), and Q_s is the exact
        # second fundamental form (shape operator) whose eigenvalues are the
        # Euclidean principal curvatures of W^s(s*) at s*.
        c1_d = [Decimal(x.numerator) / Decimal(x.denominator) for x in sys_data["c1_q"]]
        c2_d = [Decimal(x.numerator) / Decimal(x.denominator) for x in sys_data["c2_q"]]
        diff_c = [b - a for a, b in zip(c1_d, c2_d, strict=True)]
        if _dec_dot(vu, diff_c) < 0:
            vu = [-x for x in vu]
        vu_nrm = _dec_norm(vu)
        vu = [x / vu_nrm for x in vu]
        vu_dot_ru = _dec_dot(vu, ru)
        ru = [x / vu_dot_ru for x in ru]

        ru_res = _dec_norm([a - mu_u * b for a, b in zip(_dec_mv(J, ru), ru, strict=True)])
        vu_res = _dec_norm([a - mu_u * b for a, b in zip(_dec_mv(Jt, vu), vu, strict=True)])
        if ru_res >= Decimal("1e-70") or vu_res >= Decimal("1e-70"):
            raise AssertionError(f"Unstable eigenpair residual too large: {ru_res}, {vu_res}")

        ru_norm = _dec_norm(ru)
        non_norm_angle_deg = math.degrees(math.acos(float(Decimal(1) / ru_norm)))
        phi1_c1 = _dec_dot(vu, [a - b for a, b in zip(c1_d, hd, strict=True)])
        phi1_c2 = _dec_dot(vu, [a - b for a, b in zip(c2_d, hd, strict=True)])
        assert phi1_c1 < 0 and phi1_c2 > 0

        # Exact Householder orthonormal basis B (11 columns of len 12) for E^s = ker(v_u^T)
        sign0 = Decimal(1) if vu[0] >= 0 else Decimal(-1)
        hv = vu[:]
        hv[0] += sign0
        hv_sq = _dec_dot(hv, hv)
        B_cols: list[list[Decimal]] = []
        for col in range(1, N):
            sc = Decimal(2) * hv[col] / hv_sq
            vec = [
                (-sc * hv[row]) + (Decimal(1) if row == col else Decimal(0))
                for row in range(N)
            ]
            B_cols.append(vec)

        basis_orth_err = max(abs(_dec_dot(vu, b)) for b in B_cols)
        basis_eye_err = max(
            abs(_dec_dot(B_cols[a], B_cols[b]) - (Decimal(1) if a == b else Decimal(0)))
            for a in range(M)
            for b in range(M)
        )
        assert basis_orth_err < Decimal("1e-75") and basis_eye_err < Decimal("1e-75")

        # Restricted Jacobian J_s = B^T J B (11 x 11) and restricted Hessian H_s = B^T H B
        JB_cols = [_dec_mv(J, b) for b in B_cols]
        Js = [[_dec_dot(B_cols[a], JB_cols[b]) for b in range(M)] for a in range(M)]

        H_amb = [
            [
                sum((vu[i] * H_tensor[i][j][k] for i in range(N)), Decimal(0))
                for k in range(N)
            ]
            for j in range(N)
        ]
        HB_cols = [_dec_mv(H_amb, b) for b in B_cols]
        Hs = [[_dec_dot(B_cols[a], HB_cols[b]) for b in range(M)] for a in range(M)]

        # Solve discrete Sylvester equation:  mu_u * Q_s - J_s^T * Q_s * J_s = -H_s
        # Equivalently:  J_s^T Q_s J_s - mu_u Q_s = H_s
        # Derivation: on W^s(s*), xi = 1/2 w^T Q_s w + O(||w||^3), w' = J_s w + O(||w||^2),
        # xi' = mu_u xi + 1/2 w^T H_s w + O(||w||^3) = 1/2 w'^T Q_s w' + O(||w||^3)
        #     => mu_u Q_s + H_s = J_s^T Q_s J_s  =>  mu_u Q_s - J_s^T Q_s J_s = -H_s.
        # Uniquely solvable because mu_u = 1.6132 > rho(J_s)^2 = 0.9344.
        # Smith doubling converges quadratically in 10 steps!
        inv_sqrt_mu = Decimal(1) / mu_u.sqrt()
        A_sm = [[Js[i][j] * inv_sqrt_mu for j in range(M)] for i in range(M)]
        X_sm = [[-Hs[i][j] / mu_u for j in range(M)] for i in range(M)]
        smith_iters = 0
        for it in range(1, 16):
            AtXA = _dec_matmul(_dec_matmul(_dec_transpose(A_sm), X_sm), A_sm)
            X_sm = [[X_sm[i][j] + AtXA[i][j] for j in range(M)] for i in range(M)]
            A_sm = _dec_matmul(A_sm, A_sm)
            smith_iters = it
            if max(abs(A_sm[i][j]) for i in range(M) for j in range(M)) < Decimal("1e-70"):
                break
        Qs = X_sm

        JsT_Qs_Js = _dec_matmul(_dec_matmul(_dec_transpose(Js), Qs), Js)
        sylv_res = max(
            abs(mu_u * Qs[i][j] - JsT_Qs_Js[i][j] + Hs[i][j])
            for i in range(M)
            for j in range(M)
        )
        sym_err = max(abs(Qs[i][j] - Qs[j][i]) for i in range(M) for j in range(M))
        if sylv_res >= Decimal("1e-70") or sym_err >= Decimal("1e-70"):
            raise AssertionError(f"Sylvester solver residual too large: {sylv_res}, {sym_err}")

        # Exact 11 Euclidean principal curvatures via 50-digit cyclic Jacobi on Q_s
        with localcontext() as jctx:
            jctx.prec = 55
            Qs_55 = [[+Qs[i][j] for j in range(M)] for i in range(M)]
            kappas_d, kvecs_d = decimal_jacobi_eigh(Qs_55)
            # Verify eigendecomposition residuals
            jacobi_res = Decimal(0)
            for idx_k in range(M):
                kv = kvecs_d[idx_k]
                Qkv = _dec_mv(Qs_55, kv)
                err_k = _dec_norm(
                    [Qkv[r] - kappas_d[idx_k] * kv[r] for r in range(M)]
                )
                if err_k > jacobi_res:
                    jacobi_res = err_k
            assert jacobi_res < Decimal("1e-42")

        # Principal curvature summary & max-curvature unit tangent eigenvector v_curv
        max_abs_idx = max(range(M), key=lambda idx_k: abs(kappas_d[idx_k]))
        max_kappa_d = kappas_d[max_abs_idx]
        max_abs_kappa_d = abs(max_kappa_d)
        curv_radius_d = Decimal(1) / max_abs_kappa_d
        frob_q_d = sum((Qs[i][j] * Qs[i][j] for i in range(M) for j in range(M)), Decimal(0)).sqrt()

        v_curv_w = kvecs_d[max_abs_idx]
        v_curv_12 = [
            sum((B_cols[a][r] * v_curv_w[a] for a in range(M)), Decimal(0))
            for r in range(N)
        ]

        # Direct nonlinear 1-step invariance check on the actual frozen GRU map F(h)!
        # Demonstrates O(||y||^2) drift of tangent plane vs O(||y||^3) drift of 2nd-order jet.
        def _phi1_dec(hvec: list[Decimal]) -> Decimal:
            return _dec_dot(vu, [hvec[r] - hd[r] for r in range(N)])

        def _phi2_dec(hvec: list[Decimal]) -> Decimal:
            dvec = [hvec[r] - hd[r] for r in range(N)]
            xi = _dec_dot(vu, dvec)
            yvec = [dvec[r] - xi * ru[r] for r in range(N)]
            wvec = [_dec_dot(B_cols[a], yvec) for a in range(M)]
            Qw = _dec_mv(Qs, wvec)
            return xi - Decimal("0.5") * _dec_dot(wvec, Qw)

        invariance_checks = []
        w_dir = [Decimal((i % 3) - 1) for i in range(M)]
        w_dir_nrm = _dec_norm(w_dir)
        w_unit = [x / w_dir_nrm for x in w_dir]
        y_unit = [
            sum((B_cols[a][r] * w_unit[a] for a in range(M)), Decimal(0))
            for r in range(N)
        ]
        quad_unit = Decimal("0.5") * _dec_dot(w_unit, _dec_mv(Qs, w_unit))

        for scale_exp in (3, 4, 5):
            eps_y = Decimal(10) ** (-scale_exp)
            h_lin = [hd[r] + eps_y * y_unit[r] for r in range(N)]
            h_quad = [
                hd[r] + eps_y * y_unit[r] + (eps_y * eps_y * quad_unit) * ru[r]
                for r in range(N)
            ]
            Fh_lin, _ = nor07.decimal_step_and_jacobian(h_lin, weights)
            Fh_quad, _ = nor07.decimal_step_and_jacobian(h_quad, weights)
            d1 = abs(_phi1_dec(Fh_lin))
            d2 = abs(_phi2_dec(Fh_quad))
            ratio = d1 / d2
            invariance_checks.append(
                {
                    "tangent_radius_exp": -scale_exp,
                    "tangent_radius": float(eps_y),
                    "phi1_one_step_drift": float(f"{d1:.6e}"),
                    "phi2_one_step_drift": float(f"{d2:.6e}"),
                    "drift_reduction_factor": round(float(ratio), 1),
                }
            )

        # Dominant stable spectral radius of J_s via power iteration in 50-digit Decimal
        # (confirms mu_u = 1.6132 > rho(J_s)^2 = 0.9344 directly in Decimal)
        vs = [Decimal(1)] * M
        for _ in range(250):
            vs = _dec_mv(Js, vs)
            nvs = _dec_norm(vs)
            vs = [x / nvs for x in vs]
        lambda_s1 = abs(_dec_dot(vs, _dec_mv(Js, vs)))
        sylvester_contraction_ratio = (lambda_s1 * lambda_s1) / mu_u
        assert sylvester_contraction_ratio < Decimal("0.6")

        # Export exact FP64 tuples derived directly from 80-digit Decimal values
        s_f = tuple(float(x) for x in hd)
        vu_f = tuple(float(x) for x in vu)
        ru_f = tuple(float(x) for x in ru)
        B_cols_f = tuple(tuple(float(x) for x in col) for col in B_cols)
        Qs_f = tuple(tuple(float(x) for x in row) for row in Qs)
        v_curv_f = tuple(float(x) for x in v_curv_12)
        mu_u_f = float(mu_u)
        theo_slope_f = math.log(2.0) / math.log(mu_u_f)

    # Independent exact-rational 32-digit interval residual verification via trained_gru_cert
    s_q = tuple(Q(x) for x in s_literals)
    s_img = cert.gates(sys_data["weights_q"], [cert.Interval.point(x) for x in s_q])[0]
    res_sq = sum(
        (max(abs(z.lo - c), abs(z.hi - c)) ** 2 for z, c in zip(s_img, s_q, strict=True)),
        Q(0),
    )
    exact_res_upper = cert.sqrt_upper(res_sq)
    assert exact_res_upper < Q(1, 10**29)

    return {
        # Runtime FP64 operators (not serialized verbatim when redundant)
        "runtime": {
            "s_f": s_f,
            "vu_f": vu_f,
            "ru_f": ru_f,
            "B_cols_f": B_cols_f,
            "Qs_f": Qs_f,
            "v_curv_f": v_curv_f,
            "mu_u_f": mu_u_f,
            "max_kappa_f": float(max_kappa_d),
            "theo_slope_f": theo_slope_f,
        },
        # Deterministic JSON-serializable geometry receipt (derived from Decimal)
        "summary": {
            "normalization": "||v_u||_2 = 1, v_u^T r_u = 1, v_u^T (c_2 - c_1) > 0",
            "sylvester_equation": "mu_u Q_s - J_s^T Q_s J_s = -H_s (equivalently J_s^T Q_s J_s - mu_u Q_s = H_s)",
            "exact_rational_one_step_residual_upper_fraction": str(exact_res_upper),
            "exact_rational_one_step_residual_upper_float": float(exact_res_upper),
            "newton_80digit_residual": f"{newton_res:.3e}",
            "hessian_80digit_fd_max_error": fd_hess_max_err,
            "mu_u": round(mu_u_f, 9),
            "theoretical_steps_per_bit": round(theo_slope_f, 6),
            "right_eigenvector_residual": f"{ru_res:.3e}",
            "left_eigenvector_residual": f"{vu_res:.3e}",
            "ru_norm_under_unit_vu": round(float(ru_norm), 6),
            "non_normality_angle_deg": round(non_norm_angle_deg, 4),
            "phi1_at_c1": round(float(phi1_c1), 6),
            "phi1_at_c2": round(float(phi1_c2), 6),
            "dominant_stable_eigenvalue_abs": round(float(lambda_s1), 6),
            "sylvester_contraction_ratio_rho2_over_mu": round(
                float(sylvester_contraction_ratio), 6
            ),
            "smith_doubling_iterations": smith_iters,
            "sylvester_residual": f"{sylv_res:.3e}",
            "sylvester_symmetry_error": f"{sym_err:.3e}",
            "jacobi_eigh_residual": f"{jacobi_res:.3e}",
            "principal_curvatures_sorted": [round(float(k), 6) for k in kappas_d],
            "max_abs_principal_curvature": round(float(max_abs_kappa_d), 6),
            "max_curvature_signed": round(float(max_kappa_d), 6),
            "local_curvature_radius_1_over_kmax": round(float(curv_radius_d), 6),
            "frobenius_norm_Q_s": round(float(frob_q_d), 6),
            "saddle_center_f_rounded": [round(x, 8) for x in s_f],
            "v_u_rounded": [round(x, 8) for x in vu_f],
            "r_u_rounded": [round(x, 8) for x in ru_f],
            "max_curvature_tangent_dir_rounded": [round(x, 8) for x in v_curv_f],
            "nonlinear_invariance_checks": invariance_checks,
        },
    }


def eval_geometric_classifiers(
    h: list[float] | tuple[float, ...], runtime: dict
) -> tuple[float, float, float, float]:
    """Evaluate zero-training geometric separatrix classifiers at state h in R^12.

    Returns (phi_1, phi_2, y_norm, quad_term) where:
      - phi_1(h) = v_u^T (h - s*)               (1st-order tangent hyperplane)
      - y        = (h - s*) - phi_1(h) * r_u    (projection onto E^s = ker(v_u^T))
      - w        = B^T y in R^11                (orthonormal tangent coordinates)
      - quad     = 1/2 w^T Q_s w                (2nd-order stable-manifold graph height)
      - phi_2(h) = phi_1(h) - quad              (2nd-order curved stable-manifold jet)
    """
    fsum = math.fsum
    s_f = runtime["s_f"]
    vu_f = runtime["vu_f"]
    ru_f = runtime["ru_f"]
    B_cols = runtime["B_cols_f"]
    Qs = runtime["Qs_f"]

    d = [h[i] - s_f[i] for i in range(N)]
    xi = fsum(vu_f[i] * d[i] for i in range(N))
    y = [d[i] - xi * ru_f[i] for i in range(N)]
    w = [fsum(B_cols[a][i] * y[i] for i in range(N)) for a in range(M)]
    y_norm = math.sqrt(fsum(x * x for x in w))
    quad = 0.5 * fsum(
        w[a] * fsum(Qs[a][b] * w[b] for b in range(M)) for a in range(M)
    )
    return xi, xi - quad, y_norm, quad
