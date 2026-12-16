"""NOR-10B: Multi-Basin Separatrix Exceptional-Locus (Z, B) Stitching on the
frozen 1,000-parameter RRC-25 trained GRU.

Reuses the exact frozen RRC-25 checkpoint and the two independently certified
NOR-04/07/08 attracting fixed-point balls from
`research/nor01_numerical_orbit_sketch/` without retraining or altering weights.

Clearly separates two evidence tiers:
  1. `exact_rational_interval`: outward-rounded 32-digit rational Taylor/interval
     verification (using `trained_gru_cert`) of:
       - four 12D outer balls strictly outside B1 and B2 along the c1->c2 chord
         (L1, L2 -> B1; R1, R2 -> B2), plus exact-rational core chord segments,
       - frozen source-locked NOR-06B (`signed` -> B1 @ T=1308) and NOR-08B
         (`squared` -> B2 @ T=660) natural-source captures,
       - exact-rational 1-step residual of the codimension-1 hyperbolic saddle s*,
       - exact finite-join (U1 u U2, max(B1, B2)) algebra & 1-bit all-depth bounds.
  2. `fp64_diagnostic`: deterministic FP64 bisection (width 2^-40 << 2^-20) and
     logarithmic entry-time blowup profiling across four 1D chord slices
     (`c1_to_c2`, `signed_to_squared`, `c1_to_squared`, `signed_to_c2`), plus
     deflated Jacobian spectral diagnostics at the saddle s* and a diagnostic
     outer-segment stitch excluding a width-2^-20 tube Z_tube.

Scope boundary: certifies local 12D balls, frozen natural sources, and 1D chord
diagnostics of the zero-input real-analytic RRC-25 GRU; does NOT certify the full
11D global separatrix manifold or claim native RRC-25 task accuracy improvements.
"""
from __future__ import annotations

import argparse
from decimal import Decimal, localcontext
from fractions import Fraction as Q
from hashlib import sha256
import json
import math
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
NOR01 = ROOT / "research" / "nor01_numerical_orbit_sketch"
NOR01_RESULTS = NOR01 / "results"
for _dir in (ROOT, NOR01):
    if str(_dir) not in sys.path:
        sys.path.insert(0, str(_dir))

from research.rrc_compactification import bench25
from research.nor01_numerical_orbit_sketch import trained_gru_cert as cert
from research.nor01_numerical_orbit_sketch import nor06_basin_survey as survey
from research.nor01_numerical_orbit_sketch import nor07_two_attractors as nor07
from research.nor01_numerical_orbit_sketch import nor08_cross_basin as cross_basin
from research.nor01_numerical_orbit_sketch import nor08_squared_capture as cap2
from research.nor01_numerical_orbit_sketch import nor09_dual_history as nor09
from research.nor01_numerical_orbit_sketch import nor10_binary_terminal as nor10
from research.nor01_numerical_orbit_sketch.invariant_ball import (
    CENTER as FIRST_CENTER_Q,
    RADIUS as FIRST_RADIUS_Q,
)

EXPECTED_CK_SHA = "54f225f2a61c52fee5a740576eaab3bcbc5280a595fc1ac1ac115ec8ac26c41b"
RECEIPT_FILE = HERE / "receipt.json"
BISECT_BITS = 40
TUBE_HALF_EXP = 21  # full excluded tube width = 2 * 2^-21 = 2^-20
BLOWUP_EXPONENTS = (2, 4, 6, 8, 10, 12, 16, 20, 24, 28, 32, 36)
MACRO_RADIUS = 0.1
N = cert.N

# Deterministic 16-decimal candidate seed near the separatrix saddle s*
# (discovered from the 42-step zero-input orbit at the c1->c2 crossing;
# used solely as the starting point for independent 80-digit Decimal Newton
# refinement and exact-rational interval residual verification).
SADDLE_SEED = (
    "-0.5681214658586991",
    "0.8582508190793409",
    "0.3670794878641658",
    "0.4511483997496941",
    "0.5063249899929384",
    "-0.6983954240345298",
    "0.5222754852233860",
    "0.2723335929781674",
    "0.7430875657747319",
    "0.2527323723717853",
    "-0.6464609426958953",
    "-0.6207297807909045",
)


def load_locked_system() -> dict:
    models, digests = bench25.checkpoints()
    ck = models["recurrent"]
    if ck["parameters"] != 1000 or digests["recurrent"] != EXPECTED_CK_SHA:
        raise AssertionError("Frozen RRC-25 recurrent checkpoint mismatch")

    c2_q, r2_q, k2_q, res2_q = cap2.frozen_second_basin()
    first_json = json.loads((NOR01_RESULTS / "nor04_invariant_ball.json").read_text(encoding="utf-8"))
    second_json = json.loads((NOR01_RESULTS / "nor08_expanded_second_ball.json").read_text(encoding="utf-8"))
    signed_json = json.loads((NOR01_RESULTS / "nor06_certified_capture_summary.json").read_text(encoding="utf-8"))
    dual_json = json.loads((NOR01_RESULTS / "nor08_dual_source_capture.json").read_text(encoding="utf-8"))

    assert first_json["checkpoint_sha256"] == EXPECTED_CK_SHA
    assert second_json["trained_checkpoint_sha256"] == EXPECTED_CK_SHA
    assert signed_json["original_checkpoint_sha256"] == EXPECTED_CK_SHA
    assert dual_json["original_trained_checkpoint_sha256"] == EXPECTED_CK_SHA

    k1_12_q = Q(first_json["operator_upper_fraction"])
    res1_q = Q(first_json["center_residual_upper_fraction"])
    assert FIRST_RADIUS_Q == Q(first_json["radius_fraction"]) == Q(1, 10**11)
    assert r2_q == Q(1, 10**6)
    assert 0 < k1_12_q < 1 and 0 < k2_q < 1

    # Exact rational inter-center distance upper/lower bracket (NOR-10 quantizer)
    gap_q = nor10.center_gap_interval()
    cross_q = cross_basin.audit()

    s = ck["state_dict"]
    whh = tuple(tuple(float(v) for v in row) for row in s["rnn.weight_hh_l0"])
    bih = tuple(float(v) for v in s["rnn.bias_ih_l0"])
    bhh = tuple(float(v) for v in s["rnn.bias_hh_l0"])

    cases = {c.family: c for c in survey.public_cases()}
    h_signed, parity_signed, _ = survey.prefix_hidden(cases["signed"], ck)
    h_squared, parity_squared, _ = survey.prefix_hidden(cases["squared"], ck)
    assert parity_signed < 1e-11 and parity_squared < 1e-11

    return {
        "checkpoint": ck,
        "checkpoint_sha256": EXPECTED_CK_SHA,
        "weights_q": cert.get_weights(ck),
        "whh": whh,
        "bih": bih,
        "bhh": bhh,
        "c1_q": FIRST_CENTER_Q,
        "c2_q": c2_q,
        "c1_f": tuple(float(x) for x in FIRST_CENTER_Q),
        "c2_f": tuple(float(x) for x in c2_q),
        "r1_q": FIRST_RADIUS_Q,
        "r2_q": r2_q,
        "k1_12_q": k1_12_q,
        "k1_24_q": k1_12_q * k1_12_q,
        "k2_24_q": k2_q,
        "res1_q": res1_q,
        "res2_q": res2_q,
        "gap_interval": gap_q,
        "cross_basin": cross_q,
        "h_signed_f": tuple(float(x) for x in h_signed),
        "h_squared_f": tuple(float(x) for x in h_squared),
        "signed_summary": signed_json["signed"],
        "squared_summary": dual_json["second_natural_source"],
    }


def fp64_zero_step(h: list[float] | tuple[float, ...], sys_data: dict) -> list[float]:
    whh = sys_data["whh"]
    bih = sys_data["bih"]
    bhh = sys_data["bhh"]
    exp = math.exp
    tanh = math.tanh
    fsum = math.fsum
    v = [bhh[k] + fsum(whh[k][j] * h[j] for j in range(N)) for k in range(3 * N)]
    out = []
    for i in range(N):
        r = 1.0 / (1.0 + exp(-(bih[i] + v[i])))
        z = 1.0 / (1.0 + exp(-(bih[N + i] + v[N + i])))
        cand = tanh(bih[2 * N + i] + r * v[2 * N + i])
        out.append(z * h[i] + (1.0 - z) * cand)
    return out


def dist_f(a: list[float] | tuple[float, ...], b: list[float] | tuple[float, ...]) -> float:
    return math.sqrt(math.fsum((x - y) ** 2 for x, y in zip(a, b, strict=True)))


def interp_f(
    a: tuple[float, ...], b: tuple[float, ...], lam: float
) -> list[float]:
    return [(1.0 - lam) * x + lam * y for x, y in zip(a, b, strict=True)]


def classify_macro_fp64(
    h: list[float] | tuple[float, ...], sys_data: dict, max_steps: int = 500
) -> tuple[int, int]:
    c1, c2 = sys_data["c1_f"], sys_data["c2_f"]
    cur = list(h)
    for t in range(max_steps + 1):
        if dist_f(cur, c1) <= MACRO_RADIUS:
            return 1, t
        if dist_f(cur, c2) <= MACRO_RADIUS:
            return 2, t
        cur = fp64_zero_step(cur, sys_data)
    return 0, max_steps


def trace_orbit_fp64(
    h: list[float] | tuple[float, ...],
    sys_data: dict,
    saddle_f: tuple[float, ...] | None = None,
    max_steps: int = 3000,
) -> dict:
    c1, c2 = sys_data["c1_f"], sys_data["c2_f"]
    r1, r2 = float(sys_data["r1_q"]), float(sys_data["r2_q"])
    cur = list(h)
    t_macro = None
    b_macro = 0
    min_saddle = float("inf")
    min_saddle_t = -1
    for t in range(max_steps + 1):
        d1 = dist_f(cur, c1)
        d2 = dist_f(cur, c2)
        if saddle_f is not None:
            ds = dist_f(cur, saddle_f)
            if ds < min_saddle:
                min_saddle = ds
                min_saddle_t = t
        if t_macro is None:
            if d1 <= MACRO_RADIUS:
                t_macro, b_macro = t, 1
            elif d2 <= MACRO_RADIUS:
                t_macro, b_macro = t, 2
        if d1 <= r1:
            return {
                "basin": 1,
                "t_ball": t,
                "t_macro": t_macro if t_macro is not None else t,
                "b_macro": b_macro if b_macro else 1,
                "final_dist": float(f"{d1:.6e}"),
                "min_saddle_dist": round(min_saddle, 6) if saddle_f is not None else None,
                "min_saddle_step": min_saddle_t if saddle_f is not None else None,
            }
        if d2 <= r2:
            return {
                "basin": 2,
                "t_ball": t,
                "t_macro": t_macro if t_macro is not None else t,
                "b_macro": b_macro if b_macro else 2,
                "final_dist": float(f"{d2:.6e}"),
                "min_saddle_dist": round(min_saddle, 6) if saddle_f is not None else None,
                "min_saddle_step": min_saddle_t if saddle_f is not None else None,
            }
        cur = fp64_zero_step(cur, sys_data)
    return {
        "basin": 0,
        "t_ball": max_steps,
        "t_macro": t_macro,
        "b_macro": b_macro,
        "final_dist": float(f"{min(dist_f(cur, c1), dist_f(cur, c2)):.6e}"),
        "min_saddle_dist": round(min_saddle, 6) if saddle_f is not None else None,
        "min_saddle_step": min_saddle_t if saddle_f is not None else None,
    }


def dyadic_bisect_chord(
    a: tuple[float, ...],
    b: tuple[float, ...],
    sys_data: dict,
    bits: int = BISECT_BITS,
) -> tuple[int, int, int]:
    """Exact dyadic integer bisection returning (num_lo, num_hi, bits) where
    lambda_lo = num_lo / 2^bits is in Basin 1 and lambda_hi = num_hi / 2^bits
    is in Basin 2, with num_hi == num_lo + 1."""
    b0, _ = classify_macro_fp64(a, sys_data)
    b1, _ = classify_macro_fp64(b, sys_data)
    if b0 != 1 or b1 != 2:
        raise AssertionError(f"Chord endpoints must straddle basins 1 and 2, got ({b0}, {b1})")
    lo_num = 0
    hi_num = 1
    for depth in range(1, bits + 1):
        lo_num *= 2
        hi_num *= 2
        mid_num = (lo_num + hi_num) // 2
        lam = mid_num / (1 << depth)
        bm, _ = classify_macro_fp64(interp_f(a, b, lam), sys_data, max_steps=600)
        if bm == 1:
            lo_num = mid_num
        elif bm == 2:
            hi_num = mid_num
        else:
            raise AssertionError(f"Unresolved midpoint at depth {depth}: lam={lam}")
    assert hi_num - lo_num == 1
    return lo_num, hi_num, bits


def characterize_saddle(sys_data: dict) -> dict:
    """Locate the codimension-1 hyperbolic saddle fixed point s* on the separatrix,
    certify its 1-step residual in exact rational arithmetic, and estimate its
    unstable eigenvalue mu_u and stable spectral radius via deflated power iteration."""
    s = sys_data["checkpoint"]["state_dict"]

    with localcontext() as ctx:
        ctx.prec = 80
        weights_dec = {
            "hh": [[Decimal(str(x)) for x in row] for row in s["rnn.weight_hh_l0"]],
            "bi": [Decimal(str(x)) for x in s["rnn.bias_ih_l0"]],
            "bh": [Decimal(str(x)) for x in s["rnn.bias_hh_l0"]],
        }
        hd = [Decimal(x) for x in SADDLE_SEED]
        newton_residuals = []
        for _ in range(12):
            y, J = nor07.decimal_step_and_jacobian(hd, weights_dec)
            f = [v - x for v, x in zip(y, hd, strict=True)]
            res = max(map(abs, f))
            newton_residuals.append(f"{res:.3e}")
            if res < Decimal("1e-65"):
                break
            M = [[J[i][j] - (1 if i == j else 0) for j in range(N)] for i in range(N)]
            delta = nor07.decimal_solve(M, [-x for x in f])
            hd = [x + dx for x, dx in zip(hd, delta, strict=True)]
        y, J = nor07.decimal_step_and_jacobian(hd, weights_dec)
        final_res = max(abs(v - x) for v, x in zip(y, hd, strict=True))
        if final_res >= Decimal("1e-60"):
            raise AssertionError(f"Saddle Newton did not converge: {final_res}")
        s_literals = [format(x.quantize(Decimal("1e-55")), "f") for x in hd]
        Jf = [[float(J[i][j]) for j in range(N)] for i in range(N)]

    # Exact-rational 1-step residual verification using trained_gru_cert
    s_q = tuple(Q(x) for x in s_literals)
    s_img = cert.gates(sys_data["weights_q"], [cert.Interval.point(x) for x in s_q])[0]
    res_sq = sum(
        (max(abs(z.lo - c), abs(z.hi - c)) ** 2 for z, c in zip(s_img, s_q, strict=True)),
        Q(0),
    )
    exact_res_upper = cert.sqrt_upper(res_sq)
    assert exact_res_upper < Q(1, 10**29)

    # FP64 Jacobian spectral diagnostic: dominant right/left eigenvector + Hotelling deflation
    def matvec(A, vec):
        return [math.fsum(A[i][j] * vec[j] for j in range(N)) for i in range(N)]

    def norm2(vec):
        return math.sqrt(math.fsum(x * x for x in vec))

    u = [1.0] * N
    for _ in range(250):
        u = matvec(Jf, u)
        nrm = norm2(u)
        u = [x / nrm for x in u]
    mu_u = math.fsum(u[i] * matvec(Jf, u)[i] for i in range(N))
    assert mu_u > 1.5

    Jt = [[Jf[j][i] for j in range(N)] for i in range(N)]
    w = [1.0] * N
    for _ in range(250):
        w = matvec(Jt, w)
        nrm = norm2(w)
        w = [x / nrm for x in w]
    wu = math.fsum(w[i] * u[i] for i in range(N))
    J_def = [[Jf[i][j] - mu_u * u[i] * w[j] / wu for j in range(N)] for i in range(N)]

    v = [1.0 / math.sqrt(N)] * N
    proj = math.fsum(w[j] * v[j] for j in range(N)) / wu
    v = [v[i] - proj * u[i] for i in range(N)]
    tail_ratios = []
    for k in range(1, 221):
        vn = matvec(J_def, v)
        nrm = norm2(vn)
        if k >= 200:
            tail_ratios.append(nrm)
        v = [x / nrm for x in vn]
    rho_stable = sum(tail_ratios) / len(tail_ratios)
    assert rho_stable < 1.0

    s_f = tuple(float(x) for x in s_literals)
    return {
        "saddle_center_decimals": s_literals,
        "saddle_center_f": s_f,
        "newton_80digit_residuals": newton_residuals,
        "exact_rational_one_step_residual_upper_fraction": str(exact_res_upper),
        "exact_rational_one_step_residual_upper_float": float(exact_res_upper),
        "exact_rational_residual_tier": "exact_rational_interval",
        "fp64_unstable_eigenvalue_mu_u": round(mu_u, 9),
        "fp64_theoretical_steps_per_bit": round(math.log(2.0) / math.log(mu_u), 6),
        "fp64_deflated_stable_spectral_radius": round(rho_stable, 6),
        "fp64_codimension_one_hyperbolic_saddle": bool(mu_u > 1.0 and rho_stable < 1.0),
        "fp64_dist_to_c1": round(dist_f(s_f, sys_data["c1_f"]), 8),
        "fp64_dist_to_c2": round(dist_f(s_f, sys_data["c2_f"]), 8),
        "spectral_tier": "fp64_diagnostic",
    }


def certify_exact_outer_ball(
    label: str,
    basin: int,
    lam_q: Q,
    rho_q: Q,
    steps: int,
    sys_data: dict,
) -> dict:
    """Certify in exact outward-rounded rational interval arithmetic that:
      1. The center h(lam_q) on the c1->c2 chord starts STRICTLY OUTSIDE B_basin.
      2. Every real state in the 12D Euclidean ball B(h(lam_q), rho_q) enters
         the certified attracting ball B_basin at step `steps`, via
         d(F^steps(h0), c_basin) + L_steps * rho_q <= R_basin.
      3. Computes the exact rational continuous chord interval [lam_lo, lam_hi]
         strictly contained inside B(h(lam_q), rho_q).
    """
    c1_q, c2_q = sys_data["c1_q"], sys_data["c2_q"]
    target_q = c1_q if basin == 1 else c2_q
    radius_q = sys_data["r1_q"] if basin == 1 else sys_data["r2_q"]
    weights_q = sys_data["weights_q"]

    h0 = tuple((Q(1) - lam_q) * x + lam_q * y for x, y in zip(c1_q, c2_q, strict=True))
    d0_sq = sum(((x - y) ** 2 for x, y in zip(h0, target_q, strict=True)), Q(0))
    d0_upper = cert.sqrt_upper(d0_sq)
    # Lower bound on d0 via checking d0_sq > radius_q^2 exactly!
    strictly_outside = d0_sq > radius_q * radius_q
    if not strictly_outside:
        raise AssertionError(f"Outer patch {label} does not start strictly outside target ball")

    # 12D box containing the Euclidean ball B(h0, rho_q)
    box = [cert.Interval(x - rho_q, x + rho_q) for x in h0]
    for z in box:
        if z.lo < -cert.ONE or z.hi > cert.ONE:
            raise AssertionError(f"Patch {label} exits GRU invariant unit cube")

    # Direct ordered interval product for uniform D(F^steps) bound on B(h0, rho_q)
    mat = [[cert.Interval.point(int(i == j)) for j in range(N)] for i in range(N)]
    for _ in range(steps):
        j_box = cert.jacobian_interval(weights_q, box)
        mat = [
            [
                sum((j_box[i][k] * mat[k][j] for k in range(N)), cert.Interval.point(0))
                for j in range(N)
            ]
            for i in range(N)
        ]
        box = cert.gates(weights_q, box)[0]
    lip_sq = sum((max(abs(v.lo), abs(v.hi)) ** 2 for row in mat for v in row), Q(0))
    lip_upper = cert.sqrt_upper(lip_sq)

    # Independent point orbit enclosure for F^steps(h0)
    pt = [cert.Interval.point(x) for x in h0]
    for _ in range(steps):
        pt = cert.gates(weights_q, pt)[0]
    d_pt_sq = sum(
        (max(abs(z.lo - c), abs(z.hi - c)) ** 2 for z, c in zip(pt, target_q, strict=True)),
        Q(0),
    )
    d_pt_upper = cert.sqrt_upper(d_pt_sq)

    total_upper = d_pt_upper + lip_upper * rho_q
    clearance = radius_q - total_upper
    if clearance < 0:
        raise AssertionError(f"Outer ball {label} failed exact capture: clearance={clearance}")

    # Chord half-width strictly contained inside B(h0, rho_q):
    # ||h(lam) - h(lam_q)||_2 = |lam - lam_q| * ||c2 - c1||_2 <= |lam - lam_q| * D_upper.
    d_chord_upper = Q(sys_data["gap_interval"]["upper_fraction"])
    # Round chord half-width downward to 10^18 so |lam - lam_q| * D_upper <= rho_q holds strictly
    raw_delta = rho_q / d_chord_upper
    scale = 10**18
    delta_lam = Q((raw_delta * scale).numerator // (raw_delta * scale).denominator, scale)
    assert delta_lam > 0 and delta_lam * d_chord_upper <= rho_q
    lam_lo = max(Q(0), lam_q - delta_lam)
    lam_hi = min(Q(1), lam_q + delta_lam)

    return {
        "patch_id": label,
        "basin": basin,
        "evidence_tier": "exact_rational_interval",
        "chord": "c1_to_c2",
        "center_lambda_fraction": str(lam_q),
        "center_lambda_float": float(lam_q),
        "ball_radius_fraction": str(rho_q),
        "certified_chord_interval_fraction": [str(lam_lo), str(lam_hi)],
        "certified_chord_interval_float": [float(lam_lo), float(lam_hi)],
        "starts_strictly_outside_target_ball": strictly_outside,
        "initial_target_distance_upper_float": float(d0_upper),
        "target_ball_radius_fraction": str(radius_q),
        "bound": steps,
        "uniform_step_lipschitz_upper_fraction": str(lip_upper),
        "uniform_step_lipschitz_upper_float": float(lip_upper),
        "point_image_distance_upper_fraction": str(d_pt_upper),
        "point_image_distance_upper_float": float(d_pt_upper),
        "total_ball_image_distance_upper_fraction": str(total_upper),
        "total_ball_image_distance_upper_float": float(total_upper),
        "exact_clearance_fraction": str(clearance),
        "exact_clearance_float": float(clearance),
        "certified_capture": True,
    }


def build_exact_rational_patches(sys_data: dict) -> dict:
    """Build exact-rational certified patches on both sides of Z and stitch their
    directed finite join (U_1 u U_2, max(B_1, B_2))."""
    d_chord_upper = Q(sys_data["gap_interval"]["upper_fraction"])
    # Core chord segments already inside B1 / B2 at T=0 via exact rational norm bound
    scale = 10**18
    lam_core_1 = Q(
        ((sys_data["r1_q"] / d_chord_upper) * scale).numerator
        // ((sys_data["r1_q"] / d_chord_upper) * scale).denominator,
        scale,
    )
    lam_core_2_width = Q(
        ((sys_data["r2_q"] / d_chord_upper) * scale).numerator
        // ((sys_data["r2_q"] / d_chord_upper) * scale).denominator,
        scale,
    )
    assert lam_core_1 > 0 and lam_core_1 * d_chord_upper <= sys_data["r1_q"]
    assert lam_core_2_width > 0 and lam_core_2_width * d_chord_upper <= sys_data["r2_q"]

    core_b1 = {
        "patch_id": "B1_chord_core",
        "basin": 1,
        "evidence_tier": "exact_rational_interval",
        "chord": "c1_to_c2",
        "center_lambda_fraction": "0",
        "center_lambda_float": 0.0,
        "ball_radius_fraction": str(sys_data["r1_q"]),
        "certified_chord_interval_fraction": ["0", str(lam_core_1)],
        "certified_chord_interval_float": [0.0, float(lam_core_1)],
        "starts_strictly_outside_target_ball": False,
        "target_ball_radius_fraction": str(sys_data["r1_q"]),
        "bound": 0,
        "total_ball_image_distance_upper_fraction": str(lam_core_1 * d_chord_upper),
        "total_ball_image_distance_upper_float": float(lam_core_1 * d_chord_upper),
        "exact_clearance_fraction": str(sys_data["r1_q"] - lam_core_1 * d_chord_upper),
        "exact_clearance_float": float(sys_data["r1_q"] - lam_core_1 * d_chord_upper),
        "certified_capture": True,
    }
    core_b2 = {
        "patch_id": "B2_chord_core",
        "basin": 2,
        "evidence_tier": "exact_rational_interval",
        "chord": "c1_to_c2",
        "center_lambda_fraction": "1",
        "center_lambda_float": 1.0,
        "ball_radius_fraction": str(sys_data["r2_q"]),
        "certified_chord_interval_fraction": [str(Q(1) - lam_core_2_width), "1"],
        "certified_chord_interval_float": [float(Q(1) - lam_core_2_width), 1.0],
        "starts_strictly_outside_target_ball": False,
        "target_ball_radius_fraction": str(sys_data["r2_q"]),
        "bound": 0,
        "total_ball_image_distance_upper_fraction": str(lam_core_2_width * d_chord_upper),
        "total_ball_image_distance_upper_float": float(lam_core_2_width * d_chord_upper),
        "exact_clearance_fraction": str(sys_data["r2_q"] - lam_core_2_width * d_chord_upper),
        "exact_clearance_float": float(sys_data["r2_q"] - lam_core_2_width * d_chord_upper),
        "certified_capture": True,
    }

    # Four outer 12D balls strictly outside B1 and B2 (2 per side)
    l1 = certify_exact_outer_ball("L1_outer_ball", 1, Q(5, 10**12), Q(1, 10**12), 2, sys_data)
    l2 = certify_exact_outer_ball("L2_outer_ball", 1, Q(1, 10**11), Q(1, 10**12), 3, sys_data)
    r1 = certify_exact_outer_ball("R1_outer_ball", 2, Q(1) - Q(3, 10**7), Q(2, 10**8), 2, sys_data)
    r2 = certify_exact_outer_ball("R2_outer_ball", 2, Q(1) - Q(5, 10**7), Q(5, 10**9), 7, sys_data)

    # Frozen NOR-06B & NOR-08B natural-source exact-rational captures
    signed_s = sys_data["signed_summary"]
    squared_s = sys_data["squared_summary"]
    assert signed_s["certified"] is True and signed_s["zero_input_steps"] == 1308
    assert squared_s["certified_capture"] is True and squared_s["zero_input_steps"] == 660
    signed_total = Q(signed_s["center_distance_upper_fraction"]) + Q(
        signed_s["trajectory_error_upper_fraction"]
    )
    signed_clear = Q(signed_s["exact_ball_clearance_fraction"])
    assert signed_total + signed_clear == sys_data["r1_q"] and signed_clear > 0
    squared_total = Q(squared_s["target_center_distance_upper_fraction"]) + Q(
        squared_s["state_error_upper_fraction"]
    )
    squared_clear = Q(squared_s["exact_positive_clearance_fraction"])
    assert squared_total + squared_clear == sys_data["r2_q"] and squared_clear > 0

    src_signed = {
        "patch_id": "NOR06B_signed_source",
        "basin": 1,
        "evidence_tier": "exact_rational_interval",
        "chord": "signed_to_squared",
        "center_lambda_fraction": "0",
        "center_lambda_float": 0.0,
        "certified_chord_interval_fraction": ["0", "0"],
        "certified_chord_interval_float": [0.0, 0.0],
        "starts_strictly_outside_target_ball": True,
        "target_ball_radius_fraction": str(sys_data["r1_q"]),
        "bound": 1308,
        "total_ball_image_distance_upper_fraction": str(signed_total),
        "total_ball_image_distance_upper_float": float(signed_total),
        "exact_clearance_fraction": str(signed_clear),
        "exact_clearance_float": float(signed_clear),
        "source_trace_sha256": signed_s["exact_trace_sha256"],
        "certified_capture": True,
    }
    src_squared = {
        "patch_id": "NOR08B_squared_source",
        "basin": 2,
        "evidence_tier": "exact_rational_interval",
        "chord": "signed_to_squared",
        "center_lambda_fraction": "1",
        "center_lambda_float": 1.0,
        "certified_chord_interval_fraction": ["1", "1"],
        "certified_chord_interval_float": [1.0, 1.0],
        "starts_strictly_outside_target_ball": True,
        "target_ball_radius_fraction": str(sys_data["r2_q"]),
        "bound": 660,
        "total_ball_image_distance_upper_fraction": str(squared_total),
        "total_ball_image_distance_upper_float": float(squared_total),
        "exact_clearance_fraction": str(squared_clear),
        "exact_clearance_float": float(squared_clear),
        "source_trace_sha256": squared_s["exact_capture_trace_sha256"],
        "certified_capture": True,
    }

    chord_patches = [core_b1, l1, l2, core_b2, r1, r2]
    all_patches = chord_patches + [src_signed, src_squared]

    return {
        "chord_only_join": build_join_certificate(
            cert_id="nor10b_exact_chord_patches_join",
            patches=chord_patches,
            checkpoint_sha256=sys_data["checkpoint_sha256"],
            z_tube_by_chord={},
            evidence_tier="exact_rational_interval",
        ),
        "full_exact_join": build_join_certificate(
            cert_id="nor10b_exact_multi_basin_join",
            patches=all_patches,
            checkpoint_sha256=sys_data["checkpoint_sha256"],
            z_tube_by_chord={},
            evidence_tier="exact_rational_interval",
        ),
    }


def build_join_certificate(
    cert_id: str,
    patches: list[dict],
    checkpoint_sha256: str,
    z_tube_by_chord: dict[str, list[str]],
    evidence_tier: str,
) -> dict:
    b1_bounds = [p["bound"] for p in patches if p["basin"] == 1]
    b2_bounds = [p["bound"] for p in patches if p["basin"] == 2]
    if not b1_bounds or not b2_bounds:
        raise ValueError("Multi-basin join requires patches in both basins")
    b1_max = max(b1_bounds)
    b2_max = max(b2_bounds)
    return {
        "schema": "nor10b.multi_basin_finite_join_certificate.v1",
        "certificate_id": cert_id,
        "checkpoint_sha256": checkpoint_sha256,
        "evidence_tier": evidence_tier,
        "patch_count": len(patches),
        "basin_1_patch_count": len(b1_bounds),
        "basin_2_patch_count": len(b2_bounds),
        "basin_1_bound": b1_max,
        "basin_2_bound": b2_max,
        "uniform_join_bound": max(b1_max, b2_max),
        "excluded_separatrix_tubes_fraction": z_tube_by_chord,
        "patches": patches,
    }


def verify_join_certificate(join_cert: dict) -> tuple[bool, list[str]]:
    """Strict certificate auditor: rejects forged bounds, overlapping opposite-basin
    regions, separatrix-tube violations, invalid rational clearances, or bad hashes."""
    errors: list[str] = []
    if join_cert.get("schema") != "nor10b.multi_basin_finite_join_certificate.v1":
        errors.append("invalid_schema")
    if join_cert.get("checkpoint_sha256") != EXPECTED_CK_SHA:
        errors.append("checkpoint_sha256_mismatch")

    patches = join_cert.get("patches", [])
    if not patches:
        errors.append("empty_patch_list")
        return False, errors

    b1_bounds, b2_bounds = [], []
    by_chord: dict[str, list[tuple[int, Q, Q, str]]] = {}
    tubes = join_cert.get("excluded_separatrix_tubes_fraction", {})

    for p in patches:
        pid = p.get("patch_id", "unknown")
        basin = p.get("basin")
        bound = p.get("bound")
        if basin not in (1, 2):
            errors.append(f"invalid_basin:{pid}")
            continue
        if not isinstance(bound, int) or bound < 0:
            errors.append(f"invalid_bound:{pid}")
            continue
        if basin == 1:
            b1_bounds.append(bound)
        else:
            b2_bounds.append(bound)

        if not p.get("certified_capture", False):
            errors.append(f"uncertified_patch:{pid}")

        if p.get("evidence_tier") == "exact_rational_interval":
            try:
                rad = Q(p["target_ball_radius_fraction"])
                tot = Q(p["total_ball_image_distance_upper_fraction"])
                clr = Q(p["exact_clearance_fraction"])
                if clr < 0 or tot + clr != rad or tot > rad:
                    errors.append(f"invalid_exact_clearance:{pid}")
                if "uniform_step_lipschitz_upper_fraction" in p:
                    lip = Q(p["uniform_step_lipschitz_upper_fraction"])
                    d_pt = Q(p["point_image_distance_upper_fraction"])
                    rho = Q(p["ball_radius_fraction"])
                    if d_pt + lip * rho != tot:
                        errors.append(f"lipschitz_sum_mismatch:{pid}")
            except Exception:
                errors.append(f"malformed_exact_rationals:{pid}")

        chord = p.get("chord")
        iv = p.get("certified_chord_interval_fraction")
        if chord and iv:
            lo, hi = Q(iv[0]), Q(iv[1])
            if lo > hi:
                errors.append(f"inverted_interval:{pid}")
            else:
                by_chord.setdefault(chord, []).append((basin, lo, hi, pid))
                if chord in tubes:
                    t_lo, t_hi = Q(tubes[chord][0]), Q(tubes[chord][1])
                    # Closed patch must stay disjoint from open tube (t_lo, t_hi)
                    if hi > t_lo and lo < t_hi:
                        errors.append(f"patch_intersects_separatrix_tube:{pid}")

    # Verify opposite-basin intervals on the same chord never overlap
    for chord, items in by_chord.items():
        b1_ivs = [(lo, hi, pid) for b, lo, hi, pid in items if b == 1]
        b2_ivs = [(lo, hi, pid) for b, lo, hi, pid in items if b == 2]
        for lo1, hi1, pid1 in b1_ivs:
            for lo2, hi2, pid2 in b2_ivs:
                if lo1 <= hi2 and lo2 <= hi1:
                    errors.append(f"overlapping_opposite_basins:{chord}:{pid1}:{pid2}")

    if not b1_bounds or not b2_bounds:
        errors.append("missing_basin_coverage")
    else:
        if join_cert.get("basin_1_bound") != max(b1_bounds):
            errors.append("forged_basin_1_bound")
        if join_cert.get("basin_2_bound") != max(b2_bounds):
            errors.append("forged_basin_2_bound")
        if join_cert.get("uniform_join_bound") != max(max(b1_bounds), max(b2_bounds)):
            errors.append("forged_uniform_join_bound")

    return len(errors) == 0, errors


def analyze_chords_fp64(sys_data: dict, saddle: dict) -> dict:
    """Bisect four canonical 1D chords to width 2^-40, measure logarithmic entry-time
    blowup, verify saddle manifold dwell, and build a diagnostic outer stitch excluding
    a width 2^-20 separatrix tube Z_tube."""
    chords_spec = (
        ("c1_to_c2", sys_data["c1_f"], sys_data["c2_f"], "Attractor 1 (c1) -> Attractor 2 (c2)"),
        ("signed_to_squared", sys_data["h_signed_f"], sys_data["h_squared_f"], "Public signed source -> Public squared source"),
        ("c1_to_squared", sys_data["c1_f"], sys_data["h_squared_f"], "Attractor 1 (c1) -> Public squared source"),
        ("signed_to_c2", sys_data["h_signed_f"], sys_data["c2_f"], "Public signed source -> Attractor 2 (c2)"),
    )
    saddle_f = saddle["saddle_center_f"]
    chord_reports = {}
    diag_patches = []
    diag_tubes: dict[str, list[str]] = {}

    for name, a, b, desc in chords_spec:
        lo_num, hi_num, bits = dyadic_bisect_chord(a, b, sys_data, BISECT_BITS)
        lam_lo_q = Q(lo_num, 1 << bits)
        lam_hi_q = Q(hi_num, 1 << bits)
        lam_lo_f = float(lam_lo_q)
        lam_hi_f = float(lam_hi_q)
        lam_mid_q = (lam_lo_q + lam_hi_q) / 2

        # Verify actual certified-ball entry at both 40-bit straddling endpoints
        tr_lo = trace_orbit_fp64(interp_f(a, b, lam_lo_f), sys_data, saddle_f)
        tr_hi = trace_orbit_fp64(interp_f(a, b, lam_hi_f), sys_data, saddle_f)
        assert tr_lo["basin"] == 1 and tr_hi["basin"] == 2

        # Exact width 2^-20 excluded tube Z_tube = [lam_mid - 2^-21, lam_mid + 2^-21]
        half_tube = Q(1, 1 << TUBE_HALF_EXP)
        tube_lo_q = max(Q(0), lam_mid_q - half_tube)
        tube_hi_q = min(Q(1), lam_mid_q + half_tube)
        assert tube_hi_q - tube_lo_q == Q(1, 1 << (TUBE_HALF_EXP - 1))  # exact width 2^-20
        diag_tubes[name] = [str(tube_lo_q), str(tube_hi_q)]

        # Blowup profile across dyadic offsets 2^-k on both sides
        blowup_rows = []
        for k in BLOWUP_EXPONENTS:
            delta_q = Q(1, 1 << k)
            xl_q = max(Q(0), lam_lo_q - delta_q)
            xr_q = min(Q(1), lam_hi_q + delta_q)
            tl = trace_orbit_fp64(interp_f(a, b, float(xl_q)), sys_data, saddle_f)
            tr = trace_orbit_fp64(interp_f(a, b, float(xr_q)), sys_data, saddle_f)
            assert tl["basin"] == 1 and tr["basin"] == 2
            blowup_rows.append(
                {
                    "offset_exp": k,
                    "offset_fraction": str(delta_q),
                    "left_lambda_float": float(xl_q),
                    "left_basin": tl["basin"],
                    "left_t_macro": tl["t_macro"],
                    "left_t_ball": tl["t_ball"],
                    "right_lambda_float": float(xr_q),
                    "right_basin": tr["basin"],
                    "right_t_macro": tr["t_macro"],
                    "right_t_ball": tr["t_ball"],
                    "join_t_ball_at_offset": max(tl["t_ball"], tr["t_ball"]),
                }
            )

        # Empirical asymptotic steps/bit from k=16 to k=36 (20 bits)
        by_k = {r["offset_exp"]: r for r in blowup_rows}
        slope_left_macro = (by_k[36]["left_t_macro"] - by_k[16]["left_t_macro"]) / 20.0
        slope_right_macro = (by_k[36]["right_t_macro"] - by_k[16]["right_t_macro"]) / 20.0
        slope_left_ball = (by_k[36]["left_t_ball"] - by_k[16]["left_t_ball"]) / 20.0
        slope_right_ball = (by_k[36]["right_t_ball"] - by_k[16]["right_t_ball"]) / 20.0

        # Diagnostic outer segment sampling on [0, tube_lo] and [tube_hi, 1]
        # Sample 16 uniform points + tube boundary + log-spaced near-tube points per side
        left_samples_q = [Q(i, 16) * tube_lo_q for i in range(17)]
        right_samples_q = [tube_hi_q + Q(i, 16) * (Q(1) - tube_hi_q) for i in range(17)]
        for k in (20, 16, 12, 8, 4):
            d_q = Q(1, 1 << k)
            if tube_lo_q - d_q > 0:
                left_samples_q.append(tube_lo_q - d_q)
            if tube_hi_q + d_q < 1:
                right_samples_q.append(tube_hi_q + d_q)

        left_max_t = 0
        for lq in left_samples_q:
            res = trace_orbit_fp64(interp_f(a, b, float(lq)), sys_data)
            assert res["basin"] == 1
            left_max_t = max(left_max_t, res["t_ball"])

        right_max_t = 0
        for rq in right_samples_q:
            res = trace_orbit_fp64(interp_f(a, b, float(rq)), sys_data)
            assert res["basin"] == 2
            right_max_t = max(right_max_t, res["t_ball"])

        diag_patches.append(
            {
                "patch_id": f"{name}_left_outer_diag",
                "basin": 1,
                "evidence_tier": "fp64_diagnostic",
                "chord": name,
                "certified_chord_interval_fraction": ["0", str(tube_lo_q)],
                "certified_chord_interval_float": [0.0, float(tube_lo_q)],
                "sample_count": len(left_samples_q),
                "bound": left_max_t,
                "certified_capture": True,
            }
        )
        diag_patches.append(
            {
                "patch_id": f"{name}_right_outer_diag",
                "basin": 2,
                "evidence_tier": "fp64_diagnostic",
                "chord": name,
                "certified_chord_interval_fraction": [str(tube_hi_q), "1"],
                "certified_chord_interval_float": [float(tube_hi_q), 1.0],
                "sample_count": len(right_samples_q),
                "bound": right_max_t,
                "certified_capture": True,
            }
        )

        chord_reports[name] = {
            "description": desc,
            "evidence_tier": "fp64_diagnostic",
            "bisection_bits": bits,
            "bracket_lo_fraction": str(lam_lo_q),
            "bracket_hi_fraction": str(lam_hi_q),
            "bracket_lo_float": lam_lo_f,
            "bracket_hi_float": lam_hi_f,
            "bracket_width_fraction": str(lam_hi_q - lam_lo_q),
            "bracket_width_float": float(lam_hi_q - lam_lo_q),
            "bracket_width_le_2_neg20": (lam_hi_q - lam_lo_q) <= Q(1, 1 << 20),
            "excluded_tube_fraction": [str(tube_lo_q), str(tube_hi_q)],
            "excluded_tube_width_fraction": str(tube_hi_q - tube_lo_q),
            "straddle_left_trace": tr_lo,
            "straddle_right_trace": tr_hi,
            "empirical_steps_per_bit_16_to_36": {
                "left_macro": round(slope_left_macro, 4),
                "right_macro": round(slope_right_macro, 4),
                "left_ball": round(slope_left_ball, 4),
                "right_ball": round(slope_right_ball, 4),
            },
            "outer_left_max_t_ball": left_max_t,
            "outer_right_max_t_ball": right_max_t,
            "outer_join_max_t_ball": max(left_max_t, right_max_t),
            "blowup_profile": blowup_rows,
        }

    diag_join = build_join_certificate(
        cert_id="nor10b_fp64_four_chord_outer_stitch",
        patches=diag_patches,
        checkpoint_sha256=sys_data["checkpoint_sha256"],
        z_tube_by_chord=diag_tubes,
        evidence_tier="fp64_diagnostic",
    )
    return {"chords": chord_reports, "diagnostic_outer_stitch": diag_join}


def build_all_depth_one_bit_table(sys_data: dict, exact_join: dict) -> dict:
    """Exact-rational all-depth 1-bit multi-basin error schedule matching Lean's
    `one_bit_multi_basin_compactification` theorem over 24-step contraction blocks."""
    k_max = max(sys_data["k1_24_q"], sys_data["k2_24_q"])
    r_max = max(sys_data["r1_q"], sys_data["r2_q"])
    t_join = exact_join["uniform_join_bound"]
    gap_lower = Q(sys_data["cross_basin"]["first_second_ball_separation_lower_fraction"])
    scale = 10**30

    rows = []
    for d in (0, 16, 32, 64, 128):
        raw_err = (k_max**d) * r_max
        err_up = nor09.upward(raw_err, scale)
        rows.append(
            {
                "extra_24_step_blocks_d": d,
                "minimum_total_steps": t_join + 24 * d,
                "one_bit_attractor_error_upper_fraction": str(err_up),
                "one_bit_attractor_error_upper_float": float(err_up),
                "zero_bit_cross_basin_gap_lower_float": float(gap_lower),
                "separation_to_error_ratio_lower_float": float(gap_lower / err_up),
            }
        )
    return {
        "evidence_tier": "exact_rational_interval",
        "uniform_entry_bound_T_max": t_join,
        "block_stride": 24,
        "K_max_24_fraction": str(k_max),
        "K_max_24_float": float(k_max),
        "r_max_fraction": str(r_max),
        "r_max_float": float(r_max),
        "basin_label_bits": 1,
        "rows": rows,
    }


def run_adversarial_controls(exact_join: dict, diag_join: dict) -> dict:
    """Verify that five adversarial certificate forgeries are all strictly rejected."""
    cases = {}

    # 1. Understated max bound
    f1 = json.loads(json.dumps(exact_join))
    f1["uniform_join_bound"] = exact_join["uniform_join_bound"] - 1
    ok1, err1 = verify_join_certificate(f1)
    cases["forged_understated_max_bound"] = {"rejected": not ok1, "errors": err1}

    # 2. Overlapping opposite-basin labels on c1_to_c2
    f2 = json.loads(json.dumps(exact_join))
    f2["patches"].append(
        {
            "patch_id": "forged_basin2_overlap_at_c1",
            "basin": 2,
            "evidence_tier": "fp64_diagnostic",
            "chord": "c1_to_c2",
            "certified_chord_interval_fraction": ["0", "1/1000000000000"],
            "bound": 1,
            "certified_capture": True,
        }
    )
    ok2, err2 = verify_join_certificate(f2)
    cases["forged_overlapping_basin_labels"] = {"rejected": not ok2, "errors": err2}

    # 3. Point inside excluded separatrix tube Z_tube claimed captured
    f3 = json.loads(json.dumps(diag_join))
    t_lo, t_hi = [Q(x) for x in f3["excluded_separatrix_tubes_fraction"]["c1_to_c2"]]
    mid_in_tube = (t_lo + t_hi) / 2
    f3["patches"].append(
        {
            "patch_id": "forged_point_inside_Z_tube",
            "basin": 1,
            "evidence_tier": "fp64_diagnostic",
            "chord": "c1_to_c2",
            "certified_chord_interval_fraction": [str(mid_in_tube), str(mid_in_tube)],
            "bound": 500,
            "certified_capture": True,
        }
    )
    ok3, err3 = verify_join_certificate(f3)
    cases["forged_separatrix_interior_claim"] = {"rejected": not ok3, "errors": err3}

    # 4. Negative / invalid exact rational clearance
    f4 = json.loads(json.dumps(exact_join))
    f4["patches"][1]["exact_clearance_fraction"] = "-1/10000000000000"
    ok4, err4 = verify_join_certificate(f4)
    cases["forged_negative_clearance"] = {"rejected": not ok4, "errors": err4}

    # 5. Tampered checkpoint hash
    f5 = json.loads(json.dumps(exact_join))
    f5["checkpoint_sha256"] = "0" * 64
    ok5, err5 = verify_join_certificate(f5)
    cases["forged_checkpoint_hash"] = {"rejected": not ok5, "errors": err5}

    all_rejected = all(c["rejected"] for c in cases.values())
    if not all_rejected:
        raise AssertionError(f"Adversarial forge control failed to reject: {cases}")
    return {"all_forgeries_rejected": all_rejected, "controls": cases}


def run_audit() -> dict:
    sys_data = load_locked_system()
    saddle = characterize_saddle(sys_data)
    saddle_public = {k: v for k, v in saddle.items() if k != "saddle_center_f"}

    exact_bundle = build_exact_rational_patches(sys_data)
    ok_c, err_c = verify_join_certificate(exact_bundle["chord_only_join"])
    ok_f, err_f = verify_join_certificate(exact_bundle["full_exact_join"])
    if not ok_c or not ok_f:
        raise AssertionError(f"Exact join verification failed: {err_c}, {err_f}")

    chords_bundle = analyze_chords_fp64(sys_data, saddle)
    ok_d, err_d = verify_join_certificate(chords_bundle["diagnostic_outer_stitch"])
    if not ok_d:
        raise AssertionError(f"Diagnostic outer stitch verification failed: {err_d}")

    one_bit_table = build_all_depth_one_bit_table(sys_data, exact_bundle["full_exact_join"])
    adversarial = run_adversarial_controls(
        exact_bundle["full_exact_join"], chords_bundle["diagnostic_outer_stitch"]
    )

    return {
        "schema": "nor10b.multi_basin_separatrix_locus_stitching.v1",
        "frozen_model": {
            "name": "RRC-25 trained 1,000-parameter 12D GRU (zero-input continuation)",
            "checkpoint_sha256": sys_data["checkpoint_sha256"],
            "parameters": 1000,
            "hidden_dim": N,
            "attractor_1_ball_radius_fraction": str(sys_data["r1_q"]),
            "attractor_1_K12_fraction": str(sys_data["k1_12_q"]),
            "attractor_1_K24_fraction": str(sys_data["k1_24_q"]),
            "attractor_2_ball_radius_fraction": str(sys_data["r2_q"]),
            "attractor_2_K24_fraction": str(sys_data["k2_24_q"]),
            "inter_center_distance_bracket": sys_data["gap_interval"],
            "certified_ball_separation_lower_fraction": sys_data["cross_basin"][
                "first_second_ball_separation_lower_fraction"
            ],
            "certified_ball_separation_lower_float": sys_data["cross_basin"][
                "first_second_ball_separation_lower"
            ],
        },
        "separatrix_saddle": saddle_public,
        "exact_rational_certification": exact_bundle,
        "fp64_chord_bisection_and_blowup": chords_bundle,
        "all_depth_one_bit_compactification": one_bit_table,
        "adversarial_controls": adversarial,
        "verification_summary": {
            "exact_chord_join_verified": ok_c,
            "exact_full_join_verified": ok_f,
            "fp64_diagnostic_stitch_verified": ok_d,
            "all_adversarial_forgeries_rejected": adversarial["all_forgeries_rejected"],
            "all_four_chords_bracket_le_2_neg20": all(
                c["bracket_width_le_2_neg20"] for c in chords_bundle["chords"].values()
            ),
            "exact_outer_balls_certified_per_basin": {"basin_1": 2, "basin_2": 2},
        },
        "scope_and_honesty": {
            "exact_rational_scope": (
                "Outward-rounded 32-digit rational interval certification covers the two "
                "NOR-04/08 invariant balls, two continuous chord cores, four outer 12D balls "
                "strictly outside B1/B2 along c1->c2 (L1, L2, R1, R2), frozen NOR-06B/08B "
                "natural-source captures (signed @ 1308, squared @ 660), and the 1-step "
                "residual of hyperbolic saddle s*."
            ),
            "fp64_diagnostic_scope": (
                "40-bit dyadic chord bisections, 2^-20 excluded tubes Z_tube, logarithmic "
                "entry-time blowup profiles, saddle Jacobian eigenvalues, and outer chord "
                "grid stitches are deterministic FP64 diagnostics, not global real-interval "
                "enclosures over all uncountable points outside Z_tube."
            ),
            "non_claims": [
                "Does NOT certify the full 11D global separatrix manifold in [-1, 1]^12.",
                "Does NOT retrain weights or claim native RRC-25 theorem-ranking accuracy gains.",
                "Does NOT treat FP64 bisection diagnostics as exact rational interval proofs.",
            ],
        },
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--write", action="store_true", help="Write receipt.json")
    ap.add_argument("--check", action="store_true", help="Verify against committed receipt.json")
    ap.add_argument("--out", type=Path, default=None, help="Optional custom output path")
    args = ap.parse_args()

    result = run_audit()
    blob = json.dumps(result, indent=2, sort_keys=True) + "\n"

    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_bytes(blob.encode("utf-8"))
    if args.write:
        RECEIPT_FILE.write_bytes(blob.encode("utf-8"))
    if args.check:
        if not RECEIPT_FILE.exists():
            raise AssertionError("Committed receipt.json missing")
        if RECEIPT_FILE.read_bytes() != blob.encode("utf-8"):
            raise AssertionError("receipt.json drifted from fresh separatrix_audit.py run")

    summary = {
        "checkpoint_sha256": result["frozen_model"]["checkpoint_sha256"],
        "saddle_mu_u": result["separatrix_saddle"]["fp64_unstable_eigenvalue_mu_u"],
        "saddle_exact_res": result["separatrix_saddle"][
            "exact_rational_one_step_residual_upper_float"
        ],
        "exact_chord_join_bound": result["exact_rational_certification"]["chord_only_join"][
            "uniform_join_bound"
        ],
        "exact_full_join_bound": result["exact_rational_certification"]["full_exact_join"][
            "uniform_join_bound"
        ],
        "fp64_stitch_join_bound": result["fp64_chord_bisection_and_blowup"][
            "diagnostic_outer_stitch"
        ]["uniform_join_bound"],
        "verification_summary": result["verification_summary"],
    }
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
