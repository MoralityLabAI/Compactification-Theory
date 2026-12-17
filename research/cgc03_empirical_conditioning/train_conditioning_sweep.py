#!/usr/bin/env python3
"""CGC-03 Experiment B: Deterministic CPU Controlled Bilinear & SwiGLU LoRA Conditioning Sweep.

Pure Python 3.12 standard library (zero BLAS/SIMD cross-platform drift) replicating
`src/adapter_bits.py`'s binary-key memorization task (`M` random keys -> +/-1 labels,
logistic loss, Adam/GD, symmetric 2^b-level per-tensor uniform quantization, Fano
stored bits, counting bound, top Hessian eigenvalue, and first-order sensitivity)
under controlled input-feature conditioning kappa in {1, 2, 4, 8, 16, 32, 64, 128, 256}.

Tracks:
- B1: Linear/bilinear probe approaching rank-1 singular locus V(det) (Adam, 5 seeds)
- B2a: Nonlinear SwiGLU gate LoRA (U zero-init, V rand/sqrt(d)) in L27-like near-rank-1
       regime where task forces use of the 1/kappa subspace (Adam, 3 seeds)
- B2b: Matched SwiGLU gate LoRA nonlinear-escape control (half-rank drop, where the
       well-conditioned subspace already separates the M keys, mirroring Layer 24)
- B3: Well-conditioned orthogonal control (kappa=1, M=d in {8, 16, 32, 64}, 8x info)
- B4: Plain GD vs Adam control at kappa in {1, 4, 16, 64, 256} (replicating fu-a1 stall)
"""
from __future__ import annotations

import json
import math
import random
from typing import Sequence

KAPPAS: tuple[int, ...] = (1, 2, 4, 8, 16, 32, 64, 128, 256)
BITS_FINE: tuple[int, ...] = tuple(range(1, 25))
ORTH_SIZES: tuple[int, ...] = (8, 16, 32, 64)
GD_KAPPAS: tuple[int, ...] = (1, 4, 16, 64, 256)

_LN2 = 0.6931471805599453
_INV_LN2 = 1.4426950408889634
_PI = 3.141592653589793


def exp_ieee(x: float) -> float:
    """Pure IEEE-754 arithmetic exp(x) avoiding OS libm 1-ULP transcendental drift."""
    if x < -700.0:
        return 0.0
    if x > 700.0:
        return math.ldexp(1.0, 1023)
    k = int(round(x * _INV_LN2))
    r = x - k * _LN2
    p = 1.0 + r / 11.0
    for denom in (10.0, 9.0, 8.0, 7.0, 6.0, 5.0, 4.0, 3.0, 2.0, 1.0):
        p = 1.0 + r * p / denom
    return math.ldexp(p, k)


def cos_decay_ieee(frac: float) -> float:
    """Pure IEEE-754 arithmetic 0.5 * (1 + cos(pi * frac)) for frac in [0, 1]."""
    u = _PI * frac
    if u <= 0.5 * _PI:
        sign = 1.0
        a = u
    else:
        sign = -1.0
        a = _PI - u
    a2 = a * a
    # 9-term even Taylor polynomial on [0, pi/2], max error < 1e-16
    term = 1.0
    total = 1.0
    for k in range(1, 10):
        term = -term * a2 / ((2 * k - 1) * (2 * k))
        total += term
    return 0.5 * (1.0 + sign * total)


def std_normal_ieee(rng: random.Random) -> float:
    """Zero-mean unit-variance Irwin-Hall normal surrogate using only Mersenne Twister + IEEE-754 add."""
    return (
        rng.random() + rng.random() + rng.random() + rng.random()
        + rng.random() + rng.random() + rng.random() + rng.random()
        + rng.random() + rng.random() + rng.random() + rng.random()
        - 6.0
    )


def binary_entropy(p: float) -> float:
    if p <= 0.0 or p >= 1.0:
        return 0.0
    return -(p * math.log2(p) + (1.0 - p) * math.log2(1.0 - p))


def fano_info_bits(m: int, err: float) -> float:
    return m * (1.0 - binary_entropy(err)) if err < 0.5 else 0.0


def sigmoid(x: float) -> float:
    if x >= 0.0:
        z = exp_ieee(-x)
        return 1.0 / (1.0 + z)
    z = exp_ieee(x)
    return z / (1.0 + z)


def silu_and_deriv(x: float) -> tuple[float, float]:
    s = sigmoid(x)
    return x * s, s * (1.0 + x * (1.0 - s))


def quantize_vec(v: Sequence[float], bits: int) -> list[float]:
    """Symmetric 2^b-level uniform quantizer matching `src/adapter_bits.py:quantize_`."""
    scale = max((abs(x) for x in v), default=0.0)
    if scale == 0.0:
        return list(v)
    lvl = (1 << bits) - 1
    step = 2.0 * scale / lvl
    return [round((x + scale) / step) * step - scale for x in v]


def random_orthogonal(n: int, rng: random.Random) -> list[list[float]]:
    cols: list[list[float]] = []
    for _ in range(n):
        v = [std_normal_ieee(rng) for _ in range(n)]
        for u in cols:
            dot = sum(a * b for a, b in zip(v, u))
            v = [a - dot * b for a, b in zip(v, u)]
        nrm = math.sqrt(sum(a * a for a in v))
        cols.append([a / nrm for a in v])
    return [[cols[j][i] for j in range(n)] for i in range(n)]


def make_features(
    m: int, d: int, kappa: int, seed: int, mode: str = "rank1_dominant"
) -> tuple[list[list[float]], list[float], list[float]]:
    rng = random.Random(seed)
    u_mat = random_orthogonal(m, rng)
    v_mat = random_orthogonal(d, rng)
    r = min(m, d)
    if mode == "rank1_dominant":
        s = [1.0] + [1.0 / kappa] * (r - 1)
    elif mode == "half_rank_drop":
        half = r // 2
        s = [1.0 if i < half else 1.0 / kappa for i in range(r)]
    else:
        raise ValueError(f"unknown mode: {mode}")
    scale = math.sqrt(d)
    x_mat = [
        [scale * sum(u_mat[i][k] * s[k] * v_mat[k][j] for k in range(r)) for j in range(d)]
        for i in range(m)
    ]
    labels = [1.0 if (i % 2 == 0) else -1.0 for i in range(m)]
    rng.shuffle(labels)
    return x_mat, labels, s


def ols_slope(xs: Sequence[float], ys: Sequence[float]) -> float:
    n = len(xs)
    mx = sum(xs) / n
    my = sum(ys) / n
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    den = sum((x - mx) ** 2 for x in xs)
    return num / den if den > 0.0 else 0.0


def pearson(xs: Sequence[float], ys: Sequence[float]) -> float:
    n = len(xs)
    mx = sum(xs) / n
    my = sum(ys) / n
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    dx = math.sqrt(sum((x - mx) ** 2 for x in xs))
    dy = math.sqrt(sum((y - my) ** 2 for y in ys))
    return num / (dx * dy) if dx > 0.0 and dy > 0.0 else 0.0


def train_linear(
    x_mat: list[list[float]],
    labels: list[float],
    optimizer: str = "adam",
    steps: int = 3500,
    lr: float = 0.25,
    stop_margin: float = 1.5,
) -> dict[str, object]:
    m = len(x_mat)
    d = len(x_mat[0])
    w = [0.0] * d
    m1 = [0.0] * d
    v2 = [0.0] * d
    b1, b2, eps = 0.9, 0.999, 1e-8
    inv_m = 1.0 / m
    t = 0
    for t in range(1, steps + 1):
        lr_t = lr * cos_decay_ieee(min(t, steps) / steps) if optimizer == "adam" else lr
        g = [0.0] * d
        min_z = 1e9
        for i in range(m):
            xi = x_mat[i]
            yi = labels[i]
            z = yi * sum(a * b for a, b in zip(xi, w))
            if z < min_z:
                min_z = z
            coeff = -yi * sigmoid(-z) * inv_m
            for j in range(d):
                g[j] += coeff * xi[j]
        if min_z > stop_margin:
            break
        if optimizer == "adam":
            bc1 = 1.0 - b1 ** t
            bc2 = 1.0 - b2 ** t
            for j in range(d):
                gj = g[j]
                m1[j] = b1 * m1[j] + (1.0 - b1) * gj
                v2[j] = b2 * v2[j] + (1.0 - b2) * gj * gj
                w[j] -= lr_t * (m1[j] / bc1) / (math.sqrt(v2[j] / bc2) + eps)
        else:
            for j in range(d):
                w[j] -= lr_t * g[j]

    z_list = [labels[i] * sum(a * b for a, b in zip(x_mat[i], w)) for i in range(m)]
    err = sum(1 for z in z_list if z <= 0.0) / m
    info = fano_info_bits(m, err)

    # Exact top Hessian eigenvalue via power iteration on H = (1/m) sum_i p_i(1-p_i) x_i x_i^T
    p_weights = [sigmoid(-z) * (1.0 - sigmoid(-z)) * inv_m for z in z_list]
    vec = [1.0 / math.sqrt(d)] * d
    hess_top = 0.0
    for _ in range(20):
        hv = [0.0] * d
        for i in range(m):
            dot = sum(x_mat[i][j] * vec[j] for j in range(d))
            c = p_weights[i] * dot
            for j in range(d):
                hv[j] += c * x_mat[i][j]
        hess_top = sum(a * b for a, b in zip(hv, vec))
        nrm = math.sqrt(sum(a * a for a in hv))
        if nrm == 0.0:
            break
        vec = [a / nrm for a in hv]

    knee = None
    counting_ok = True
    for b in BITS_FINE:
        wq = quantize_vec(w, b)
        eb = sum(1 for i in range(m) if labels[i] * sum(a * c for a, c in zip(x_mat[i], wq)) <= 0.0) / m
        ib = fano_info_bits(m, eb)
        if ib > d * b + 32:
            counting_ok = False
        if eb <= err + 0.01 and knee is None:
            knee = b

    w_l2 = math.sqrt(sum(a * a for a in w))
    w_inf = max(abs(a) for a in w)
    needs = []
    for i in range(m):
        if z_list[i] > 0.0:
            l1g = sum(abs(x_mat[i][j]) for j in range(d))
            needs.append(math.log2(1.0 + l1g * w_inf / z_list[i]))
    needs.sort()
    wq50 = needs[len(needs) // 2] if needs else 0.0

    return {
        "err": err,
        "info_bits": info,
        "knee_bits": knee,
        "w_l2": w_l2,
        "w_inf": w_inf,
        "hessian_top": hess_top,
        "wq50": wq50,
        "steps_run": t,
        "counting_bound_all_ok": counting_ok,
    }


def train_swiglu_lora_adam(
    x_mat: list[list[float]],
    labels: list[float],
    d_mid: int = 8,
    rank: int = 2,
    steps: int = 1800,
    lr: float = 0.14,
    seed: int = 300,
    stop_margin: float = 1.5,
) -> dict[str, object]:
    m = len(x_mat)
    d = len(x_mat[0])
    rng = random.Random(seed)
    inv_sd = 1.0 / math.sqrt(d)
    inv_sm = 1.0 / math.sqrt(d_mid)
    w_gate = [[std_normal_ieee(rng) * inv_sd for _ in range(d)] for _ in range(d_mid)]
    w_up = [[std_normal_ieee(rng) * inv_sd for _ in range(d)] for _ in range(d_mid)]
    w_read = [std_normal_ieee(rng) * inv_sm for _ in range(d_mid)]

    base_gate = [[sum(w_gate[h][j] * x_mat[i][j] for j in range(d)) for h in range(d_mid)] for i in range(m)]
    up_w = [[sum(w_up[h][j] * x_mat[i][j] for j in range(d)) * w_read[h] for h in range(d_mid)] for i in range(m)]

    # U zero-init, V rand/sqrt(d), matching src/adapter_bits.py:LoraHead
    u_mat = [[0.0] * rank for _ in range(d_mid)]
    v_mat = [[std_normal_ieee(rng) * inv_sd for _ in range(d)] for _ in range(rank)]
    mu_mat = [[0.0] * rank for _ in range(d_mid)]
    vu_mat = [[0.0] * rank for _ in range(d_mid)]
    mv_mat = [[0.0] * d for _ in range(rank)]
    vv_mat = [[0.0] * d for _ in range(rank)]
    b1, b2, eps = 0.9, 0.999, 1e-8
    inv_m = 1.0 / m

    def forward_margins(uc: list[list[float]], vc: list[list[float]]) -> list[float]:
        zs = []
        for i in range(m):
            xi = x_mat[i]
            vx = [sum(vc[r][j] * xi[j] for j in range(d)) for r in range(rank)]
            bg = base_gate[i]
            uw = up_w[i]
            out = 0.0
            for h in range(d_mid):
                g_pre = bg[h]
                uh = uc[h]
                for r in range(rank):
                    g_pre += uh[r] * vx[r]
                out += (g_pre * sigmoid(g_pre)) * uw[h]
            zs.append(labels[i] * out)
        return zs

    t = 0
    for t in range(1, steps + 1):
        lr_t = lr * cos_decay_ieee(min(t, steps) / steps)
        gu = [[0.0] * rank for _ in range(d_mid)]
        gv = [[0.0] * d for _ in range(rank)]
        min_z = 1e9
        for i in range(m):
            xi = x_mat[i]
            yi = labels[i]
            vx = [sum(v_mat[r][j] * xi[j] for j in range(d)) for r in range(rank)]
            bg = base_gate[i]
            uw = up_w[i]
            out = 0.0
            d_gpre = [0.0] * d_mid
            for h in range(d_mid):
                g_pre = bg[h]
                uh = u_mat[h]
                for r in range(rank):
                    g_pre += uh[r] * vx[r]
                act, dact = silu_and_deriv(g_pre)
                out += act * uw[h]
                d_gpre[h] = dact * uw[h]
            z = yi * out
            if z < min_z:
                min_z = z
            coeff = -yi * sigmoid(-z) * inv_m
            d_vx = [0.0] * rank
            for h in range(d_mid):
                cg = coeff * d_gpre[h]
                uh = u_mat[h]
                guh = gu[h]
                for r in range(rank):
                    guh[r] += cg * vx[r]
                    d_vx[r] += cg * uh[r]
            for r in range(rank):
                dvr = d_vx[r]
                gvr = gv[r]
                for j in range(d):
                    gvr[j] += dvr * xi[j]
        if min_z > stop_margin:
            break
        bc1 = 1.0 - b1 ** t
        bc2 = 1.0 - b2 ** t
        for h in range(d_mid):
            uh = u_mat[h]
            muh = mu_mat[h]
            vuh = vu_mat[h]
            guh = gu[h]
            for r in range(rank):
                g = guh[r]
                muh[r] = b1 * muh[r] + (1.0 - b1) * g
                vuh[r] = b2 * vuh[r] + (1.0 - b2) * g * g
                uh[r] -= lr_t * (muh[r] / bc1) / (math.sqrt(vuh[r] / bc2) + eps)
        for r in range(rank):
            vr = v_mat[r]
            mvr = mv_mat[r]
            vvr = vv_mat[r]
            gvr = gv[r]
            for j in range(d):
                g = gvr[j]
                mvr[j] = b1 * mvr[j] + (1.0 - b1) * g
                vvr[j] = b2 * vvr[j] + (1.0 - b2) * g * g
                vr[j] -= lr_t * (mvr[j] / bc1) / (math.sqrt(vvr[j] / bc2) + eps)

    z_list = forward_margins(u_mat, v_mat)
    err = sum(1 for z in z_list if z <= 0.0) / m
    info = fano_info_bits(m, err)
    u_flat = [u_mat[h][r] for h in range(d_mid) for r in range(rank)]
    v_flat = [v_mat[r][j] for r in range(rank) for j in range(d)]
    n_params = len(u_flat) + len(v_flat)

    knee = None
    counting_ok = True
    for b in BITS_FINE:
        uq = quantize_vec(u_flat, b)
        vq = quantize_vec(v_flat, b)
        uc = [[uq[h * rank + r] for r in range(rank)] for h in range(d_mid)]
        vc = [[vq[r * d + j] for j in range(d)] for r in range(rank)]
        eb = sum(1 for z in forward_margins(uc, vc) if z <= 0.0) / m
        ib = fano_info_bits(m, eb)
        if ib > n_params * b + 64:
            counting_ok = False
        if eb <= err + 0.01 and knee is None:
            knee = b

    # Top Hessian eigenvalue via central-difference HVP power iteration
    def loss_grad_flat(u_f: list[float], v_f: list[float]) -> list[float]:
        uc = [[u_f[h * rank + r] for r in range(rank)] for h in range(d_mid)]
        vc = [[v_f[r * d + j] for j in range(d)] for r in range(rank)]
        gu = [[0.0] * rank for _ in range(d_mid)]
        gv = [[0.0] * d for _ in range(rank)]
        for i in range(m):
            xi = x_mat[i]
            yi = labels[i]
            vx = [sum(vc[r][j] * xi[j] for j in range(d)) for r in range(rank)]
            bg = base_gate[i]
            uw = up_w[i]
            out = 0.0
            d_gpre = [0.0] * d_mid
            for h in range(d_mid):
                g_pre = bg[h]
                for r in range(rank):
                    g_pre += uc[h][r] * vx[r]
                act, dact = silu_and_deriv(g_pre)
                out += act * uw[h]
                d_gpre[h] = dact * uw[h]
            z = yi * out
            coeff = -yi * sigmoid(-z) * inv_m
            d_vx = [0.0] * rank
            for h in range(d_mid):
                cg = coeff * d_gpre[h]
                for r in range(rank):
                    gu[h][r] += cg * vx[r]
                    d_vx[r] += cg * uc[h][r]
            for r in range(rank):
                for j in range(d):
                    gv[r][j] += d_vx[r] * xi[j]
        return [gu[h][r] for h in range(d_mid) for r in range(rank)] + [
            gv[r][j] for r in range(rank) for j in range(d)
        ]

    theta = u_flat + v_flat
    nu = len(u_flat)
    hrng = random.Random(seed + 77)
    vec = [std_normal_ieee(hrng) for _ in range(len(theta))]
    nrm = math.sqrt(sum(a * a for a in vec))
    vec = [a / nrm for a in vec]
    h_eps = 1e-5
    hess_top = 0.0
    for _ in range(15):
        tp = [a + h_eps * b for a, b in zip(theta, vec)]
        tm = [a - h_eps * b for a, b in zip(theta, vec)]
        gp = loss_grad_flat(tp[:nu], tp[nu:])
        gm = loss_grad_flat(tm[:nu], tm[nu:])
        hv = [(a - b) / (2.0 * h_eps) for a, b in zip(gp, gm)]
        hess_top = sum(a * b for a, b in zip(hv, vec))
        nrm = math.sqrt(sum(a * a for a in hv))
        if nrm == 0.0:
            break
        vec = [a / nrm for a in hv]

    dw_sq = sum(
        sum(u_mat[h][r] * v_mat[r][j] for r in range(rank)) ** 2
        for h in range(d_mid)
        for j in range(d)
    )
    return {
        "err": err,
        "info_bits": info,
        "knee_bits": knee,
        "u_l2": math.sqrt(sum(a * a for a in u_flat)),
        "v_l2": math.sqrt(sum(a * a for a in v_flat)),
        "dw_frob": math.sqrt(dw_sq),
        "hessian_top": hess_top,
        "steps_run": t,
        "counting_bound_all_ok": counting_ok,
    }


def run_experiment_b() -> dict[str, object]:
    log2_ks = [float(int(round(math.log2(k)))) for k in KAPPAS]
    all_counting_ok = True

    # Track B1: Bilinear linear probe (d=8, M=8, Adam, 5 seeds, rank1_dominant)
    b1_rows = []
    for k in KAPPAS:
        runs = [
            train_linear(*make_features(8, 8, k, seed=100 + s, mode="rank1_dominant")[:2], optimizer="adam", steps=3500, lr=0.25)
            for s in range(5)
        ]
        all_counting_ok = all_counting_ok and all(bool(r["counting_bound_all_ok"]) for r in runs)
        b1_rows.append(
            {
                "kappa": k,
                "log2_kappa": int(round(math.log2(k))),
                "mean_info_bits": round(sum(float(r["info_bits"]) for r in runs) / len(runs), 4),
                "mean_knee_bits": round(sum(float(r["knee_bits"]) for r in runs) / len(runs), 4),
                "seed_knees": [int(r["knee_bits"]) for r in runs],
                "mean_w_l2": round(sum(float(r["w_l2"]) for r in runs) / len(runs), 4),
                "mean_wq50": round(sum(float(r["wq50"]) for r in runs) / len(runs), 4),
                "mean_hessian_top": round(sum(float(r["hessian_top"]) for r in runs) / len(runs), 5),
            }
        )
    b1_knees = [float(r["mean_knee_bits"]) for r in b1_rows]
    b1_wq50s = [float(r["mean_wq50"]) for r in b1_rows]
    b1_log2_w = [math.log2(max(float(r["mean_w_l2"]), 1e-12)) for r in b1_rows]

    # Track B2a: SwiGLU Gate LoRA (d=8, d_mid=8, r=2, M=8, Adam, 3 seeds, rank1_dominant)
    b2a_rows = []
    for k in KAPPAS:
        runs = []
        for s in range(3):
            x_mat, y_vec, _ = make_features(8, 8, k, seed=200 + s, mode="rank1_dominant")
            runs.append(train_swiglu_lora_adam(x_mat, y_vec, d_mid=8, rank=2, steps=1800, lr=0.14, seed=300 + s))
        all_counting_ok = all_counting_ok and all(bool(r["counting_bound_all_ok"]) for r in runs)
        b2a_rows.append(
            {
                "kappa": k,
                "log2_kappa": int(round(math.log2(k))),
                "mean_info_bits": round(sum(float(r["info_bits"]) for r in runs) / len(runs), 4),
                "mean_err": round(sum(float(r["err"]) for r in runs) / len(runs), 4),
                "mean_knee_bits": round(sum(float(r["knee_bits"]) for r in runs) / len(runs), 4),
                "seed_knees": [int(r["knee_bits"]) for r in runs],
                "mean_dw_frob": round(sum(float(r["dw_frob"]) for r in runs) / len(runs), 4),
                "mean_u_l2": round(sum(float(r["u_l2"]) for r in runs) / len(runs), 4),
                "mean_v_l2": round(sum(float(r["v_l2"]) for r in runs) / len(runs), 4),
                "mean_hessian_top": round(sum(float(r["hessian_top"]) for r in runs) / len(runs), 5),
            }
        )
    b2a_knees = [float(r["mean_knee_bits"]) for r in b2a_rows]
    b2a_log2_dw = [math.log2(max(float(r["mean_dw_frob"]), 1e-12)) for r in b2a_rows]

    # Track B2b: Matched SwiGLU Gate LoRA nonlinear-escape control (half_rank_drop)
    b2b_rows = []
    for k in KAPPAS:
        runs = []
        for s in range(3):
            x_mat, y_vec, _ = make_features(8, 8, k, seed=200 + s, mode="half_rank_drop")
            runs.append(train_swiglu_lora_adam(x_mat, y_vec, d_mid=8, rank=2, steps=1500, lr=0.14, seed=300 + s))
        all_counting_ok = all_counting_ok and all(bool(r["counting_bound_all_ok"]) for r in runs)
        b2b_rows.append(
            {
                "kappa": k,
                "log2_kappa": int(round(math.log2(k))),
                "mean_info_bits": round(sum(float(r["info_bits"]) for r in runs) / len(runs), 4),
                "mean_knee_bits": round(sum(float(r["knee_bits"]) for r in runs) / len(runs), 4),
                "seed_knees": [int(r["knee_bits"]) for r in runs],
                "mean_dw_frob": round(sum(float(r["dw_frob"]) for r in runs) / len(runs), 4),
                "mean_hessian_top": round(sum(float(r["hessian_top"]) for r in runs) / len(runs), 5),
            }
        )
    b2b_knees = [float(r["mean_knee_bits"]) for r in b2b_rows]

    # Track B3: Orthogonal negative control (kappa=1, M=d in {8, 16, 32, 64}, 8x info growth)
    b3_rows = []
    for n in ORTH_SIZES:
        runs = [
            train_linear(*make_features(n, n, 1, seed=400 + s, mode="rank1_dominant")[:2], optimizer="adam", steps=1000, lr=0.15)
            for s in range(3)
        ]
        all_counting_ok = all_counting_ok and all(bool(r["counting_bound_all_ok"]) for r in runs)
        b3_rows.append(
            {
                "dim_and_items": n,
                "log2_items": int(round(math.log2(n))),
                "mean_info_bits": round(sum(float(r["info_bits"]) for r in runs) / len(runs), 4),
                "mean_knee_bits": round(sum(float(r["knee_bits"]) for r in runs) / len(runs), 4),
                "seed_knees": [int(r["knee_bits"]) for r in runs],
                "mean_w_l2": round(sum(float(r["w_l2"]) for r in runs) / len(runs), 4),
            }
        )
    b3_log2_m = [float(r["log2_items"]) for r in b3_rows]
    b3_knees = [float(r["mean_knee_bits"]) for r in b3_rows]

    # Track B4: Plain GD stall control at kappa in {1, 4, 16, 64, 256}
    b4_rows = []
    for k in GD_KAPPAS:
        runs = [
            train_linear(*make_features(8, 8, k, seed=100 + s, mode="rank1_dominant")[:2], optimizer="gd", steps=2000, lr=0.12)
            for s in range(3)
        ]
        all_counting_ok = all_counting_ok and all(bool(r["counting_bound_all_ok"]) for r in runs)
        b4_rows.append(
            {
                "kappa": k,
                "log2_kappa": int(round(math.log2(k))),
                "mean_info_bits": round(sum(float(r["info_bits"]) for r in runs) / len(runs), 4),
                "mean_knee_bits": round(sum(float(r["knee_bits"]) for r in runs) / len(runs), 4),
                "mean_w_l2": round(sum(float(r["w_l2"]) for r in runs) / len(runs), 4),
                "mean_hessian_top": round(sum(float(r["hessian_top"]) for r in runs) / len(runs), 5),
            }
        )

    return {
        "counting_bound_all_ok": all_counting_ok,
        "track_b1_bilinear_probe_adam": {
            "dim": 8,
            "items": 8,
            "seeds": 5,
            "spectrum": "rank1_dominant (s_0=1, s_{1..7}=1/kappa)",
            "rows": b1_rows,
            "stored_info_constant_8_bits": all(r["mean_info_bits"] == 8.0 for r in b1_rows),
            "knee_vs_log2_kappa_slope_all": round(ols_slope(log2_ks, b1_knees), 4),
            "knee_vs_log2_kappa_slope_k_ge_4": round(ols_slope(log2_ks[2:], b1_knees[2:]), 4),
            "wq50_vs_log2_kappa_slope_k_ge_4": round(ols_slope(log2_ks[2:], b1_wq50s[2:]), 4),
            "log2_w_l2_vs_log2_kappa_slope_k_ge_4": round(ols_slope(log2_ks[2:], b1_log2_w[2:]), 4),
            "knee_vs_log2_kappa_pearson": round(pearson(log2_ks, b1_knees), 4),
        },
        "track_b2a_swiglu_lora_near_singular": {
            "dim": 8,
            "d_mid": 8,
            "rank": 2,
            "params": 32,
            "items": 8,
            "seeds": 3,
            "spectrum": "rank1_dominant (L27-like pr -> 1)",
            "rows": b2a_rows,
            "memorized_k1_to_k64_all_8_bits": all(r["mean_info_bits"] == 8.0 for r in b2a_rows[:7]),
            "knee_vs_log2_kappa_slope_all": round(ols_slope(log2_ks, b2a_knees), 4),
            "knee_vs_log2_kappa_slope_k_ge_4": round(ols_slope(log2_ks[2:], b2a_knees[2:]), 4),
            "knee_vs_log2_kappa_slope_memorized_k8_to_k64": round(ols_slope(log2_ks[3:7], b2a_knees[3:7]), 4),
            "log2_dw_vs_log2_kappa_slope_all": round(ols_slope(log2_ks, b2a_log2_dw), 4),
            "knee_vs_log2_kappa_pearson": round(pearson(log2_ks, b2a_knees), 4),
        },
        "track_b2b_swiglu_lora_nonlinear_escape": {
            "dim": 8,
            "d_mid": 8,
            "rank": 2,
            "params": 32,
            "items": 8,
            "seeds": 3,
            "spectrum": "half_rank_drop (L24-like sufficient well-conditioned subspace)",
            "rows": b2b_rows,
            "stored_info_constant_8_bits": all(r["mean_info_bits"] == 8.0 for r in b2b_rows),
            "knee_vs_log2_kappa_slope_all": round(ols_slope(log2_ks, b2b_knees), 4),
            "knee_vs_log2_kappa_slope_k_ge_16": round(ols_slope(log2_ks[4:], b2b_knees[4:]), 4),
        },
        "track_b3_orthogonal_capacity_control": {
            "kappa": 1,
            "seeds": 3,
            "rows": b3_rows,
            "info_growth_factor": 8.0,
            "knee_vs_log2_items_slope": round(ols_slope(b3_log2_m, b3_knees), 4),
            "max_mean_knee_bits": max(b3_knees),
        },
        "track_b4_plain_gd_stall_control": {
            "dim": 8,
            "items": 8,
            "seeds": 3,
            "lr": 0.12,
            "steps": 2000,
            "rows": b4_rows,
        },
    }


if __name__ == "__main__":
    print(json.dumps(run_experiment_b(), indent=2))
