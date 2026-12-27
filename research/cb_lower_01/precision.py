"""Exact dyadic qualification of a two-state learner, separate from the frontier."""

from fractions import Fraction as Q
from itertools import product

GAIN = Q(3, 4)
REGIMES = {"rank_one": Q(0), "near_singular": Q(1, 32), "balanced": Q(1, 2)}
PRECISIONS = (6, 10, 18, 24)
TESTS = tuple(product((-4, 0, 4), (1, 2, 4, 6, 8, 9)))


def quantize(x, bits):
    if bits is None:
        return x
    return Q(round(x * (1 << bits)), 1 << bits)


def feature(sigma, visits, bits, common, signal):
    # Exact input and coefficient representation at all tested precisions.
    a, b = (GAIN + sigma) / 2, (GAIN - sigma) / 2
    x, y = Q(common + signal, 16), Q(common - signal, 16)
    for _ in range(visits):
        x, y = quantize(a * x + b * y, bits), quantize(b * x + a * y, bits)
    return (x - y) / 2  # one guard bit, exact


def threshold(sigma, visits, bits):
    demos = [feature(sigma, visits, bits, 0, s) for s in (3, 7)]
    return quantize(sum(demos) / 2, bits)


def certify(sigma, visits, bits):
    half_ulp = Q(1, 2 ** (bits + 1))
    radius = Q(0)
    for _ in range(visits):
        radius = GAIN * radius + half_ulp
    fitted = threshold(sigma, visits, bits)
    exact_fit = threshold(sigma, visits, None)
    finer_fit = threshold(sigma, visits, bits + 1)
    radii = (radius, 2 * radius + half_ulp)
    rows = []
    for c, s in TESTS:
        v = feature(sigma, visits, bits, c, s)
        ref = feature(sigma, visits, None, c, s)
        finer = feature(sigma, visits, bits + 1, c, s)
        scores = (v, v - fitted)
        gold = (ref, ref - exact_fit)
        pred = [q > 0 for q in scores]
        exact = [q > 0 for q in gold]
        certified = [abs(q) > r for q, r in zip(scores, radii, strict=True)]
        stable = [
            a == b for a, b in zip(pred, [finer > 0, finer > finer_fit], strict=True)
        ]
        for i in (0, 1):
            if abs(scores[i] - gold[i]) > radii[i] or (
                certified[i] and pred[i] != exact[i]
            ):
                raise ArithmeticError("unsound error bound")
        rows.append((s > 5, pred, exact, certified, stable))

    def phase(i):
        return {
            "exact_correct": sum(e[i] == y for y, p, e, h, a in rows),
            "fixed_correct": sum(p[i] == y for y, p, e, h, a in rows),
            "flips": sum(p[i] != e[i] for y, p, e, h, a in rows),
            "certified": sum(h[i] for y, p, e, h, a in rows),
            "stable": sum(a[i] for y, p, e, h, a in rows),
            "stable_but_flipped": sum(a[i] and p[i] != e[i] for y, p, e, h, a in rows),
            "radius": str(radii[i]),
        }

    pre, post = phase(0), phase(1)

    def interval(p):
        correct = sum(h[p] and x[p] == y for y, x, e, h, a in rows)
        unknown = sum(not h[p] for y, x, e, h, a in rows)
        return correct, correct + unknown

    lo, hi = interval(0)
    low, high = interval(1)
    return {
        "sigma": str(sigma),
        "visits": visits,
        "fractional_bits": bits,
        "tests": len(rows),
        "exact_threshold": str(exact_fit),
        "fitted_threshold": str(fitted),
        "pre": pre,
        "post": post,
        "certified_gain_counts": [low - hi, high - lo],
    }


def sweep():
    return [
        dict(regime=name, **certify(sigma, visits, f))
        for name, sigma in REGIMES.items()
        for visits in (1, 3)
        for f in PRECISIONS
    ]
