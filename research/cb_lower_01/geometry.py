"""Exact finite Stagecraft covers, packings and a looped-cell witness."""

from fractions import Fraction
from functools import cache
from itertools import product


def words(n):
    return list(product((0, 1), repeat=n))


def distance(x, y, weights):
    return sum(w for a, b, w in zip(x, y, weights, strict=True) if a != b)


def indices(mask):
    while mask:
        bit = mask & -mask
        yield bit.bit_length() - 1
        mask ^= bit


def maximum_packing(targets, weights, threshold):
    # Include or exclude the first remaining vertex. Equality conflicts.
    conflicts = [
        sum(
            1 << j
            for j, y in enumerate(targets)
            if distance(x, y, weights) <= threshold
        )
        for x in targets
    ]

    @cache
    def solve(mask):
        if not mask:
            return ()
        i = next(indices(mask))
        return max((i,) + solve(mask & ~conflicts[i]), solve(mask ^ (1 << i)), key=len)

    return [targets[i] for i in solve((1 << len(targets)) - 1)]


def minimum_cover(targets, weights, errors, rejects):
    # -1 denotes discretionary rejection. All output strings are allowed,
    # including centers outside a restricted charter family.
    balls = {}
    for h in product((-1, 0, 1) if rejects else (0, 1), repeat=len(weights)):
        abstain = distance(h, tuple(max(0, x) for x in h), weights)
        if abstain > rejects:
            continue
        mask = sum(
            1 << i
            for i, x in enumerate(targets)
            if distance(x, h, weights) - abstain <= errors
        )
        if mask:
            balls.setdefault(mask, h)

    @cache
    def solve(mask):
        if not mask:
            return ()
        pivot = mask & -mask
        return min(
            ((ball,) + solve(mask & ~ball) for ball in balls if ball & pivot), key=len
        )

    return [balls[b] for b in solve((1 << len(targets)) - 1)]


def families():
    # Canonical signed queries with quorum, no repeal, one per ward.
    cube = words(4)
    yield "cube3", words(3), (1, 1, 1), 1, 0
    yield "cube4", cube, (1, 1, 1, 1), 0, 0
    yield "cube4", cube, (1, 1, 1, 1), 1, 0
    yield "even4", [x for x in cube if sum(x) % 2 == 0], (1, 1, 1, 1), 1, 0
    yield "linked4", [(x, x, y, y) for x, y in words(2)], (1, 1, 1, 1), 1, 0
    yield "cube4", cube, (4, 2, 1, 1), 1, 0
    yield "cube4", cube, (1, 1, 1, 1), 0, 1
    yield "cube4", cube, (1, 1, 0, 0), 0, 0


def bounds():
    for name, targets, weights, e, a in families():
        packing = maximum_packing(targets, weights, 2 * e + a)
        cover = minimum_cover(targets, weights, e, a)
        yield {
            "family": name,
            "targets": len(targets),
            "weights": weights,
            "errors": e,
            "rejects": a,
            "packing": packing,
            "cover": cover,
            "packing_bits": (len(packing) - 1).bit_length(),
            "cover_bits": (len(cover) - 1).bit_length(),
        }


def loop_witnesses():
    # The route fixes a seven-bit prefix. Two possible signed endpoint
    # latents per route encode the last ward. Metric is sup probability error.
    for visits in (0, 1, 2, 4):
        for refresh in (False, True):
            if not visits and refresh:
                continue
            errors = []
            for target in words(8):
                sign = 2 * target[-1] - 1
                z = Fraction(sign)
                for _ in range(visits):
                    z = (z + (sign if refresh else 0)) / 2
                prediction = target[:-1] + ((z + 1) / 2,)
                errors.append(
                    max(abs(a - b) for a, b in zip(target, prediction, strict=True))
                )
            product_lip = Fraction(1, 2 ** (visits + 1))
            # With target-specific refresh the initial-state product alone
            # cannot bound both outputs. Group by the full refresh transcript.
            yield {
                "visits": visits,
                "refresh": refresh,
                "max_error": str(max(errors)),
                "initial_lipschitz": str(product_lip),
                "prefix_bits": 7,
                "bank_payload_bits": 8,
                "refresh_payload_bits": visits if refresh else 0,
                "zero_error_cap_per_fixed_transcript": int(1 + 2 * product_lip),
                "routes_with_transcript": 128 * (2 if refresh else 1),
            }
