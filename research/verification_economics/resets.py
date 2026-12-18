"""VESC-08: exact costed certificate-reset schedules for a synthetic fault model."""
from fractions import Fraction as F
from itertools import combinations, product
from pathlib import Path
import hashlib
import json


def segment(n, p, eta=F(0)):
    """Expected failures over n decisions, starting with error probability eta."""
    if not 0 <= p <= 1 or not 0 <= eta <= 1 or n < 0:
        raise ValueError("invalid model parameters")
    if p == 0:
        return n * eta
    return n - (1 - eta) * (1 - (1 - p)**n) / p


def balanced(n, m):
    """Partition n decisions into m positive segments, differing by at most one."""
    if not 1 <= m <= n:
        raise ValueError("invalid segment count")
    q, r = divmod(n, m)
    return (q,) * (m - r) + (q + 1,) * r


def optimal(n, p, c, eta=F(0)):
    """Closed form: minimize expected failures plus certificate charges."""
    if c < 0:
        raise ValueError("negative certificate charge")
    return min((sum(segment(l, p, eta) for l in lengths) + (m - 1) * c,
                m - 1, lengths)
               for m in range(1, n + 1) for lengths in [balanced(n, m)])


def loss_schedule(hazards, cuts, c, eta=F(0)):
    """Independent stepwise evaluator; a cut before decision t resets to eta."""
    e = eta
    loss = F(0)
    for t, p in enumerate(hazards):
        if t in cuts:
            e = eta
            loss += c
        loss += e
        e += (1 - e) * p
    return loss


def exhaustive(hazards, c, eta=F(0)):
    """Enumerate all 2^(T-1) deterministic time-based reset schedules."""
    n = len(hazards)
    return min((loss_schedule(hazards, cuts, c, eta), len(cuts), cuts)
               for k in range(n) for cuts in combinations(range(1, n), k))


def dynamic(hazards, c, eta=F(0)):
    """Exact DP for heterogeneous hazards; no latent error observation assumed."""
    n = len(hazards)
    if not n or c < 0 or not 0 <= eta <= 1 or any(not 0 <= p <= 1 for p in hazards):
        raise ValueError("invalid model parameters")
    best = [(F(0), 0, ())] + [None] * n
    for i in range(n):
        e = eta
        seg = F(0)
        for j in range(i + 1, n + 1):
            seg += e
            e += (1 - e) * hazards[j - 1]
            v, k, cuts = best[i]
            candidate = (v + seg + (c if i else 0), k + bool(i), cuts + ((i,) if i else ()))
            if best[j] is None or candidate < best[j]:
                best[j] = candidate
    return best[n]


def receipt():
    checks = 0
    for n, p, c, eta in product(range(1, 9), (F(0), F(1, 10), F(1, 2), F(1)),
                               (F(0), F(1, 4), F(1), F(3)), (F(0), F(1, 5))):
        hazards = (p,) * n
        a = optimal(n, p, c, eta)
        d = dynamic(hazards, c, eta)
        b = exhaustive(hazards, c, eta)
        assert a[:2] == d[:2] == b[:2]
        assert d == b
        cuts = tuple(sum(a[2][:i]) for i in range(1, len(a[2])))
        assert a[0] == loss_schedule(hazards, cuts, c, eta)
        checks += 3
    for hs in product((F(0), F(1, 4), F(3, 4)), repeat=5):
        assert dynamic(hs, F(1, 4), F(1, 10)) == exhaustive(hs, F(1, 4), F(1, 10))
        checks += 1
    panels = []
    for n in (16, 32, 64, 128):
        p, c = F(1, 10), F(1, 4)
        best, resets, lengths = optimal(n, p, c)
        row = dict(horizon=n, resets=resets, segments=list(lengths),
                   no_reset_loss=str(segment(n, p)), optimal_loss=str(best),
                   no_reset_loss_per_step=round(float(segment(n, p)/n), 6),
                   optimal_loss_per_step=round(float(best/n), 6))
        panels.append(row)
        assert best <= segment(n, p)
        assert best == dynamic((p,) * n, c)[0]
        checks += 2
    return dict(evidence="exact synthetic absorbing-fault model; logical utility charges",
                source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                checks=checks, panels=panels)


if __name__ == "__main__":
    print(json.dumps(receipt(), indent=2, sort_keys=True))
