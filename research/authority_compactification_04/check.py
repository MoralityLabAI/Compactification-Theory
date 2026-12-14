"""AC-04: exact finite safe-service frontiers, standard library only."""
from itertools import combinations
import json


def partitions(n):
    """All set partitions of n indexed states, with canonical block order."""
    blocks = []

    def rec(i):
        if i == n:
            yield tuple(tuple(b) for b in blocks)
            return
        for block in blocks:
            block.append(i)
            yield from rec(i + 1)
            block.pop()
        blocks.append([i])
        yield from rec(i + 1)
        blocks.pop()

    yield from rec(0)


def cells(states, weights, part):
    """Return free permits and mixed observation/proposal query items."""
    free = 0
    items = []
    for block in part:
        for i, w in enumerate(weights):
            legal = w * sum((states[j] >> i) & 1 for j in block)
            count = w * len(block)
            if legal == count:
                free += legal
            elif legal:
                items.append((count, legal))
    return free, items


def curve(states, weights, part, work):
    free, items = cells(states, weights, part)
    dp = [-1] * (work + 1)
    dp[0] = free
    for cost, gain in items:
        for k in range(work, cost - 1, -1):
            if dp[k - cost] >= 0:
                dp[k] = max(dp[k], dp[k - cost] + gain)
    for k in range(1, work + 1):
        dp[k] = max(dp[k], dp[k - 1])
    return dp



def brute_curve(states, weights, part, work):
    """Independent exhaustive verify/deny policy enumeration for each cell."""
    free = 0
    unresolved = []
    for block in part:
        for i, w in enumerate(weights):
            truth = [(states[j] >> i) & 1 for j in block]
            if all(truth):
                free += len(truth) * w
            elif any(truth):
                unresolved.append((len(truth) * w, sum(truth) * w))
    pairs = [(0, free)]
    for cost, gain in unresolved:
        pairs += [(a + cost, b + gain) for a, b in pairs]
    best = [-1] * (work + 1)
    for a, b in pairs:
        best[a] = max(best[a], b)
    for k in range(1, work + 1):
        best[k] = max(best[k], best[k - 1])
    return best, len(pairs)


def projection(states, indices):
    groups = {}
    for j, x in enumerate(states):
        key = tuple((x >> i) & 1 for i in indices)
        groups.setdefault(key, []).append(j)
    return tuple(tuple(v) for v in groups.values())


def case(name, states, weights):
    m = len(weights)
    n = len(states)
    work = n * sum(weights)
    legal = sum(w for x in states for i, w in enumerate(weights) if (x >> i) & 1)
    opt = [[-1] * (work + 1) for _ in range(m + 1)]
    fixed = [[-1] * (work + 1) for _ in range(m + 1)]
    full_witness = [None] * (m + 1)
    full_work = [work + 1] * (m + 1)
    counts = [0] * (m + 1)
    partition_count = 0
    policy_count = 0
    for part in partitions(n):
        partition_count += 1
        row = curve(states, weights, part, work)
        reference, policies = brute_curve(states, weights, part, work)
        assert row == reference
        policy_count += policies
        # A second exact full-service calculation: every mixed cell must query.
        _, items = cells(states, weights, part)
        exact_work = sum(cost for cost, _ in items)
        assert row.index(legal) == exact_work
        for b in range(m + 1):
            if len(part) <= 1 << b:
                counts[b] += 1
                opt[b] = [max(x, y) for x, y in zip(opt[b], row)]
                if exact_work < full_work[b]:
                    full_work[b] = exact_work
                    full_witness[b] = part
    result = []
    for b in range(m + 1):
        for idx in combinations(range(m), b):
            row = curve(states, weights, projection(states, idx), work)
            fixed[b] = [max(x, y) for x, y in zip(fixed[b], row)]
        assert all(0 <= f <= o <= legal for f, o in zip(fixed[b], opt[b]))
        assert all(x <= y for x, y in zip(opt[b], opt[b][1:]))
        assert opt[b].index(legal) == full_work[b]
        # Independently replay the full-service witness on every state/action.
        part = full_witness[b]
        query = direct = denied = 0
        for block in part:
            for i, w in enumerate(weights):
                values = {(states[j] >> i) & 1 for j in block}
                for j in block:
                    truth = (states[j] >> i) & 1
                    if len(values) == 2:
                        query += w
                        decision = truth  # ideal fresh authoritative query
                    else:
                        decision = next(iter(values))
                    assert decision == truth
                    direct += w * decision
                    denied += w * (1 - decision)
        assert query == full_work[b] and direct == legal and direct + denied == work
        if n == 1 << m and set(states) == set(range(1 << m)):
            theorem = n * sum(sorted(weights)[:m - b])
            assert full_work[b] == fixed[b].index(legal) == theorem
        result.append(dict(bits=b, feasible_partitions=counts[b],
                           full_service_work=full_work[b],
                           coordinate_full_service_work=fixed[b].index(legal),
                           full_witness=part, optimal_curve=opt[b], coordinate_curve=fixed[b]))
    return dict(name=name, states=states, weights=weights, total_events=work,
                legal_events=legal, partitions=partition_count, policy_count=policy_count, rows=result)


def run():
    out = [case('uniform3', tuple(range(8)), (1, 1, 1)),
           case('weighted3', tuple(range(8)), (1, 2, 4)),
           case('singleton4', (0, 1, 2, 4, 8), (1, 1, 1, 1))]
    assert [c['partitions'] for c in out] == [4140, 4140, 52]
    assert out[0]['rows'][1]['optimal_curve'][2] == 5
    assert out[0]['rows'][1]['coordinate_curve'][2] == 4
    assert out[2]['rows'][2]['full_service_work'] == 2
    assert out[2]['rows'][2]['coordinate_full_service_work'] == 6
    return dict(evidence='exact finite constructed domain', cases=out)


if __name__ == '__main__':
    print(json.dumps(run(), sort_keys=True, indent=2))
