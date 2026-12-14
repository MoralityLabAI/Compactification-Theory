"""AC-05: finite authority-continuation sufficiency and refresh cost."""
from itertools import product
import json


def groups(keys):
    index = {}
    for i, key in enumerate(keys):
        index.setdefault(key, []).append(i)
    return tuple(tuple(v) for v in index.values())


def labels(part, n):
    out = [None] * n
    for j, block in enumerate(part):
        for s in block:
            out[s] = j
    return tuple(out)


def refine(outputs, transitions):
    n = len(outputs)
    part = groups(outputs)
    chain = [part]
    while True:
        z = labels(part, n)
        nxt = groups((outputs[s], *(z[t[s]] for t in transitions)) for s in range(n))
        if nxt == part:
            return chain
        assert all(len({z[s] for s in block}) == 1 for block in nxt)
        chain.append(nxt)
        part = nxt
        assert len(chain) <= n - len(chain[0]) + 1


def words(k, h):
    for d in range(h + 1):
        yield from product(range(k), repeat=d)


def endpoint(s, word, transitions):
    for e in word:
        s = transitions[e][s]
    return s


def direct_partition(outputs, transitions, h):
    roster = tuple(words(len(transitions), h))
    return groups(tuple(outputs[endpoint(s, w, transitions)] for w in roster)
                  for s in range(len(outputs)))


def partitions(n):
    blocks = []
    def rec(i):
        if i == n:
            yield tuple(tuple(b) for b in blocks)
            return
        for b in blocks:
            b.append(i)
            yield from rec(i + 1)
            b.pop()
        blocks.append([i])
        yield from rec(i + 1)
        blocks.pop()
    yield from rec(0)


def fixture(name, outputs, transitions):
    n = len(outputs)
    chain = refine(outputs, transitions)
    checks = 0
    for h, part in enumerate(chain + [chain[-1]]):
        assert part == direct_partition(outputs, transitions, h)
        checks += 1
    stable = chain[-1]
    z = labels(stable, n)
    closure_checks = 0
    for block in stable:
        assert len({outputs[s] for s in block}) == 1
        for t in transitions:
            assert len({z[t[s]] for s in block}) == 1
            closure_checks += 1
    # Independent enumeration of every possible partition tests minimality.
    valid = []
    tested = 0
    for p in partitions(n):
        tested += 1
        q = labels(p, n)
        if all(len({outputs[s] for s in b}) == 1 and
               all(len({q[t[s]] for s in b}) == 1 for t in transitions)
               for b in p):
            valid.append(p)
            assert all(len({z[s] for s in b}) == 1 for b in p)
    assert min(map(len, valid)) == len(stable)
    return dict(name=name, outputs=outputs, transitions=transitions,
                class_counts=[len(p) for p in chain],
                minimum_bits=(len(stable)-1).bit_length(), stable_partition=stable,
                direct_word_checks=checks, closure_checks=closure_checks,
                partitions_tested=tested, valid_partitions=len(valid))


def refresh_cost(part, masks, m):
    # One independent query event for each initial state, time and action.
    cost = 0
    free = 0
    for block in part:
        for row in masks:
            for i in range(m):
                count = sum((row[s] >> i) & 1 for s in block)
                if count == len(block):
                    free += count
                elif count:
                    cost += len(block)
    return cost, free


def replay(part, masks, m):
    # Independent direct execution of the all-mixed-cells-verify policy.
    queries = legal = denied = 0
    z = labels(part, len(masks[0]))
    for row in masks:
        for s, x in enumerate(row):
            for i in range(m):
                compatible = [j for j in range(len(row)) if z[j] == z[s]]
                bits = {(row[j] >> i) & 1 for j in compatible}
                truth = (x >> i) & 1
                if len(bits) == 1:
                    decision = next(iter(bits))
                else:
                    queries += 1
                    decision = truth
                assert decision == truth
                legal += decision
                denied += 1 - decision
    return queries, legal, denied


def frontier(outputs, tick, m, max_h):
    n = len(outputs)
    parts = tuple(partitions(n))
    masks = [tuple(outputs[endpoint(s, (0,) * h, (tick,))] for s in range(n))
             for h in range(max_h + 1)]
    result = []
    for h in range(max_h + 1):
        panel = masks[:h+1]
        current = groups(outputs)
        costs = [refresh_cost(p, panel, m) for p in parts]
        rows = []
        for b in range((n-1).bit_length()+1):
            # One encoder selected for entire time panel, before proposal/time.
            cost, negfree, witness = min((c, -f, p) for p,(c,f) in zip(parts,costs)
                                          if len(p) <= 1 << b)
            q, legal, denied = replay(witness, panel, m)
            assert q == cost and legal + denied == n*(h+1)*m
            if len(current) <= 1 << b:
                current_cost = refresh_cost(current, panel, m)[0]
                assert cost <= current_cost
            else:
                current_cost = None
            rows.append(dict(bits=b, work=cost, free_legal=-negfree,
                             current_mask_work=current_cost, witness=witness))
        result.append(dict(horizon=h, events=n*(h+1)*m, legal=legal, rows=rows))
    return result


def run():
    timer_outputs = tuple(int(r > 0) for r in range(8))
    timer_tick = tuple(max(0, r-1) for r in range(8))
    # Two externally governed timers of different maximum lengths.
    states = tuple(product(range(2), range(4)))
    two_outputs = tuple(int(a>0) + 2*int(b>0) for a,b in states)
    two_tick = tuple(states.index((max(a-1,0),max(b-1,0))) for a,b in states)
    # An independent bookkeeping flag is irrelevant to authority.
    flagged = tuple(product(range(4), range(2)))
    flagged_out = tuple(int(r>0) for r,f in flagged)
    flagged_tick = tuple(flagged.index((max(r-1,0),f)) for r,f in flagged)
    toggle = tuple(flagged.index((r,1-f)) for r,f in flagged)
    fixtures = [fixture('timer8',timer_outputs,(timer_tick,tuple(range(8)))),
                fixture('two_timers',two_outputs,(two_tick,tuple(range(8)))),
                fixture('irrelevant_flag',flagged_out,(flagged_tick,toggle))]
    assert [f['class_counts'] for f in fixtures] == [list(range(2,9)),[4,6,8],[2,3,4]]
    assert [f['minimum_bits'] for f in fixtures] == [3,3,2]
    fronts = {'timer8':frontier(timer_outputs,timer_tick,1,6),
              'two_timers':frontier(two_outputs,two_tick,2,2)}
    for h in fronts['timer8']:
        assert h['rows'][-1]['work'] == 0
    assert fronts['two_timers'][2]['rows'][2]['work'] > 0
    return dict(evidence='exact finite constructed domain', fixtures=fixtures, frontiers=fronts)


if __name__ == '__main__':
    print(json.dumps(run(), sort_keys=True, indent=2))
