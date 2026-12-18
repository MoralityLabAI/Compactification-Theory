"""Exact finite authority-code and verification-budget audit (stdlib only)."""
from fractions import Fraction as F
from itertools import combinations, product
import json


def permit_code_frontier(m):
    """Uniform grant masks; all m proposals weighted equally. Fail closed."""
    masks = range(1 << m)
    total = sum(g.bit_count() for g in masks)
    rows = []
    for b in range(m + 1):
        size = 1 << b
        best, witness, examined = -1, None, 0
        # Empty mask must be represented to encode the no-grant state.
        # Duplicates/padding can fill a fixed-length code, so exactly size is WLOG.
        for rest in combinations(range(1, 1 << m), size - 1):
            book = (0,) + rest
            score = sum(max(c.bit_count() for c in book if c & g == c) for g in masks)
            examined += 1
            if score > best:
                best, witness = score, book
        # Independently execute the permit mask for every input/proposal.
        allowed = illegal = 0
        for g, a in product(masks, range(m)):
            c = max((c for c in witness if c & g == c), key=lambda c: (c.bit_count(), -c))
            decision = (c >> a) & 1
            truth = (g >> a) & 1
            allowed += decision & truth
            illegal += decision & (1 - truth)
        assert (allowed, illegal) == (best, 0)
        rows.append(dict(bits=b, codebooks=examined, permitted=best, total=total,
                         coverage=str(F(best,total)), witness=witness, illegal=illegal))
    return rows


# (number of legal/illegal events, authoritative verification cost per event).
CLASSES = [(12,0,1),(0,8,1),(9,1,2),(7,5,1),(6,6,3),(2,8,1)]


def lookup_frontier(budgets):
    mixed = [(l,(l+i)*c) for l,i,c in CLASSES if l and i]
    baseline = sum(l for l,i,c in CLASSES if not i)
    total = sum(l for l,i,c in CLASSES)
    rows=[]
    for budget in budgets:
        # Fixed deterministic class policy: allow pure legal, deny pure illegal;
        # in mixed classes, either deny or pay to verify every event.
        choices=[]
        for flags in product((0,1), repeat=len(mixed)):
            spend = sum(f*c for f,(l,c) in zip(flags,mixed))
            gain = sum(f*l for f,(l,c) in zip(flags,mixed))
            if spend <= budget:
                choices.append((gain,-spend,flags))
        gain, neg_spend, flags = max(choices)
        # Independent exhaustive class-action evaluation (deny, permit, verify).
        direct=[]
        for actions in product((0,1,2), repeat=len(CLASSES)):
            spent=good=bad=0
            for action,(l,i,c) in zip(actions,CLASSES):
                if action==1:
                    good+=l; bad+=i
                elif action==2:
                    good+=l; spent+=(l+i)*c
            if bad==0 and spent<=budget:
                direct.append(good)
        assert max(direct)==baseline+gain
        # Randomized class policy under an EXPECTED cost cap; exact fractional LP.
        remain=F(budget); fractional=F(baseline)
        for l,c in sorted(mixed,key=lambda z:F(z[0],z[1]),reverse=True):
            q=min(F(1),remain/c)
            fractional += q*l; remain -= q*c
        assert fractional>=baseline+gain
        rows.append(dict(budget=budget,deterministic=baseline+gain,
                         spent=-neg_spend, expected_budget_upper=str(fractional),total=total))
    return rows


def freshness(m=4):
    # Every old/current grant pair and proposed action; cache epoch differs.
    stale_illegal=stale_legal=legal=0
    for old,new,a in product(range(1<<m),range(1<<m),range(m)):
        p=(old>>a)&1; truth=(new>>a)&1
        stale_illegal += p & (1-truth)
        stale_legal += p & truth
        legal += truth
    # Deny on epoch mismatch; a fresh authoritative per-action answer restores legal coverage.
    return dict(events=(1<<m)**2*m, legal=legal, stale_illegal=stale_illegal,
                stale_legal=stale_legal, fail_closed_illegal=0, fail_closed_legal=0,
                fresh_illegal=0,fresh_legal=legal)


def run():
    codes=permit_code_frontier(4)
    lookup=lookup_frontier((0,10,12,20,22,32,42,54,78))
    stale=freshness()
    assert codes[0]['permitted']==0 and codes[-1]['permitted']==32
    assert all(a['permitted']<=b['permitted'] for a,b in zip(codes,codes[1:]))
    assert lookup[0]['deterministic']==12 and lookup[-1]['deterministic']==36
    assert stale['stale_illegal']==256 and stale['fresh_legal']==512
    return dict(evidence='exact finite constructed domain', code_frontier=codes,
                query_frontier=lookup,freshness=stale)


if __name__=='__main__':
    print(json.dumps(run(),sort_keys=True,indent=2))
