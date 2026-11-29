"""Exact exchangeable audit-continuation quotient census."""
from fractions import Fraction as F
from itertools import product
from math import prod, comb
from collections import defaultdict


def count_vectors(ns, k):
    return {x for x in product(*(range(n+1) for n in ns)) if sum(x) == k}


def census():
    cases = 0
    for ns in ((2,2),(2,3),(3,3),(2,2,2),(3,3,2),(4,4)):
        n = sum(ns)
        signatures = defaultdict(set)
        for labels in product(range(2), repeat=n):
            counts = []
            j = 0
            for s in ns:
                counts.append(sum(labels[j:j+s]))
                j += s
            k = sum(labels)
            signatures[k].add(tuple(F(a,b) for a,b in zip(counts,ns)))
        for k in range(n+1):
            assert len(signatures[k]) == len(count_vectors(ns,k))
            cases += 1
        assert sum(map(len,signatures.values())) == prod(s+1 for s in ns)
        cases += 1
    assert len(count_vectors((4,4),2)) == 3
    assert comb(8,2) == 28
    print(f'{cases+2} exact quotient checks; 28 labelings -> 3 count classes')


if __name__ == '__main__':
    census()
