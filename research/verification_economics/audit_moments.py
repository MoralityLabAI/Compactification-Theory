"""VESC-11: factorial-moment audit interface, exact identities and parity witness."""
from fractions import Fraction as F
from itertools import combinations, product
from math import comb


def moments(dist):
    m = len(dist)-1
    return tuple(sum(p*comb(k,a) for k,p in enumerate(dist)) for a in range(m+1))


def invert(mu):
    m = len(mu)-1
    return tuple(sum((-1)**(a-k)*comb(a,k)*mu[a] for a in range(k,m+1)) for k in range(m+1))


def metrics(dist, a):
    m = len(dist)-1
    mu = moments(dist)+(F(0),)
    return ((a*mu[a]+(a+1)*mu[a+1])/comb(m,a), mu[a]/comb(m,a)-dist[-1])


def main():
    checks = 0
    for m in range(1,9):
        for k in range(m+1):
            dist = tuple(F(i==k) for i in range(m+1))
            assert invert(moments(dist)) == dist
            checks += 1
            for a in range(1,m+1):
                audits = tuple(combinations(range(m),a))
                passing = F(sum(max(s)<k for s in audits),len(audits))
                assert metrics(dist,a) == (k*passing,passing*(k<m))
                checks += 1
    ds = []
    for parity in (0,1):
        rows = [x for x in product((0,1),repeat=3) if sum(x)%2==parity]
        ds.append(tuple(F(sum(sum(x)==k for x in rows),len(rows)) for k in range(4)))
    a,b = ds
    assert moments(a)[:3] == moments(b)[:3]
    assert metrics(a,1) == (F(1),F(1,2)) and metrics(b,1) == (F(1),F(1,4))
    assert metrics(a,2) == (F(1,2),F(1,4)) and metrics(b,2) == (F(3,4),F(0))
    checks += 3
    print(f'{checks} exact checks; parity witness: {metrics(a,1)} vs {metrics(b,1)}, then {metrics(a,2)} vs {metrics(b,2)}')


if __name__ == '__main__':
    main()
