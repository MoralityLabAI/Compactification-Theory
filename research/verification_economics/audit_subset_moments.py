"""VESC-12: labeled subset moments for asymmetric audits."""
from fractions import Fraction as F
from itertools import product


def moments(dist,n):
    return tuple(sum(p for z,p in enumerate(dist) if z&a==a) for a in range(1<<n))


def invert(mu,n):
    return tuple(sum((-1)**((a^z).bit_count())*mu[a] for a in range(1<<n) if a&z==z)
                 for z in range(1<<n))


def metrics(mu,s,a,n):
    return (sum(mu[a|(1<<i)] for i in range(n) if s&(1<<i)), mu[a]-mu[s])


def census():
    checks=0
    for n in range(1,6):
        for z in range(1<<n):
            d=tuple(F(i==z) for i in range(1<<n))
            mu=moments(d,n)
            assert invert(mu,n)==d
            checks+=1
            for s in range(1,1<<n):
                for a in range(1,1<<n):
                    if a&s!=a:
                        continue
                    pass_=int(a&z==a)
                    assert metrics(mu,s,a,n)==(pass_*(s&z).bit_count(),pass_*int(s&z!=s))
                    checks+=1
    # Identical K=1 laws; one known valid item changes optimal singleton design.
    ds=[(F(0),F(1),F(0),F(0)),(F(0),F(0),F(1),F(0))]
    actions=(F(1,3),F(1,2),F(2,3))
    utilities=[]
    for d in ds:
        mu=moments(d,2)
        utilities.append(tuple(p*metrics(mu,3,1,2)[0]+(1-p)*metrics(mu,3,2,2)[0] for p in actions))
    assert sum(max(v) for v in utilities)/2==F(2,3)
    assert max(sum(v[i] for v in utilities)/2 for i in range(3))==F(1,2)
    checks+=2
    return checks


if __name__=='__main__':
    print(f'{census()} exact checks; labeled-moment obstruction regret=1/6')
