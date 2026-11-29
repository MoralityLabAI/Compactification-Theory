"""Exact marginal-only certificate-control obstruction."""
from fractions import Fraction as F
from itertools import product


def loss(g, l, x, c):
    return (g + l - x, g + c)


def witness(g, l, c):
    lo, hi = max(0, g+l-1), min(g, l)
    a, b = loss(g,l,lo,c), loss(g,l,hi,c)
    full = (min(a)+min(b))/2
    erased = min((a[0]+b[0])/2, (a[1]+b[1])/2)
    return erased-full


def main():
    grid = [F(i, 8) for i in range(9)]
    maximum = F(0)
    checks = 0
    for g, l, c in product(grid, repeat=3):
        lo, hi = max(0,g+l-1), min(g,l)
        regret = witness(g,l,c)
        assert 0 <= regret <= (hi-lo)/4 <= F(1,8)
        maximum = max(maximum, regret)
        checks += 1
    assert maximum == witness(F(1,2), F(1,2), F(1,4)) == F(1,8)
    print(f'{checks} grid cells; sharp regret={maximum}')


if __name__ == '__main__':
    main()
