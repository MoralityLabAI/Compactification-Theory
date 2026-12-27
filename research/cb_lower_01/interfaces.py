"""Overlap contracts for a finite directed chain and a cyclic obstruction."""

from geometry import distance, maximum_packing, minimum_cover, words


def relay(error, first_slack, second_slack):
    # Archive (four wards) -> desk (four) -> cast (last three).
    # Desk and cast both owe 'error' to truth. Overlap budgets cap their
    # drift relative to the preceding node. All costs here are payload bits.
    r = min(error, first_slack)
    s = min(error, r + second_slack)
    edges = []
    for n, radius in ((4, r), (3, s)):
        w = (1,) * n
        pack = maximum_packing(words(n), w, 2 * radius)
        cover = minimum_cover(words(n), w, radius, 0)
        edges.append(
            {
                "radius": radius,
                "packing": len(pack),
                "cover": len(cover),
                "lower_bits": (len(cover) - 1).bit_length(),
            }
        )

    def majority_tail(x):
        return (int(sum(x[-3:]) >= 2),) * 3

    # Explicit joint code, tested on all worlds. The second message is a
    # function only of the desk state. The decoder gets no archive pointer.
    trace = []
    for x in words(4):
        m = x if r == 0 else (x[0], majority_tail(x)[0])
        desk = m if r == 0 else (m[0],) + (m[1],) * 3
        k = desk[-3:] if s == 0 else (majority_tail(desk)[0],)
        cast = k if s == 0 else k * 3
        errors = (
            distance(x, desk, (1,) * 4),
            distance(x[-3:], cast, (1,) * 3),
            distance(desk[-3:], cast, (1,) * 3),
        )
        if errors[0] > r or errors[1] > error or errors[2] > second_slack:
            raise ValueError("truth or overlap contract violated")
        if (len(m), len(k)) != tuple(edge["lower_bits"] for edge in edges):
            raise ValueError("joint scheme did not match both cut bounds")
        trace.append(
            {
                "world": x,
                "first": m,
                "second": k,
                "desk": desk,
                "cast": cast,
                "errors": errors,
            }
        )
    return {
        "truth_error": error,
        "overlap": [first_slack, second_slack],
        "edges": edges,
        "total": sum(e["lower_bits"] for e in edges),
        "trace": trace,
    }


def cycle(odd):
    # Relations on (a,b), (b,c), (c,a), with a possible final flip.
    cells = [(0, 1, 0), (1, 2, 0), (2, 0, int(odd))]
    projections = {i: [] for i in range(3)}
    for i, j, parity in cells:
        local = [(a, b) for a, b in words(2) if a ^ b == parity]
        projections[i].append(sorted({a for a, _ in local}))
        projections[j].append(sorted({b for _, b in local}))
    return {
        "cells": cells,
        "matching_projections": all(a == b for a, b in projections.values()),
        "sections": [x for x in words(3) if all(x[i] ^ x[j] == p for i, j, p in cells)],
    }


def graph_results():
    return {
        "relays": [relay(*c) for c in ((0, 0, 0), (1, 0, 0), (1, 0, 1), (1, 1, 0))],
        "cycles": [cycle(False), cycle(True)],
    }
