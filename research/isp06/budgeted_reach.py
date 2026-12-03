"""Finite rational support signatures for an l1 coefficient budget.

All observations are declared before quotienting. Equality certifies these
observations only. A dynamic quotient needs a separate successor check.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from fractions import Fraction

Vector = tuple[Fraction, ...]
Matrix = tuple[Vector, ...]


def rational(value: int | Fraction) -> Fraction:
    if isinstance(value, bool) or not isinstance(value, (int, Fraction)):
        raise TypeError("use exact integers or Fractions")
    result = Fraction(value)
    if max(abs(result.numerator).bit_length(), result.denominator.bit_length()) > 4096:
        raise ValueError("input rational exceeds the 4096-bit cap")
    return result


def vector(values: Iterable[int | Fraction]) -> Vector:
    result = tuple(rational(value) for value in values)
    if not 1 <= len(result) <= 64:
        raise ValueError("vector dimension must be 1..64")
    return result


def matrix(rows: Iterable[Iterable[int | Fraction]]) -> Matrix:
    result = tuple(vector(row) for row in rows)
    if not 1 <= len(result) <= 64 or len({len(row) for row in result}) != 1:
        raise ValueError("matrix must be rectangular with 1..64 rows")
    return result


def dot(left: Vector, right: Vector) -> Fraction:
    if len(left) != len(right):
        raise ValueError("dot product shape mismatch")
    return sum((a * b for a, b in zip(left, right, strict=True)), Fraction(0))


def matvec(operator: Matrix, state: Vector) -> Vector:
    return tuple(dot(row, state) for row in operator)


@dataclass(frozen=True)
class ObservationProtocol:
    degree: int
    budget: Fraction
    directions: tuple[Vector, ...]

    def __post_init__(self) -> None:
        if isinstance(self.degree, bool) or not isinstance(self.degree, int) or not 0 <= self.degree <= 63:
            raise ValueError("degree must be an integer in 0..63")
        object.__setattr__(self, "budget", rational(self.budget))
        object.__setattr__(self, "directions", matrix(self.directions))
        if self.budget < 0:
            raise ValueError("coefficient l1 budget must be nonnegative")
        if any(sum(map(abs, u)) > 1 for u in self.directions):
            raise ValueError("observer directions must have l1 norm at most one")


@dataclass(frozen=True)
class SupportSignature:
    protocol: ObservationProtocol
    values: Vector

    def __post_init__(self) -> None:
        object.__setattr__(self, "values", vector(self.values))
        if len(self.values) != len(self.protocol.directions) or any(x < 0 for x in self.values):
            raise ValueError("support signature shape or sign mismatch")


def observed_columns(operator: Sequence[Sequence[int | Fraction]], readout: Sequence[Sequence[int | Fraction]],
                     seed: Sequence[int | Fraction], degree: int) -> tuple[Vector, ...]:
    t, c, state = matrix(operator), matrix(readout), vector(seed)
    if len(t) != len(t[0]) or len(t) != len(state) or len(c[0]) != len(state):
        raise ValueError("operator/readout/seed shape mismatch")
    if isinstance(degree, bool) or not isinstance(degree, int) or not 0 <= degree <= 63:
        raise ValueError("degree must be an integer in 0..63")
    columns = []
    for _ in range(degree + 1):
        columns.append(matvec(c, state))
        state = matvec(t, state)
    return tuple(columns)


def signature_from_columns(columns: Sequence[Sequence[int | Fraction]],
                           protocol: ObservationProtocol) -> SupportSignature:
    cols = matrix(columns)
    if len(cols) != protocol.degree + 1 or len(cols[0]) != len(protocol.directions[0]):
        raise ValueError("columns must match the declared degree and observer dimension")
    values = tuple(protocol.budget * max(abs(dot(u, col)) for col in cols) for u in protocol.directions)
    return SupportSignature(protocol, values)


def signature(operator: Sequence[Sequence[int | Fraction]], readout: Sequence[Sequence[int | Fraction]],
              seed: Sequence[int | Fraction], protocol: ObservationProtocol) -> SupportSignature:
    return signature_from_columns(observed_columns(operator, readout, seed, protocol.degree), protocol)


def support_witness(columns: Sequence[Sequence[int | Fraction]], direction: Sequence[int | Fraction],
                    budget: int | Fraction) -> tuple[Fraction, Vector]:
    """An exact maximizing coefficient vector, independently replayable."""
    cols, u, bound = matrix(columns), vector(direction), rational(budget)
    if bound < 0 or len(cols[0]) != len(u):
        raise ValueError("support witness dimension or budget mismatch")
    products = tuple(dot(u, col) for col in cols)
    index = max(range(len(cols)), key=lambda k: abs(products[k]))
    coefficients = [Fraction(0)] * len(cols)
    coefficients[index] = bound if products[index] >= 0 else -bound
    return bound * abs(products[index]), tuple(coefficients)


def replay(columns: Sequence[Sequence[int | Fraction]], coefficients: Sequence[int | Fraction],
           budget: int | Fraction) -> Vector:
    cols, coeffs, bound = matrix(columns), vector(coefficients), rational(budget)
    if len(cols) != len(coeffs) or bound < 0 or sum(map(abs, coeffs)) > bound:
        raise ValueError("polynomial fails the degree/total coefficient budget")
    return tuple(sum((a * col[i] for a, col in zip(coeffs, cols, strict=True)), Fraction(0))
                 for i in range(len(cols[0])))


def distance(left: SupportSignature, right: SupportSignature) -> Fraction:
    if left.protocol != right.protocol:
        raise ValueError("compare signatures under one fixed observation protocol")
    return max(abs(a - b) for a, b in zip(left.values, right.values, strict=True))


def quotient(signatures: Sequence[SupportSignature]) -> dict:
    if not signatures or len(signatures) > 4096:
        raise ValueError("provide 1..4096 signatures")
    if any(s.protocol != signatures[0].protocol for s in signatures):
        raise ValueError("quotient requires one common observation protocol")
    classes: dict[Vector, list[int]] = {}
    for index, item in enumerate(signatures):
        classes.setdefault(item.values, []).append(index)
    groups = tuple(tuple(indices) for indices in classes.values())
    ids = [0] * len(signatures)
    for label, indices in enumerate(groups):
        for index in indices:
            ids[index] = label
    return {"classes": groups, "class_ids": tuple(ids), "class_count": len(groups),
            "minimal_fixed_length_code_bits": (len(groups) - 1).bit_length(),
            "scope": "exact_declared_support_observations_on_supplied_states"}


def distance_matrix(signatures: Sequence[SupportSignature]) -> tuple[Vector, ...]:
    if not 1 <= len(signatures) <= 256:
        raise ValueError("distance matrix requires 1..256 states")
    return tuple(tuple(distance(a, b) for b in signatures) for a in signatures)


def matched_column_bound(left: Sequence[Sequence[int | Fraction]],
                         right: Sequence[Sequence[int | Fraction]], budget: int | Fraction) -> Fraction:
    """Upper bound for full l-infinity Hausdorff distance via matched coefficients."""
    a, b, bound = matrix(left), matrix(right), rational(budget)
    if len(a) != len(b) or len(a[0]) != len(b[0]) or bound < 0:
        raise ValueError("matched column dimensions or budget mismatch")
    return bound * max(abs(x - y) for col_a, col_b in zip(a, b, strict=True)
                       for x, y in zip(col_a, col_b, strict=True))


def transition_quotient(signatures: Sequence[SupportSignature], successors: Sequence[int]) -> dict:
    """Audit a successor-closed finite domain before claiming quotient dynamics.

    Uses the repository's existing controlled quotient checker for the final
    commuting-square replay. A collision returns its explicit state witness.
    """
    from research.ingression_dynamics_v1.quotient import commutes

    part = quotient(signatures)
    if len(successors) != len(signatures) or any(
        isinstance(j, bool) or not isinstance(j, int) or not 0 <= j < len(signatures) for j in successors
    ):
        raise ValueError("successors must remain inside the declared finite domain")
    ids = part["class_ids"]
    macro = {}
    representatives = {}
    for i, j in enumerate(successors):
        if ids[i] in macro and macro[ids[i]] != ids[j]:
            return {"commutes": False, "collision": [representatives[ids[i]], i], "partition": part}
        macro[ids[i]], representatives[ids[i]] = ids[j], i
    valid = commutes({"step": dict(enumerate(successors))}, {"step": macro}, dict(enumerate(ids)))
    return {"commutes": bool(valid), "macro_successors": macro, "partition": part}
