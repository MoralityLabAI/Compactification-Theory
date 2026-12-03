import unittest
from fractions import Fraction as F
from itertools import product

from research.isp06.budgeted_reach import (
    ObservationProtocol,
    distance,
    distance_matrix,
    dot,
    matched_column_bound,
    observed_columns,
    quotient,
    replay,
    signature,
    signature_from_columns,
    support_witness,
    transition_quotient,
)
from research.isp06.run import experiment


class BudgetedReachTests(unittest.TestCase):
    def test_support_matches_exhaustive_coefficient_grid_and_attained_witness(self):
        columns = ((F(1, 2), -2), (2, 1), (-1, 3))
        direction = (F(1, 3), F(-2, 3))
        bound, witness = support_witness(columns, direction, 2)
        self.assertEqual(dot(direction, replay(columns, witness, 2)), bound)
        values = []
        for integers in product(range(-4, 5), repeat=3):
            coeffs = tuple(F(k, 2) for k in integers)
            if sum(map(abs, coeffs)) <= 2:
                values.append(dot(direction, replay(columns, coeffs, 2)))
        self.assertEqual(max(values), bound)

    def test_pseudometric_and_zero_equivalence_on_exhaustive_states(self):
        protocol = ObservationProtocol(2, F(3, 2), ((1, 0), (0, 1), (F(1, 2), F(1, 2))))
        states = tuple(product(range(-2, 3), repeat=2))
        signatures = [signature(((0, 0), (F(1, 2), 0)), ((1, 0), (0, 1)), s, protocol) for s in states]
        distances = distance_matrix(signatures)
        ids = quotient(signatures)["class_ids"]
        for i, j, k in product(range(len(states)), repeat=3):
            self.assertLessEqual(distances[i][k], distances[i][j] + distances[j][k])
            self.assertEqual(distances[i][j], distances[j][i])
            self.assertEqual(distances[i][j] == 0, ids[i] == ids[j])

    def test_finite_directions_can_miss_full_set_difference(self):
        protocol = ObservationProtocol(1, F(1), ((1, 0), (0, 1)))
        diamond, square = ((1, 0), (0, 1)), ((1, 1), (1, -1))
        self.assertEqual(distance(signature_from_columns(diamond, protocol), signature_from_columns(square, protocol)), 0)
        refined = ObservationProtocol(1, F(1), ((1, 0), (0, 1), (F(1, 2), F(1, 2))))
        self.assertEqual(distance(signature_from_columns(diamond, refined), signature_from_columns(square, refined)), F(1, 2))

    def test_budget_is_total_l1_not_independent_coefficient_caps(self):
        with self.assertRaises(ValueError):
            replay(((1,), (1,)), (1, 1), 1)
        self.assertEqual(replay(((1,), (1,)), (F(1, 2), F(1, 2)), 1), (1,))

    def test_matched_bound_covers_all_declared_supports(self):
        protocol = ObservationProtocol(2, F(2), ((1, 0), (0, 1), (F(1, 2), F(-1, 2))))
        for a, b in product(range(-2, 3), repeat=2):
            left = ((1, a), (b, 0), (F(1, 2), a + b))
            right = ((0, a), (a, b), (0, a - b))
            actual = distance(signature_from_columns(left, protocol), signature_from_columns(right, protocol))
            self.assertLessEqual(actual, matched_column_bound(left, right, 2))

    def test_signed_seed_has_identical_reachable_set(self):
        protocol = ObservationProtocol(1, F(3), ((1, 0), (0, 1)))
        t, c = ((0, 0), (1, 0)), ((1, 0), (0, 1))
        self.assertEqual(signature(t, c, (1, 2), protocol), signature(t, c, (-1, -2), protocol))

    def test_protocol_custody(self):
        p, q = ObservationProtocol(0, F(1), ((1,),)), ObservationProtocol(0, F(2), ((1,),))
        a, b = signature(((1,),), ((1,),), (1,), p), signature(((1,),), ((1,),), (1,), q)
        with self.assertRaises(ValueError):
            distance(a, b)
        with self.assertRaises(ValueError):
            quotient([a, b])

    def test_transition_requires_closed_domain(self):
        p = ObservationProtocol(0, F(1), ((1,),))
        a = signature(((1,),), ((1,),), (1,), p)
        with self.assertRaises(ValueError):
            transition_quotient([a], [1])

    def test_invalid_shapes_and_rationals(self):
        for budget in (-1, 0.5, True):
            with self.assertRaises((ValueError, TypeError)):
                ObservationProtocol(0, budget, ((1,),))
        for degree in (-1, 64, True, F(1, 2)):
            with self.assertRaises(ValueError):
                ObservationProtocol(degree, F(1), ((1,),))
        with self.assertRaises(ValueError):
            ObservationProtocol(0, F(1), ((1, 1),))
        with self.assertRaises(ValueError):
            observed_columns(((1, 0),), ((1,),), (1,), 1)
        with self.assertRaises(ValueError):
            signature_from_columns(((1,),), ObservationProtocol(1, F(1), ((1,),)))

    def test_frozen_experiment_and_observer_dynamics(self):
        receipt = experiment()
        self.assertTrue(all(receipt["checks"].values()))
        self.assertEqual(receipt["support_witnesses_replayed"], 36)
        self.assertFalse(receipt["dynamic_failure"]["commutes"])
        self.assertTrue(receipt["dynamic_success"]["commutes"])


if __name__ == "__main__":
    unittest.main()
