import unittest

import mlx.core as mx

from cahokia.optim import DecoupledMuon


class MuonTest(unittest.TestCase):
    def test_decay_does_not_enter_orthogonalization(self):
        optimizer = DecoupledMuon(0.1, weight_decay=0.2, ns_steps=1)
        parameter = mx.array([[2.0, -4.0]])
        gradient = mx.array([[3.0, 0.0]])
        state = {}
        optimizer.init_single(parameter, state)
        result = optimizer.apply_single(gradient, parameter, state)

        # A normalized rank-one [1,0] row stays rank one through the first polynomial.
        expected_direction = 3.4445 - 4.7750 + 2.0315
        expected = mx.array([[1.96 - 0.1 * expected_direction, -3.92]])
        self.assertTrue(mx.allclose(result, expected, atol=1e-6).item())
        self.assertTrue(mx.allclose(state["v"], mx.array([[0.15, 0.0]])).item())
