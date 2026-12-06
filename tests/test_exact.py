import json
import unittest

from cahokia.compute import Arithmetic, observed_result, parse_call


class ArithmeticTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.runtime = Arithmetic()

    def test_exact_result_and_overflow(self):
        cases = [
            ({"op": "add", "args": [-17, 8]}, {"value": -9}),
            ({"op": "sub", "args": [-2147483648, 1]}, {"error": "overflow"}),
            ({"op": "cmp", "args": [-2147483648, 2147483647]}, {"value": -1}),
            ({"op": "cmp", "args": [7, 7]}, {"value": 0}),
            ({"op": "sum", "args": [9, 2, -4, 8, 1, 6, -12, -4]}, {"value": 6}),
        ]
        for call, expected in cases:
            result = self.runtime.execute(parse_call(json.dumps(call)))
            self.assertEqual(json.loads(result.text()), expected)
            self.assertGreater(result.fuel, 0)
            self.assertLessEqual(result.fuel, 128)

    def test_rejects_untyped_calls(self):
        for text in ('{"op":"sum","args":[true]}', '{"op":"cmp","args":[1]}',
                     '{"op":"add","op":"cmp","args":[1,2]}', '{"op":"exec","args":[]}',
                     '{"op":"add","args":[1,2.0]}', '{"op":"sum","args":[2147483648]}'):
            with self.subTest(text=text), self.assertRaises(ValueError):
                parse_call(text)

    def test_controls_distinguish_actual_call_and_supplied_value(self):
        original = parse_call('{"op":"sum","args":[7,-2,6]}')
        tokens, correct, executed = observed_result(self.runtime, original, "tokens")
        hidden, _, _ = observed_result(self.runtime, original, "hidden")
        self.assertEqual((tokens, hidden, correct.value, executed), ('{"value":11}', '{"value":11}', 11, original))
        corrupted, verified, executed = observed_result(self.runtime, original, "corrupt")
        self.assertEqual((corrupted, verified.value, executed), ('{"value":12}', 11, original))
        wrong, verified, executed = observed_result(self.runtime, original, "wrong-operand")
        self.assertEqual((wrong, verified.value, executed.args), ('{"value":12}', 12, (8, -2, 6)))


class ResultBridgeTest(unittest.TestCase):
    def test_marker_scale_and_frozen_gradient(self):
        import mlx.core as mx

        from cahokia.model import inject_result

        with mx.stream(mx.cpu):
            states = mx.array([[[1., 2.], [3., 3.], [4., 5.]]])
            vector = mx.array([2., -2.])
            result = inject_result(states, 1, vector)
            self.assertEqual(result.tolist(), [[[1., 2.], [3.75, 2.25], [4., 5.]]])
            state_grad, bridge_grad = mx.grad(lambda x, v: mx.sum(inject_result(x, 1, v)), (0, 1))(states, vector)
            self.assertEqual(state_grad.tolist(), [[[1., 1.], [1., 1.], [1., 1.]]])
            self.assertEqual(bridge_grad.tolist(), [0., 0.])
