import json
import unittest

from cahokia.compute import Arithmetic, parse_call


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
