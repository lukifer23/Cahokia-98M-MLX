import unittest

import mlx.core as mx

from cahokia.model.quantization import PackedMatrix


class PackedMatrixTest(unittest.TestCase):
    def test_one_packed_weight_serves_both_input_and_output(self):
        with mx.stream(mx.cpu):
            weights = mx.sin(mx.arange(256, dtype=mx.float32)).reshape(4, 64)
            tokens = mx.array([1, 3])
            x = mx.arange(64, dtype=mx.float32) / 64
            for bits in (4, 8):
                packed, scale, bias = mx.quantize(weights, group_size=64, bits=bits)
                matrix = PackedMatrix(packed, scale, bias, bits)
                expected = mx.dequantize(packed, scale, bias, group_size=64, bits=bits)
                self.assertTrue(mx.array_equal(matrix.gather(tokens), expected[tokens]).item())
                self.assertTrue(mx.allclose(matrix(x), x @ expected.T, atol=4e-5).item())
                self.assertEqual(set(matrix.parameters()), {"weight", "scales", "biases"})
