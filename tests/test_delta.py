import unittest

import mlx.core as mx

from cahokia.model.delta import chunked, sequential


class DeltaTests(unittest.TestCase):
    def test_segmented_parallel_solve_and_backward(self):
        mx.random.seed(731)
        shape = (2, 12, 71, 64)
        q, k, v = (mx.random.normal(shape) * .125 for _ in range(3))
        log_alpha = -mx.random.uniform(shape=shape[:-1]) * .15
        beta = mx.random.uniform(shape=shape[:-1])
        reset = mx.array([[i in boundaries for i in range(shape[2])]
                          for boundaries in ((0, 16, 32, 49), (1, 19, 65))])
        state = mx.random.normal((2, 12, 64, 64)) * .1
        cotangent = mx.random.normal(shape)

        def objective(op):
            def loss(q, k, v, a, b, first):
                y, last = op(q, k, v, a, b, reset, first)
                return mx.sum(y * cotangent) + mx.sum(last * last)
            return mx.grad(loss, argnums=list(range(6)))(q, k, v, log_alpha, beta, state)

        args = (q, k, v, log_alpha, beta, reset, state)
        reference = (*sequential(*args), *objective(sequential))
        actual = (*chunked(*args), *objective(chunked))
        for expected, got in zip(reference, actual, strict=True):
            relative = mx.linalg.norm(expected - got) / mx.linalg.norm(expected)
            self.assertLess(relative.item(), 1e-5)

    def test_chunk_partition(self):
        mx.random.seed(732)
        x = mx.random.normal((1, 12, 67, 64)) / 8
        a, b = mx.full(x.shape[:-1], -.01), mx.full(x.shape[:-1], .5)
        reset = mx.arange(67)[None, :] == 29
        state = mx.zeros((1, 12, 64, 64))
        args = (x, x, x, a, b, reset, state)
        y, final = chunked(*args)
        outputs = []
        for start, end in ((0, 17), (17, 29), (29, 66), (66, 67)):
            part = x[:, :, start:end]
            got, state = chunked(part, part, part, a[:, :, start:end], b[:, :, start:end],
                                 reset[:, start:end], state)
            outputs.append(got)
        self.assertTrue(mx.allclose(mx.concatenate(outputs, axis=2), y, atol=1e-5))
        self.assertTrue(mx.allclose(state, final, atol=1e-5))
