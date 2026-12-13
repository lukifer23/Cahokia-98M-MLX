import unittest

import mlx.core as mx

from cahokia.model.delta import chunked, delta_memory, sequential


class DeltaTests(unittest.TestCase):
    def test_leading_marker_with_and_without_incoming_memory(self):
        q = mx.ones((1, 1, 37, 2))
        v = mx.arange(74, dtype=mx.float32).reshape(q.shape)
        gates = (mx.full(q.shape[:-1], .7), mx.full(q.shape[:-1], .5))
        marker = (mx.arange(37) == 0)[None]
        def read(reset, state=None):
            return delta_memory(q, q, v, gates, reset, state)
        carry = mx.ones((1, 1, 2, 2))
        plain = mx.zeros_like(marker)
        for a, b in zip(read(marker), read(plain), strict=True):
            self.assertTrue(mx.array_equal(a, b).item())
        for a, b in zip(read(marker, carry), read(marker, -carry), strict=True):
            self.assertTrue(mx.array_equal(a, b).item())
        self.assertFalse(mx.array_equal(read(plain, carry)[0], read(plain, -carry)[0]).item())

    def test_prefix_and_reset_gate_cannot_change_later_decay(self):
        # A large prefix defeats cancellation of whole-chunk log sums in FP32.
        # Hold the suffix fixed, including a repeated key and nonzero writes.
        n = 67
        i = mx.arange(n)
        q = mx.ones((1, 1, n, 1))
        v = (i + 1).astype(mx.float32)[None, None, :, None]
        reset = ((i == 3) | (i == 19) | (i == 32))[None]
        beta = mx.full((1, 1, n), .25)
        state = mx.ones((1, 1, 1, 1))
        a = mx.full(beta.shape, -.037)

        def evaluate(alpha):
            return chunked(q, q, v, alpha, beta, reset, state)

        y, final = evaluate(a)
        for split in (3, 19, 32):
            changed = mx.where(i <= split, -100000., a)
            other, tail = evaluate(changed)
            self.assertTrue(mx.array_equal(y[:, :, split:], other[:, :, split:]).item())
            self.assertTrue(mx.array_equal(final, tail).item())
            grad = mx.grad(lambda x: mx.sum(evaluate(x)[0][:, :, split:]))(a)
            self.assertTrue(mx.all(grad[:, :, :split+1] == 0).item())
            self.assertGreater(mx.max(mx.abs(grad[:, :, split+1:])).item(), 0)

    def test_differentiable_carry_overwrite_and_reset(self):
        # Repeated unit key, a saturated write, then 1,028 orthogonal distractors.
        # Final retrieval must still depend on the first tile's value.
        n = 1029
        i = mx.arange(n)
        first = i == 0
        k = mx.stack([first, mx.logical_not(first)], axis=1).astype(mx.float32)[None, None]
        q = mx.broadcast_to(k[:, :, :1], k.shape)
        a = mx.zeros((1, 1, n))
        b = mx.ones_like(a)
        v = mx.arange(n, dtype=mx.float32).reshape(1, 1, n, 1) + 1

        def probe(overwrite, reset):
            keys = mx.where((i == overwrite)[None, None, :, None], q, k)
            def last(values):
                state = mx.zeros((1, 1, 2, 1))
                for left, right in ((0, 17), (17, 1024), (1024, n)):
                    part = (slice(None), slice(None), slice(left, right))
                    y, state = chunked(q[part], keys[part], values[part], a[part], b[part],
                                       (i[left:right] == reset)[None], state)
                return mx.sum(y[:, :, -1])
            return mx.value_and_grad(last)(v)

        for write, reset, source in ((-1, -1, 0), (1018, -1, 1018), (1018, 1024, None)):
            value, grad = probe(write, reset)
            self.assertAlmostEqual(value.item(), source+1 if source is not None else 0)
            self.assertTrue(mx.array_equal(grad.flatten(), (i == (-1 if source is None else source)).astype(mx.float32)).item())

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
