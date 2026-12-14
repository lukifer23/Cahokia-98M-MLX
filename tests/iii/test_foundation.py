import os
import unittest
from dataclasses import asdict, replace

from cahokia.iii.config import CALL, DIGITS, DOC, MINUS, TURN, Config, partition, fingerprint


class Specification(unittest.TestCase):
    def test_inventory(self):
        c = Config.load()
        self.assertEqual(c, Config.parse(asdict(c)))
        self.assertEqual(c.identity, fingerprint(asdict(c)))
        summary = c.model.summary()
        self.assertEqual(
            (summary["parameters"], summary["leaves"], summary["reader"]),
            (79_946_240, 119, 101_120),
        )
        self.assertEqual(
            summary["groups"], {"muon": 66_650_112, "embedding": 12_582_912, "auxiliary": 713_216}
        )
        self.assertEqual(
            summary["state_bytes"], 12 * summary["parameters"] - 4 * summary["groups"]["muon"] + 36
        )
        self.assertEqual(sum(partition(k) == "muon" for k in c.model.inventory()), 84)
        for d in (1, 2, 3):
            self.assertEqual(c.model.order(d), (0, 1, 2, 3, 4) + (5, 6) * d + (7, 8, 9, 10, 11))
        for d in (0, 4, True):
            with self.assertRaises(ValueError):
                c.model.order(d)
        for field, value in (
            ("width", 773),
            ("vocab", 200),
            ("message_init", float("nan")),
            ("layout", "CDGS"),
            ("kernel", 1),
            ("delta_chunk", 32),
        ):
            with self.assertRaises(ValueError):
                replace(c.model, **{field: value})
        with self.assertRaises(ValueError):
            replace(c.training, depths=(1, 2, 2, True))
        with self.assertRaises(ValueError):
            replace(c.training, event_rows=7)
        with self.assertRaises(ValueError):
            Config.parse(dict(asdict(c), extra=True))


@unittest.skipUnless(
    os.environ.get("CAHOKIA_III_MLX_CPU") == "1", "explicit lightweight MLX CPU checks"
)
class ProductionForward(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from cahokia.iii.checks import cpu_check

        cls.enterClassContext(cpu_check())
        import mlx.core as mx
        from cahokia.iii.model import CahokiaIII

        if mx.default_device() != mx.cpu:
            raise RuntimeError("requires the CPU")
        cls.mx = mx
        cls.model = CahokiaIII(Config.load())

    @classmethod
    def tearDownClass(cls):
        del cls.model

    def test_all_depths(self):
        from cahokia.iii.checks import check_forward

        self.assertEqual(set(check_forward(self.model, self.mx.float32, 1e-4)), {"1", "2", "3"})

    def test_short_grouped_attention_gradients(self):
        from cahokia.iii.model import attention
        from cahokia.iii.checks import relative_error

        mx = self.mx
        spec = self.model.config.model
        for length, history in ((1, 1), (1, 1025), (3, 258), (8, 37)):
            q, k, v = [
                mx.random.normal((2, h, n, spec.dim), key=mx.random.key(351 + i + history))
                for i, (h, n) in enumerate(
                    ((spec.heads, length), (spec.kv_heads, history), (spec.kv_heads, history))
                )
            ]
            mask = (
                mx.arange(history)[None, None, None, :]
                <= (history - length + mx.arange(length))[None, None, :, None]
            )
            values = []
            gradients = []
            for reference in (True, False):

                def objective(query, key, value):
                    out = attention(query, key, value, mask, reference)
                    return mx.sum(mx.square(out)), out

                (_, out), grad = mx.value_and_grad(objective, argnums=(0, 1, 2))(q, k, v)
                mx.eval(out, grad)
                values.append(out)
                gradients.append(grad)
            self.assertLess(relative_error(*values), 1e-4)
            for a, b in zip(*gradients, strict=True):
                self.assertLess(relative_error(a, b), 1e-4)
        self.assertEqual(values[-1].shape, q.shape)

    def test_wrap_and_reset(self):
        from cahokia.iii.qualification import check_cache

        self.assertLess(check_cache(self.model, 2, self.mx.float32), 1e-4)

    def test_cpu_bf16_paths(self):
        from cahokia.iii.checks import check_forward
        from cahokia.iii.qualification import check_cache

        short = check_forward(self.model, self.mx.bfloat16, 0.25)
        for depth in (1, 2, 3):
            self.assertLess(short[str(depth)]["hidden_relative"], 0.05)
            self.assertLess(check_cache(self.model, depth, self.mx.bfloat16), 0.05)

    def test_reset_and_causal_isolation(self):
        m, mx = self.model, self.mx
        x = mx.array(
            [[DOC, 35, 41, 39, DOC, 50, 55, 60, 70], [DOC, 36, 40, 38, DOC, 50, 55, 60, 71]]
        )
        y = m.forward(x, dtype=mx.float32).hidden
        # Keep row alignment fixed. Even identical rows can use different GEMM tiles.
        switched = m.forward(x[mx.array([1, 0])], dtype=mx.float32).hidden
        self.assertTrue(mx.array_equal(y[:, 4:8], switched[:, 4:8]).item())
        self.assertFalse(mx.array_equal(y[:, 8], switched[:, 8]).item())
        c = m.new_cache(1, 3)
        m.forward(x[:1, :2], 1, cache=c, dtype=mx.float32)
        for kwargs in (
            dict(depth=2),
            dict(depth=1, clock=mx.ones((1, 16))),
            dict(depth=1, positions=mx.array([0])),
            dict(depth=1, recompute=True),
        ):
            with self.assertRaises(ValueError):
                m.forward(x[:1, 2:3], cache=c, dtype=mx.float32, **kwargs)
            self.assertEqual(c.length, 2)
        with self.assertRaises(ValueError):
            m.forward(x[:1, 2:4], 1, cache=c, dtype=mx.float32)

    def test_selector_and_gradients(self):
        import mlx.nn as nn
        from cahokia.iii.reader import progress
        from cahokia.compute.decimal import DecimalEngine, DecimalReturn

        mx = self.mx
        e = DecimalEngine()
        values = [0, -10, 1010, 555, -2147483648, 2147483647]
        good = [e.run(((1, 0, 32),), (n,)) for n in values]
        bad = [e.run((), ()), e.run(((2, 0, 1),), (2147483647, 1)), DecimalReturn("unavailable")]
        payload = mx.array([v.features() for v in good + bad])
        x = mx.array([[35, CALL, MINUS, DIGITS[1], DIGITS[0], TURN, DIGITS[1]]] * len(payload))
        count, signs, active, _ = progress(x, x == CALL, payload)
        self.assertEqual(
            active.tolist(),
            [[False, True, True, True, True, False, False]] * len(good) + [[False] * 7] * 3,
        )
        self.assertEqual(count[0, :5].tolist(), [0, 0, 0, 1, 2])
        hidden = mx.ones((*x.shape, self.model.config.model.width))
        reader = self.model.reader
        result, logits = reader(hidden, payload, count, signs, active)
        self.assertTrue(mx.array_equal(result, hidden).item())
        for row, n in enumerate(values):
            occupied = len(str(abs(n)))
            self.assertEqual((logits[row, 1, :10] > -1e8).sum().item(), occupied)

        def objective(layer):
            out, selection = layer(hidden, payload, count, signs, active)
            return out.mean() - mx.mean(mx.log(mx.softmax(selection, axis=-1)[..., 0]))

        loss, grads = nn.value_and_grad(reader, objective)(reader)
        self.assertTrue(mx.isfinite(loss).item())
        for name in ("select", "output", "query", "progress"):
            self.assertGreater(mx.sum(mx.abs(grads[name]["weight"])).item(), 0)
