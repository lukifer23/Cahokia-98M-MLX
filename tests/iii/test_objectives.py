import math
import os
import unittest

from cahokia.iii.config import Config
from cahokia.iii.schedule import Cursor, rate_fraction


class Schedule(unittest.TestCase):
    def test_global_rate(self):
        c = Config.load()
        t = c.training
        total = t.text_targets * 1100
        cursor = Cursor()
        rates = []
        while cursor.text_steps < 1100:
            rates.append(rate_fraction(c, cursor, total))
            cursor = cursor.applied(c)
        self.assertEqual(rates[0], 1 / t.warmup)
        self.assertEqual(rates[t.warmup - 1], 1.0)
        self.assertEqual(rates[800], 1.0)
        self.assertTrue(0.1 <= rates[-1] < 0.101)
        self.assertEqual(rates[t.warmup :], sorted(rates[t.warmup :], reverse=True))
        with self.assertRaises(ValueError):
            rate_fraction(c, cursor, total)


@unittest.skipUnless(os.environ.get("CAHOKIA_III_MLX_CPU") == "1", "explicit MLX CPU checks")
class Objective(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from cahokia.iii.checks import cpu_check

        cls.enterClassContext(cpu_check())
        import mlx.core as mx
        from cahokia.compute.decimal import DecimalEngine
        from cahokia.iii.training import new_optimizer
        from cahokia.iii.model import CahokiaIII
        from tests.iii.support import tokenizer

        cls.c = Config.load()
        cls.mx = mx
        cls.model = CahokiaIII(cls.c)
        cls.opt = new_optimizer(cls.model)
        cls.e = DecimalEngine()
        cls.t = tokenizer()

    @classmethod
    def tearDownClass(cls):
        del cls.model, cls.opt

    def test_microbatch_normalization(self):
        from cahokia.iii.batch import group, Batch
        from cahokia.iii.objectives import event_work, objective, measurements
        from cahokia.iii.training import Stepper

        examples = tuple(
            group(self.c, self.t, self.e, "development", name, 0)[0][0]
            for name in ("register", "copy", "echo")
        )
        batch = Batch(1, examples, {})
        work = event_work(batch, 2)
        self.assertEqual(work.counts["routing"], 2)
        f = objective(self.model, "event", 1, dtype=self.mx.float32)
        results = [f(*micro) for micro in work.batches]
        rows = measurements(work, sum(stat for _, stat in results))
        self.assertEqual(rows["termination"]["count"], 3)
        self.assertEqual(rows["marker"]["count"], 1)
        self.assertEqual(rows["opcode"]["count"], 3)
        loss = sum(x for x, _ in results).item()
        self.assertAlmostEqual(
            loss,
            rows["assistant"]["mean"] + rows["fields"]["mean"] + 0.25 * rows["places"]["mean"],
            places=5,
        )
        full = Stepper(self.model, self.opt, compile=False, dtype=self.mx.float32)
        self.assertAlmostEqual(loss, full.evaluate(event_work(batch, 3)), places=4)

    def test_backprop_and_recomputation(self):
        from mlx.utils import tree_flatten
        from cahokia.iii.training import Stepper, validate_optimizer
        from cahokia.iii.batch import group, Batch
        from cahokia.iii.objectives import text_work, event_work

        mx = self.mx
        examples = group(self.c, self.t, self.e, "development", "register", 0)[0][:1]
        event = event_work(Batch(2, examples, {}), 1)
        base = Stepper(self.model, self.opt, dtype=mx.float32, compile=False)
        recomputed = Stepper(self.model, self.opt, dtype=mx.float32, compile=False, recompute=True)
        grads, n, receipt = base.gradients(event)
        self.assertTrue(all(v > 0 for v in receipt["gradient_groups"].values()))
        self.assertGreater(mx.linalg.norm(grads["reader"]["output"]["weight"]).item(), 0.0)
        self.assertEqual(mx.linalg.norm(grads["reader"]["value"]["weight"]).item(), 0.0)
        self.assertAlmostEqual(receipt["clip_multiplier"], 1 / n.item())
        rerun, _, other = recomputed.gradients(event)
        self.assertEqual(receipt["loss"], other["loss"])
        pairs = list(zip(tree_flatten(grads), tree_flatten(rerun), strict=True))
        self.assertEqual(len(pairs), 119)
        self.assertTrue(
            mx.all(mx.stack([mx.array_equal(x, y) for (a, x), (b, y) in pairs if a == b])).item()
        )
        self.assertTrue(all(a == b for (a, _), (b, _) in pairs))
        del grads, rerun, pairs
        text = text_work([[0, 50, 51, 52, 53, 54, 55, 56]], [[50, 51, 52, 53, 54, 55, 56, 57]], 1)
        _, _, plain = base.gradients(text)
        self.assertTrue(math.isfinite(plain["loss"]))
        for name in ("writer", "reader", "bridge", "message"):
            self.assertEqual(plain["gradient_groups"][name], 0.0)
        validate_optimizer(self.c, self.opt, 0)
        with self.assertRaises(ValueError):
            validate_optimizer(self.c, self.opt, 1)


@unittest.skipUnless(
    os.environ.get("CAHOKIA_III_STEP_CPU") == "1", "explicit ephemeral CPU optimizer unit check"
)
class Optimizer(unittest.TestCase):
    def test_one_unpersisted_application(self):
        from cahokia.iii.checks import cpu_check

        with cpu_check():
            import mlx.core as mx
            from cahokia.compute.decimal import DecimalEngine
            from cahokia.iii.batch import group, Batch
            from cahokia.iii.training import Stepper, validate_optimizer, new_optimizer, rates
            from cahokia.iii.model import CahokiaIII
            from cahokia.iii.objectives import event_work
            from tests.iii.support import tokenizer

            config = Config.load()
            model = CahokiaIII(config)
            optimizer = new_optimizer(model)
            stepper = Stepper(model, optimizer, dtype=mx.float32, compile=False)
            examples = group(config, tokenizer(), DecimalEngine(), "development", "register", 0)[0][
                :1
            ]
            work = event_work(Batch(2, examples, {}), 1)
            before = [model.reader.output.weight, model.embedding, model.blocks[5].q.weight]
            fraction = rate_fraction(config, Cursor(), 4096)
            stepper.step(work, fraction, 1)
            for actual, rate in zip(
                validate_optimizer(config, optimizer, 1), rates(config), strict=True
            ):
                self.assertAlmostEqual(actual, fraction * rate, places=10)
            for was, now in zip(
                before,
                [model.reader.output.weight, model.embedding, model.blocks[5].q.weight],
                strict=True,
            ):
                self.assertGreater(mx.linalg.norm(now - was).item(), 0.0)
