import os
from pathlib import Path
import tempfile
import unittest

from cahokia.compute.decimal import DecimalEngine
from cahokia.iii.checks import cpu_check
from cahokia.iii.config import Config, DOC, USER, ASSISTANT, CALL, MINUS, DIGITS
from cahokia.iii.protocol import Review, scope, validate_rehearsal
from tests.iii.support import source_catalog


@unittest.skipUnless(os.getenv("CAHOKIA_III_MLX_CPU") == "1", "explicit MLX CPU probes")
class Dynamics(unittest.TestCase):
    def test_transparent_value_and_gradient(self):
        with cpu_check():
            import mlx.core as mx
            from cahokia.iii.model import CahokiaIII

            model = CahokiaIII(Config.load())
            result = DecimalEngine().run(((2, 0, 1),), (-9, 7))
            payload = mx.array([result.features()])
            tokens = mx.array([[DOC, USER, 30, ASSISTANT, CALL, MINUS, DIGITS[2]]])
            clock = mx.arange(16, dtype=mx.float32)[None] / 16

            def observe(trace):
                def loss(clk):
                    output = model.forward(
                        tokens,
                        3,
                        dtype=mx.float32,
                        clock=clk,
                        positions=mx.array([4]),
                        returns=payload,
                        trace=trace,
                    )
                    return mx.sum(output.hidden[:, 4:, ::3]), output.hidden

                (value, h), grad = mx.value_and_grad(loss)(clock)
                mx.eval(value, h, grad)
                return value, h, grad

            taps = []
            native, seen = observe(None), observe(taps)
            for x, y in zip(native, seen, strict=True):
                self.assertTrue(mx.array_equal(x, y).item())
            self.assertGreater(mx.linalg.norm(native[2]).item(), 0.0)
            self.assertEqual(len(taps), 3)
            for row in taps:
                self.assertGreater(mx.linalg.norm(row["upstream"]).item(), 0.0)

    def test_identical_inputs_depth_and_message_controls(self):
        with cpu_check(), tempfile.TemporaryDirectory() as tmp:
            import mlx.core as mx
            from cahokia.iii.corpus import build, Corpus
            from cahokia.iii.model import CahokiaIII
            from cahokia.iii.dynamics import rehearsal
            from cahokia.iii.snapshots import tensor_digest

            config = Config.load()
            p = Path(tmp)
            build(p / "input", p / "data", expected=source_catalog(p / "input"))
            corpus = Corpus(p / "data")
            model = CahokiaIII(config)
            before = tensor_digest(model.trainable_parameters())
            engine = DecimalEngine()
            expected = scope(config, corpus, Review(roots=4))["rehearsal"]
            counts = None
            for depth, mode in (
                (1, "native"),
                (2, "native"),
                (3, "native"),
                (3, "zero"),
                (3, "permute"),
            ):
                settings = Review(roots=4, depth=depth, message=mode)
                row = rehearsal(model, corpus, engine, settings, mx.bfloat16, None)
                validate_rehearsal(settings, row)
                self.assertEqual(row["inputs"], expected)
                labels = {k: r["labels"] for k, r in row["regions"].items()}
                if counts is None:
                    counts = labels
                self.assertEqual(counts, labels)
                for region in row["regions"].values():
                    for j, item in enumerate(region["passes"]):
                        if mode == "zero" and j < depth - 1:
                            self.assertEqual(item["gradient"], 0.0)
                        else:
                            self.assertGreater(item["gradient"], 0.0)
                        if mode != "zero" and j:
                            self.assertGreater(item["message_to_anchor"], 0)
                with self.assertRaises(ValueError):
                    validate_rehearsal(settings, dict(row, inputs=None))
                with self.assertRaises(ValueError):
                    validate_rehearsal(Review(roots=1), row)
                with self.assertRaises(ValueError):
                    validate_rehearsal(Review(roots=4, split="transfer"), row)
                row["regions"]["text"]["passes"][0]["gradient"] = float("nan")
                with self.assertRaises(ValueError):
                    validate_rehearsal(settings, row)
            self.assertEqual(before, tensor_digest(model.trainable_parameters()))
