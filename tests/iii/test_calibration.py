"""Bounded CPU rehearsal of the real qualification functions. No optimizer applications."""

from dataclasses import replace
import os
from pathlib import Path
import tempfile
import time
import unittest
from cahokia.compute.decimal import DecimalEngine
from cahokia.iii.admission import check_preflight
from cahokia.iii.checks import cpu_check
from cahokia.iii.config import Config
from cahokia.iii.corpus import build, Corpus
from tests.iii.support import source_catalog


@unittest.skipUnless(
    os.environ.get("CAHOKIA_III_CALIBRATION_CPU") == "1", "explicit bounded public calibration"
)
class Calibration(unittest.TestCase):
    def test_eager_read_only(self):
        with cpu_check(), tempfile.TemporaryDirectory() as tmp:
            import mlx.core as mx
            from cahokia.iii.training import Stepper, new_optimizer
            from cahokia.iii.qualification import preflight
            from cahokia.iii.model import CahokiaIII
            from cahokia.iii.snapshots import digests
            from cahokia.iii.protocol import Review, validate_rehearsal

            t0 = time.monotonic()

            def guard():
                if time.monotonic() - t0 > 28:
                    raise TimeoutError("short CPU preflight check exceeded bound")

            # Keep full production parameters, all 16 event rows and all three
            # depths. Shorten only the natural data to one 128-target row.
            c = Config.load()
            test = replace(c, training=replace(c.training, text_targets=128, context=128))
            p = Path(tmp)
            build(p / "input", p / "corpus", expected=source_catalog(p / "input"))
            model = CahokiaIII(test)
            opt = new_optimizer(model)
            before = digests(model, opt)
            step = Stepper(model, opt, dtype=mx.bfloat16, compile=False)
            proof = preflight(step, Corpus(p / "corpus"), DecimalEngine(), guard)
            self.assertEqual(proof["backend"], "cpu")
            self.assertTrue(proof["bf16"])
            self.assertFalse(proof["compiled"])
            self.assertEqual(proof["tensors"], before)
            self.assertEqual(digests(model, opt), before)
            self.assertEqual(set(proof["calibration"]), {"1", "2", "3"})
            for depth, rec in proof["calibration"].items():
                validate_rehearsal(Review(depth=int(depth)), rec["rehearsal"])
                self.assertEqual(rec["text"]["losses"]["natural"]["count"], 128)
                self.assertEqual(rec["event"]["losses"]["termination"]["count"], 16)
                self.assertGreater(rec["event"]["losses"]["marker"]["count"], 0)
                self.assertEqual(len(rec["event"]["microbatches"]["times"]), 4)
            with self.assertRaisesRegex(ValueError, "compiled Metal"):
                check_preflight(proof, test)
            self.assertEqual([g.step.item() for g in opt.optimizers], [0, 0, 0])
