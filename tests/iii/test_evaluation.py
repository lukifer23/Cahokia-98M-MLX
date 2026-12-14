import copy
import os
from pathlib import Path
import tempfile
import unittest

from cahokia.compute.decimal import DecimalEngine
from cahokia.iii.config import Config, fingerprint
from cahokia.iii.events import decomposition
from cahokia.iii.batch import operands
from cahokia.iii.protocol import Review, compare, gates, intervals, panel, validate, scenario_plan
from cahokia.iii.scoring import decimal_score, ratio
from tests.iii.support import source_catalog, tokenizer


class Panel(unittest.TestCase):
    def test_canonical_denominators(self):
        self.assertIsNone(decimal_score("yes", "yes"))
        self.assertIsNone(ratio(0, 0)["rate"])
        with self.assertRaises(ValueError):
            ratio(2, 1)
        self.assertEqual(decimal_score("-1010", "10")["places"], [True, True, False, False])
        for text in (" -1", "", "1.0", "-0", "01", "١", "1\n"):
            self.assertFalse(decimal_score("1", text)["formatted"])
        self.assertTrue(decimal_score("-11", "11")["magnitude"])
        self.assertFalse(decimal_score("-11", "11")["sign"])
        flat = intervals([0] * 64, "constant")
        self.assertEqual(flat["interval"], [0.0, 0.0])
        self.assertTrue(flat["constant_observations"])
        out = intervals([0, 1, -1, 0] * 16, "contrast")
        self.assertEqual(out, intervals([0, 1, -1, 0] * 16, "contrast"))
        self.assertLess(out["interval"][0], 0.0)
        self.assertGreater(out["interval"][1], 0.0)

    def test_registered_scenarios(self):
        c = Config.load()
        t, e = tokenizer(), DecimalEngine()
        cases = panel(c, t, e, Review())
        self.assertEqual(len(cases), 12 * 64)
        self.assertEqual(len({item.identity for item in cases}), len(cases))
        for item in cases:
            if item.family == "action":
                self.assertEqual(decomposition(*operands(item.events[0])), "development")
            if item.family == "echo":
                i, _, k = item.requests[1]
                x, y = item.events[i], item.events[k]
                self.assertEqual(x.text, y.text)
                self.assertEqual(x.clock, y.clock)
                self.assertEqual(x.answer.startswith("-"), y.answer.startswith("-"))
                self.assertNotEqual(x.answer, y.answer)
        with self.assertRaises(ValueError):
            Review(split="sealed")
        with self.assertRaises(ValueError):
            Review(depth=1, message="zero")


@unittest.skipUnless(os.environ.get("CAHOKIA_III_MLX_CPU") == "1", "explicit eager MLX tests")
class LiveDecoder(unittest.TestCase):
    def test_interventions(self):
        from cahokia.iii.checks import cpu_check

        with cpu_check():
            import mlx.core as mx
            from cahokia.iii.model import CahokiaIII
            from cahokia.iii.inference import generate, intervention
            from cahokia.iii.scoring import grade

            e, t, c = DecimalEngine(), tokenizer(), Config.load()
            m = CahokiaIII(c)
            event = scenario_plan(c, t, e, Review(), "register", 0).events[0]
            auto = generate(m, t, e, event.text, clock=event.clock, dtype=mx.float32, limit=2)
            marker = intervention(m, t, e, event, "marker", dtype=mx.float32, limit=2)
            verified = intervention(m, t, e, event, "verified", dtype=mx.float32, limit=2)
            self.assertEqual(auto.first, marker.first)
            self.assertEqual(auto.marker_probability, verified.marker_probability)
            self.assertIsNotNone(marker.execution)
            self.assertIsNone(verified.execution)
            self.assertFalse(grade(event, marker, e)["joint"])
            self.assertFalse(grade(event, verified, e)["joint"])
            with self.assertRaises(ValueError):
                intervention(m, t, e, event, "swapped", other=event)
            with self.assertRaises(ValueError):
                generate(m, t, e, event.text, limit=c.model.context_limit)


@unittest.skipUnless(os.environ.get("CAHOKIA_III_REVIEW_CPU") == "1", "public end-to-end review")
class LiveReview(unittest.TestCase):
    def test_one_root_per_family(self):
        from cahokia.iii.checks import cpu_check
        from cahokia.iii.artifacts import sign
        from cahokia.iii.corpus import build, Corpus

        with cpu_check(), tempfile.TemporaryDirectory() as tmp:
            import mlx.core as mx
            from cahokia.iii.model import CahokiaIII
            from cahokia.iii.evaluation import evaluate

            c = Config.load()
            p = Path(tmp)
            receipt = build(p / "input", p / "data", expected=source_catalog(p / "input"))
            data = Corpus(p / "data")
            settings = Review(roots=1, depth=1)
            binding = dict(
                config=c.identity,
                run="public-untrained",
                checkpoint=None,
                evaluator=settings.identity,
                data=receipt["identity"],
                tokenizer=receipt["files"]["tokenizer.json"],
            )
            record = evaluate(CahokiaIII(c), data, settings, binding, dtype=mx.float32)
            results = validate(record, plan=panel(c, data.tokenizer, DecimalEngine(), settings))
            self.assertEqual(len(record["roots"]), 12)
            self.assertEqual(results["language"]["pooled"]["groups"], 2)
            self.assertEqual(results["primary"]["echo"]["total"], 1)
            self.assertEqual(compare(record, record)["primary"]["transition"]["unchanged"], 1)
            with self.assertRaises(ValueError):
                gates(record, 0)
            for field in ("roots", "documents"):
                bad = copy.deepcopy(record)
                bad.pop("identity")
                bad[field].reverse()
                with self.assertRaises(ValueError):
                    validate(sign(bad))
            for key in ("tokenizer", "evaluator", "data", "run", "config"):
                bad = copy.deepcopy(record)
                bad.pop("identity")
                bad["binding"][key] = fingerprint(["mismatch", key])
                with self.assertRaises(ValueError):
                    compare(record, sign(bad))
