"""CPU tests of the frozen panel and intervention. Metal invariants run inside the paid review."""

import contextlib
import io
import runpy
import unittest
from collections import Counter
from pathlib import Path

from cahokia.campaign import artifact_home
from cahokia.compute.decimal import DecimalEngine, DecimalReturn
from cahokia.data.tokenizer import load_tokenizer
from cahokia.eval.ii_readout_panel import FROZEN, gain, panel, verified


class Readout(unittest.TestCase):
    def test_isolation(self):
        parse = runpy.run_path(str(Path(__file__).resolve().parents[1]/"scripts/ii-review.py"))["parse_args"]
        request = ["--pin", "ii-2h", "--readout", "gain"]
        self.assertEqual(parse(request).readout, "gain")
        for args in (request[2:], request+["--language"], request+["--messages"], request+["--depth", "2"],
                     ["--pin", "ii-pre-refinement"]+request[2:]):
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                parse(args)

    def test_features_and_failures(self):
        engine = DecimalEngine()
        for v in (0, -1, 1, 100, -9999, -2147483648, 2147483647):
            out = engine.run(((1, 0, 32),), (v,))
            self.assertEqual(gain(out, 1), out.features())
            self.assertEqual(gain(out, 0), [0]*30 + out.features()[30:])
            self.assertEqual(gain(out, 4), [4*d for d in out.features()[:30]] + out.features()[30:])
        for result in (engine.run((), ()), engine.run(((2, 0, 1),), (2147483647, 1)), DecimalReturn("unavailable")):
            self.assertNotEqual(result.status, "ok")
            for scale in (0, 1, 4):
                self.assertEqual(gain(result, scale), result.features())
        with self.assertRaises(ValueError):
            gain(result, 2)

    def test_frozen_panel(self):
        path = artifact_home()/"data/broad-v1/tokenizer.json"
        if not path.is_file():
            self.skipTest("requires original private tokenizer")
        sha, rows = panel(load_tokenizer(path), lambda: None)
        self.assertEqual(sha, FROZEN)
        self.assertEqual(Counter(t.group for t in rows), dict(familiar=32, recomposed=32,
                         novel=32, boundary=32, zero=8, reserved=32))
        engine = DecimalEngine()
        for t in rows:
            a, b = (verified(engine, c) for c in (t.case, t.foil))
            self.assertNotEqual(a.value, b.value)
            if t.group != "zero":
                self.assertEqual(gain(a, 0), gain(b, 0))
