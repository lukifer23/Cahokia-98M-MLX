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

    def test_candidate_exclusion_and_replay(self):
        from cahokia.eval.ii_serialization import examples

        for batch in (0, 17, 79, 159, 255):
            rows = examples(batch, set())
            self.assertEqual(rows, examples(batch, set()))
            self.assertEqual(len(rows), 16)
            for start in (0, 4):
                group = rows[start:start+4]
                self.assertEqual(len({(r.neutral,r.case.clock,r.case.program) for r in group}), 1)
                self.assertEqual(len({r.case.answer for r in group}), 4)
                self.assertTrue(all(not any(c.isdigit() for c in r.neutral) for r in group))
            self.assertTrue(all(not r.neutral for r in rows[8:]))
            self.assertEqual(len({c.case.text for c in rows[12:]}), 1)
            self.assertIsNone(rows[-1].case.clock.elapsed)
            self.assertEqual(rows[-1].case.answer, "unknown")
            held = int(rows[0].case.answer)
            self.assertNotIn(str(held), [r.case.answer for r in examples(batch, {held})])
        for index in (-1, 256, 1.5, True):
            with self.assertRaises(ValueError):
                examples(index, set())

    def test_corrupt_neutral_result(self):
        from dataclasses import replace
        from cahokia.eval.ii_serialization import examples

        c = examples(12, set())[1].case
        engine = DecimalEngine()
        verified(engine,c)
        with self.assertRaises(ValueError):
            verified(engine,replace(c,answer=str(int(c.answer)+1)))

    def test_incomplete_and_reordered_evidence(self):
        aggregate = runpy.run_path(str(Path(__file__).resolve().parents[1]/"scripts/ii-readout.py"))
        with self.assertRaises(ValueError):
            aggregate["collect"]([])
        with self.assertRaises(ValueError):
            aggregate["collect"]([dict(root=0, group="novel", depth=2)])

    def test_measured_gate_and_derivatives(self):
        import json

        root = Path(__file__).resolve().parents[1]
        report = json.loads((root/"docs/figures/ii-readout-76804.json").read_bytes())
        tool = runpy.run_path(str(root/"scripts/ii-readout.py"))
        self.assertEqual(tool["decision"](report["groups"]), report["decision"])
        self.assertFalse(report["decision"]["performance"])
        self.assertFalse(report["decision"]["replication"])
        self.assertFalse(report["sessions"]["gain"]["protocol"]["full_cache_pass"])
        rows = report["stability"]["rows"]
        for width in (16, 32):
            cells = [v for v in rows if v["span"] == width]
            self.assertEqual(len(cells), 12)
            self.assertEqual(sum(max(c["full"], c["writer"]) >= .05 for c in cells), 0 if width==16 else 9)
        vjp = report["stability"]["kernel"]["vjp"]
        self.assertLess(max(vjp["including_tail/16"]), 1e-5)
        self.assertGreater(max(vjp["including_tail/32"]), .05)
        self.assertEqual([x["depth"] for x in report["candidate"]["depths"]],[1,2,3])
        for row in report["candidate"]["depths"]:
            self.assertGreater(min(row["reader"], row["writer"]), 0)
        places = report["groups"]["primary/2"]["A1/true"]["places"]
        self.assertEqual(sum(v["n"] for v in places), 290)
        self.assertEqual(report["polarity"]["counts"]["both"], 0)

    def test_zero_clock_availability(self):
        from cahokia.eval.ii_serialization import cluster
        from cahokia.eval.ii_supervision import availability

        for n in (64,160,320,512):
            clocks = Counter(availability(r.case.clock) for j in range(n)
                             for r in cluster(j,set()) if r.case.answer=="0")
            self.assertEqual(clocks, dict.fromkeys(("both","utc","elapsed","neither"),n//32))
