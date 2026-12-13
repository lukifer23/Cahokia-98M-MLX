"""Check deterministic, separate diagnostics against the real integer executor and public receipts."""

import contextlib
import io
import json
import runpy
import unittest
from collections import Counter
from pathlib import Path

from cahokia.data.ii_places import START, cases_at
from cahokia.compute.decimal import DecimalEngine
from cahokia.compute.integers import strict_literals
from cahokia.eval import ii_support, ii_supplement

ROOT = Path(__file__).resolve().parents[1]


class Supplement(unittest.TestCase):
    def test_selection_protocol(self):
        parse = runpy.run_path(str(ROOT/"scripts/ii-review.py"))["parse_args"]
        request = "--depth 2 --language --events 32 --execution --supplement"
        for pin in ("ii-pre-refinement", "ii-2h"):
            args = parse(["--pin", pin]+request.split())
            self.assertTrue(args.supplement)
        for bad in ("--supplement", request, "--pin broad-24h "+request, "--pin ii-2h "+request.replace("2 ", "1 ")):
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                parse(bad.split())

    def test_matched_actions(self):
        engine = DecimalEngine()
        counts, ids = Counter(), set()
        for (_, _, clock), (direct, compute) in ii_support.action_pairs():
            self.assertEqual(direct.text.rsplit(" ", 1)[0], compute.text.rsplit(" ", 1)[0])
            self.assertEqual(direct.clock, compute.clock)
            self.assertEqual(direct.answer.startswith("-"), compute.answer.startswith("-"))
            self.assertFalse(direct.program)
            for c in (direct, compute):
                ids.add((c.text, c.clock))
                self.assertEqual(len(c.answer.lstrip("-")), 2)
                counts[clock, c.text.split()[-1], bool(c.program)] += 1
            xs = strict_literals(direct.text)
            self.assertEqual(xs, strict_literals(compute.text))
            self.assertEqual(xs[compute.program[0][1]], int(direct.answer))
            self.assertEqual(engine.run(compute.program, xs).value, int(compute.answer))
        self.assertEqual(len(ids), 256)
        self.assertEqual(set(counts.values()), {16})
        self.assertEqual(len(list(ii_supplement.generation_cases(ii_support.action_pairs()))), 2336)

    def test_applied_prefix(self):
        engine = DecimalEngine()
        executions = []
        for i in range(64):
            for c in cases_at(START+16*i):
                if c.program:
                    xs = strict_literals(c.text)
                    out = engine.run(c.program, xs)
                    self.assertEqual(str(out.value), c.answer)
                    executions.append((c, xs, out))
        info = ii_support.describe(executions)
        saved = json.loads((ROOT/"docs/figures/ii-windows-72772.json").read_text())
        self.assertEqual(info["calls"], sum(r["calls"] for r in saved["segments"][1:]))
        self.assertEqual(info["positions"][4], {1: 12, 2: 3, 3: 3, 4: 3, 5: 3, 6: 9})
        self.assertEqual(info["occupied"][4], 33)
        self.assertEqual(info["odd"][4], 18)
        self.assertEqual(list(ii_support.column_events(-99, -1)), ["carry_1", "carry_2"])
        self.assertEqual(list(ii_support.column_events(-1, 100)), ["borrow_1", "borrow_2"])
        self.assertEqual(list(ii_support.column_events(19, -8)), [])
