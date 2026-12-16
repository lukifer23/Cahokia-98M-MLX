"""Treatment assignment, independence and scoring on public generated events."""

import unittest
from dataclasses import replace

from cahokia.iii.batch import operands, verify_event
from cahokia.iii.config import Config, END, SIGN
from cahokia.iii.events import scenario
from cahokia.iii.protocol import Review, arrange
from cahokia.compute.decimal import DecimalEngine
from scripts.confluence_analysis import managed, reading, retention as r


class Retention(unittest.TestCase):
    def test_frozen_inputs(self):
        c = Config.load()
        plans = tuple(
            arrange(c, Review(), f, i, scenario(c.seed, "development", f, i))
            for f in r.FAMILIES
            for i in range(64)
        )
        meta, ids = r.material(plans)
        self.assertEqual(len(ids), 4096)
        self.assertEqual(meta["n"] * len(meta["modes"]), 6144)
        with self.assertRaises(ValueError):
            r.material(plans[:-1] + (plans[1],))
        engine = DecimalEngine()
        for plan in plans[::41]:
            for e in plan.events:
                v = r.variants(e)
                self.assertEqual(tuple(v), r.MODES)
                self.assertEqual(v["original"], e)
                self.assertEqual(v["directive"].clock, e.clock)
                self.assertEqual(v["utc"].clock.elapsed, e.clock.elapsed)
                self.assertEqual(v["elapsed"].clock.utc, e.clock.utc)
                self.assertEqual(
                    v["names"].text.split("=")[0].split(" ")[-1] in r.NAMES["train"],
                    True,
                )
                for case in v.values():
                    self.assertEqual(operands(e), operands(case))
                    self.assertEqual(case.answer, e.answer)
                    self.assertEqual(case.program, e.program)
                    verify_event(engine, case)
        with self.assertRaises(ValueError):
            r.variants(replace(plans[0].events[0], family="time"))
        with self.assertRaises(ValueError):
            r.variants(replace(plans[0].events[0], text="unexpected"))

    def test_admission(self):
        complete = {"inspect-" + name: n for n, name in enumerate(r.ARMS)}
        self.assertEqual(managed.require_job("inspect-retention", complete).limit, 1800)
        for key in complete:
            with self.assertRaises(PermissionError):
                managed.require_job(
                    "inspect-retention", {k: v for k, v in complete.items() if k != key}
                )
        with self.assertRaises(PermissionError):
            managed.require_job(
                "inspect-retention", {**complete, "inspect-retention": 4}
            )

    def test_language_join(self):
        a = [
            dict(
                domain="python" if i < 24 else "other",
                group=str(i),
                document=i,
                bytes=300,
                labels=118,
                nll=50,
            )
            for i in range(168)
        ]
        self.assertEqual(
            r.document_changes(a, a, identical=True)["paired"]["pooled"]["group_mean"][
                "delta"
            ],
            0,
        )
        b = [dict(a[0], nll=48)] + a[1:]
        self.assertEqual(r.document_changes(a, b)["paired"]["python"]["better"], 1)
        for rows in (b, a[:-1], list(reversed(a)), a[1:] + a[:1]):
            with self.assertRaises(ValueError):
                r.document_changes(a, rows, identical=True)

    def test_width_and_stop(self):
        short = reading.classify("-18254", "-1825", [SIGN, 4, 3, 2, 1, END], True)
        self.assertEqual(
            [
                short[k]
                for k in (
                    "short",
                    "prefix_short",
                    "early_end",
                    "first_error_end",
                    "first_error_role",
                )
            ],
            [1] * 5,
        )
        miss = reading.classify("42532", "42332", [4, 3, 2, 1, 0, END], True)
        self.assertTrue(miss["complete_selection"] and miss["aligned_until_error"])
        self.assertFalse(miss["first_error_role"] or miss["exact"])
        stop = reading.classify("1", "1", [0], False)
        self.assertFalse(
            stop["exact"] or stop["last_end"] or stop["complete_selection"]
        )
        other = reading.classify("92", "99", [0, 0, END], True)
        self.assertFalse(other["start_digit"] or other["aligned_until_error"])
        with self.assertRaises(ValueError):
            reading.classify("0", "0", [], True)
