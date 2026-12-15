"""CPU checks of the frozen interval, isolated lineage and time categories."""

from collections import Counter
import os
import tempfile
import unittest

from cahokia.campaign import compute_session
from cahokia.compute.decimal import DecimalEngine
from cahokia.iii.accounting import budget, entries
from cahokia.iii.artifacts import sign
from cahokia.iii.config import Config
from scripts.iii_foundation.curriculum import matched_batches
from scripts.iii_pair.exposure import ARMS, BASE, END, verify_step
from scripts.iii_pair.window import allowance, branch, phase, source
from tests.iii.support import tokenizer


class Matched(unittest.TestCase):
    def test_budget(self):
        w = dict(reserve_at=27000, compute=28800, arm_seconds=5400, evaluation=5400)
        used = Counter(control=201.1)
        self.assertEqual(allowance(w, "control", used, 0), 5198)
        self.assertEqual(allowance(w, "paired", used, 0), 5400)
        used["eval"] = 5300
        with self.assertRaises(PermissionError):
            allowance(w, "control", used, 0)
        self.assertEqual(allowance(w, "echo", used, 0), 100)
        with self.assertRaises(PermissionError):
            allowance(w, "control", Counter(), 20000)
        with self.assertRaises(PermissionError):
            allowance(w, "depth", Counter(eval=5400), 0)
        with self.assertRaises(PermissionError):
            allowance(w, "paired", Counter(paired=5400), 0)
        with self.assertRaises(PermissionError):
            allowance(w, "prepare", Counter(), 26990)
        with self.assertRaises(ValueError):
            phase("third")

    def test_real_charge_categories(self):
        original = os.environ.get("CAHOKIA_HOME")
        with tempfile.TemporaryDirectory() as path:
            try:
                os.environ["CAHOKIA_HOME"] = path
                for job in (
                    "prepare",
                    "control",
                    "science-control",
                    "binding-control",
                    "paired",
                ):
                    with compute_session(phase(job)):
                        self.assertTrue(entries()[-1]["finish_utc"] is None)
                rows = entries()
                totals = budget(rows)
                self.assertEqual(
                    totals["broad_seconds"], rows[1]["seconds"] + rows[4]["seconds"]
                )
                self.assertEqual(totals["data_seconds"], rows[0]["seconds"])
                self.assertAlmostEqual(
                    totals["other_seconds"], sum(rows[i]["seconds"] for i in (0, 2, 3))
                )
            finally:
                if original is None:
                    del os.environ["CAHOKIA_HOME"]
                else:
                    os.environ["CAHOKIA_HOME"] = original

    def test_source_partition_and_cross_treatment(self):
        from cahokia.iii.provenance import sources

        scripts = source()
        self.assertIn("iii_foundation/curriculum.py", scripts)
        self.assertIn("iii_pair/worker.py", scripts)
        self.assertFalse(set(sources()).intersection("scripts/" + k for k in scripts))
        cfg, tok, engine = Config.load(), tokenizer(), DecimalEngine()
        index = 2096
        for index in range(index, index + 16):
            pair = matched_batches(cfg, tok, engine, index)
            if pair[0].identity != pair[1].identity:
                break
        self.assertNotEqual(pair[0].identity, pair[1].identity)
        # Only use real batch digests, and exercise rejection of either treatment as the other.
        metadata = dict(update=BASE + 1, stream="event", depth=pair[0].depth, lr_fraction=1)
        order = [
            dict(
                metadata,
                work=[b.identity for b in pair],
                exposure=[dict(b.exposure()) for b in pair],
            )
        ]
        for i, arm in enumerate(ARMS):
            row = dict(metadata, work=pair[i].identity, exposure=dict(pair[i].exposure()))
            verify_step(arm, order, row)
            with self.assertRaises(ValueError):
                verify_step(ARMS[1 - i], order, row)
            for change in (
                dict(update=BASE),
                dict(update=END + 1),
                dict(lr_fraction=0.5),
                dict(exposure={}),
            ):
                with self.assertRaises(ValueError):
                    verify_step(arm, order, dict(row, **change))

    def test_branch_is_anchored_and_distinct(self):
        inputs = source()
        base = sign(dict(config=Config.load().identity, source=inputs))
        plan = sign(dict(parent=base["identity"]))
        a, b = [branch(base, arm, plan, inputs) for arm in ARMS]
        self.assertEqual(len({r["identity"] for r in (a, b, base)}), 3)
        self.assertEqual(a["experiment"]["origin"], b["experiment"]["origin"])
        with self.assertRaises(ValueError):
            branch(a, "paired", plan, inputs)
        with self.assertRaises(ValueError):
            branch(base, "extra", plan, inputs)
        with self.assertRaises(ValueError):
            branch(base, "paired", dict(plan, parent=a["identity"]), inputs)
