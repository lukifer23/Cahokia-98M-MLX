"""Fit analysis on public data, with real byte-BPE training and Wasmtime."""

from collections import Counter
from dataclasses import asdict, replace
import json
import os
import unittest

from cahokia.compute.decimal import DecimalEngine
from cahokia.iii.batch import event_batch, operands
from cahokia.iii.config import Config
from cahokia.iii.limits import Limits
from time import monotonic
from scripts.iii_route.fit import JOBS, check_prefix, endpoint_path, phase
from scripts.iii_route.fit_scores import counts, differences, unpack
from scripts.iii_route.transfer import fresh, shape, validate
from tests.iii.support import public_home, tokenizer


def public_panel():
    cfg, t, e = Config.load(), tokenizer(), DecimalEngine()
    anchor = next(
        q.event for q in event_batch(cfg, t, e, 0, 2096).examples if q.event.family == "action"
    )
    return fresh(cfg, t, e, anchor, set(), set(), Limits(monotonic() + 60).check)


class Fit(unittest.TestCase):
    def test_single_changes(self):
        with public_home():
            groups = list(public_panel())
            self.assertEqual(groups, list(public_panel()))
        self.assertEqual(len(groups), 64)
        cells, times = Counter(), Counter()
        pairs = set()
        for group in groups:
            first = group["fresh"]
            event = first[1].event
            op, x, y = event.program[0]
            cells[op, x, shape(event)] += 1
            times[event.clock.availability] += 1
            pairs.add(tuple(sorted(operands(event))))
            self.assertEqual(event, unpack(json.loads(json.dumps(asdict(event)))))
            for kind, rows in group.items():
                for old, new in zip(first, rows, strict=True):
                    a, b = old.event, new.event
                    self.assertEqual(a, replace(b, text=a.text))
                    self.assertEqual(old.payload, new.payload)
                    self.assertEqual(old.fields, new.fields)
                    self.assertEqual(operands(a), operands(b)[:2])
                    if kind != "fresh":
                        self.assertNotEqual(a.text, b.text)
                    if kind == "wording":
                        self.assertEqual(a.text.split(". ")[0], b.text.split(". ")[0])
                    if kind == "distractor":
                        self.assertEqual(len(operands(b)), 3)
                        self.assertEqual(a.text.split(". ")[1:], b.text.split(". ")[1:])
                    else:
                        self.assertEqual(len(operands(b)), 2)
            wrong = replace(first[1], event=replace(event, program=((op, y, x),)))
            with self.assertRaises(ValueError):
                validate((first[0], wrong, *first[2:]))
        self.assertEqual(len(pairs), 64)
        self.assertEqual(sorted(cells.values()), [4] * 16)
        self.assertEqual(sorted(times.values()), [16] * 4)

    def test_read_only(self):
        self.assertLessEqual(sum(JOBS.values()), 600)
        self.assertEqual([phase(j) for j in JOBS], ["iii-audit"] + ["iii-pair-evaluation"] * 2)
        with self.assertRaises(ValueError):
            phase("routing")
        self.assertNotEqual(endpoint_path("routing"), endpoint_path("control"))
        with self.assertRaises(KeyError):
            endpoint_path("paired")
        with self.assertRaises(ValueError):
            check_prefix([], 0)

    @unittest.skipUnless(os.environ.get("CAHOKIA_III_MLX_CPU") == "1", "explicit eager MLX tests")
    def test_real_joins(self):
        from cahokia.iii.checks import cpu_check

        with cpu_check():
            import mlx.core as mx
            from cahokia.iii.model import CahokiaIII
            from cahokia.iii.inference import intervention
            from cahokia.iii.scoring import grade

            model, tok, engine = CahokiaIII(Config.load()), tokenizer(), DecimalEngine()
            model.eval()
            with public_home():
                rows = next(public_panel())["fresh"]
            scores = []
            for q in rows:
                event = q.event
                for mode in (("autonomous", "marker") if event.required else ("autonomous",)):
                    reply = intervention(
                        model, tok, engine, event, mode, depth=2, limit=2, dtype=mx.float32
                    )
                    scores.append(grade(event, reply, engine))
            e = rows[1].event
            op, x, _ = e.program[0]
            row = dict(
                root=e.root, op=op, lhs=x, cue="plus" in e.text or "minus" in e.text, scores=scores
            )
            c = counts(row)
            self.assertEqual((c["pairs"], c["roots"]), (2, 1))
            self.assertEqual(differences([row], [row], "repeat")["served"]["delta"], 0)
            with self.assertRaises(ValueError):
                counts(dict(row, scores=scores[:-1]))
            with self.assertRaises(ValueError):
                counts(dict(row, scores=scores[::-1]))
            with self.assertRaises(ValueError):
                differences([row], [dict(row, lhs=1 - x)], "changed")
