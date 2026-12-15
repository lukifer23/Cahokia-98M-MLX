"""Exercise the real 256-batch routing selection and retained public control."""

from collections import Counter
import unittest

from cahokia.compute.decimal import DecimalEngine
from cahokia.iii.batch import event_batch, operands, protected, RejectGroup
from cahokia.iii.config import Config, TURN
from scripts.iii_pair.exposure import BASE, verify_step
from scripts.iii_route.practice import FIRST, apply, placements_for, render, shape
from scripts.iii_route.study import JOBS, phase
from tests.iii.support import tokenizer


class Routing(unittest.TestCase):
    def test_realized_replacements(self):
        cfg, tok, engine = Config.load(), tokenizer(), DecimalEngine()
        data = [event_batch(cfg, tok, engine, 0, i) for i in range(FIRST, FIRST + 256)]
        selection = placements_for(data, cfg.seed)
        self.assertEqual(selection, placements_for(data, cfg.seed))
        self.assertEqual(len(selection), 128)
        depths, modes = Counter(), Counter()
        before, after = Counter(), Counter()
        for (index, slot), mode in selection.items():
            old = data[index]
            original = old.examples[4*slot].event
            for attempt in range(1024):
                spec = mode + [attempt]
                try:
                    rows = render(cfg, tok, engine, original, spec)
                    break
                except RejectGroup:
                    continue
            else:
                self.fail("could not admit public root")
            new = apply(cfg, tok, engine, old, [[slot, spec]])
            self.assertEqual(new.examples[slot*4:slot*4+4], rows)
            for j, (a, b) in enumerate(zip(old.examples, new.examples, strict=True)):
                self.assertEqual(a.event.clock, b.event.clock)
                if j//4 != slot:
                    self.assertEqual(a, b)
                    continue
                self.assertEqual(a.event.required, b.event.required)
                before[a.event.required, shape(a.event)] += 1
                after[b.event.required, shape(b.event)] += 1
                self.assertFalse(protected(b.event))
                self.assertEqual(b.y[b.decision + sum(b.mask) - 1], TURN)
            for a, b in zip(rows[::2], rows[1::2], strict=True):
                self.assertEqual(a.decision, b.decision)
                self.assertEqual(operands(a.event), operands(b.event))
                self.assertNotEqual(a.event.answer, b.event.answer)
                self.assertEqual(shape(a.event), shape(b.event))
                self.assertEqual(sorted(a.event.text.split()), sorted(b.event.text.split()))
                self.assertEqual(b.fields[0][0], mode[0])
                self.assertFalse(a.counts["fields"])
            depths[index//16, old.depth] += 1
            modes[old.depth, *mode[:2]] += 1
        self.assertEqual(before, after)
        for d, multiplier in ((1, 1), (2, 2), (3, 1)):
            for i in range(16):
                self.assertEqual(depths[i, d], 2*multiplier)
            for op in (2, 3):
                for cue in (0, 1):
                    self.assertEqual(modes[d, op, cue], 8*multiplier)
        with self.assertRaises(ValueError):
            placements_for(data[1:], cfg.seed)
        meta = dict(update=BASE+1, stream="event", depth=new.depth, lr_fraction=1.0)
        entry = [dict(meta, work=[b.identity for b in (old, old, new)],
                      exposure=[dict(b.exposure()) for b in (old, old, new)])]
        for name, batch in (("control", old), ("routing", new)):
            row = dict(meta, work=batch.identity, exposure=dict(batch.exposure()))
            verify_step(name, entry, row)
            with self.assertRaises(ValueError):
                verify_step("control" if name == "routing" else "routing", entry, row)

    def test_limits(self):
        self.assertEqual([j for j in JOBS if phase(j) == "iii-train"], ["routing"])
        self.assertEqual(JOBS["routing"], 5400)
        self.assertLessEqual(sum(n for j, n in JOBS.items() if j != "routing"), 1800)
        with self.assertRaises(ValueError):
            phase("control")
