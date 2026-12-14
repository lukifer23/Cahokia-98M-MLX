import math
import unittest
from dataclasses import replace

from cahokia.compute.decimal import DecimalEngine
from cahokia.iii.batch import audit, encode, event_batch, group, operands
from cahokia.iii.config import CALL, END, PAD, SIGN, TURN, Config, fingerprint
from cahokia.iii.events import scenario, withheld
from cahokia.iii.execution import Clock, execute, support
from cahokia.iii.schedule import Cursor, FAMILIES, depth
from tests.iii.support import tokenizer


class Curriculum(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.c = Config.load()
        cls.t = tokenizer()
        cls.e = DecimalEngine()

    def test_causal_targets(self):
        for family in FAMILIES:
            for item in group(self.c, self.t, self.e, "train", family, 0)[0]:
                event = item.event
                length = len(item.x)
                stop = max(i for i, m in enumerate(item.mask) if m)
                first = item.mask.index(True)
                self.assertEqual(item.x[1 : stop + 1], item.y[:stop])
                self.assertEqual(item.y[stop], TURN)
                self.assertEqual(item.x[stop + 1 :], [PAD] * (length - stop - 1))
                self.assertEqual(item.y[stop + 1 :], [PAD] * (length - stop - 1))
                self.assertEqual(length, self.c.training.event_length)
                self.assertEqual(item.decision, -1 if event.supplied else first)
                self.assertEqual(item.fields[len(event.program)][0], 0 if event.required else -1)
                labels = [y for y, m in zip(item.y, item.mask) if m]
                self.assertEqual(len(labels), item.counts["assistant"])
                self.assertEqual(self.t.decode(labels), event.answer)
                if event.program:
                    self.assertEqual(item.payload[40], 1.0)
                    self.assertEqual(item.position, first + int(event.required))
                    self.assertEqual(item.x[item.position], CALL)
                    self.assertEqual(labels[0] == CALL, event.required)
                    self.assertFalse(any(withheld(v) for v in operands(event)))
                    magnitude = event.answer.lstrip("-")
                    want = (
                        ([SIGN] if event.answer.startswith("-") else [])
                        + list(range(len(magnitude) - 1, -1, -1))
                        + [END]
                    )
                    self.assertEqual([x for x in item.roles if x >= 0], want)
                    self.assertEqual(item.roles[: item.position], [-1] * item.position)
                else:
                    self.assertEqual((item.position, sum(item.payload)), (-1, 0.0))
        event = scenario(1, "development", "echo", 3)[0]
        with self.assertRaises(ArithmeticError):
            encode(replace(event, answer=str(int(event.answer) + 1)), self.t, self.e, 128)

    def test_disjoint_replenishment(self):
        root = group(self.c, self.t, self.e, "train", "action", 30)[0]
        banned = frozenset([fingerprint(root[2].event.text)])
        a = group(self.c, self.t, self.e, "train", "action", 30, forbidden=banned)
        self.assertEqual(a, group(self.c, self.t, self.e, "train", "action", 30, forbidden=banned))
        self.assertGreater(a[1]["protected"], 0)
        self.assertEqual(len({x.event.root for x in a[0]}), 1)
        self.assertFalse({x.event.root for x in root} & {x.event.root for x in a[0]})
        for i in range(8):
            self.assertTrue(
                all(
                    withheld(int(x.event.answer))
                    for x in group(self.c, self.t, self.e, "transfer", "echo", i)[0]
                )
            )
        prompts = []
        for split in ("train", "development", "transfer"):
            examples = {
                x.event.text
                for family in FAMILIES
                for index in range(8)
                for x in group(self.c, self.t, self.e, split, family, index)[0]
            }
            for previous in prompts:
                self.assertFalse(examples & previous)
            prompts.append(examples)

    def test_actual_depth_contingency(self):
        result = audit(self.c, self.t)
        for r in result:
            h = r["exposure"]
            self.assertEqual(h["rows"], 256)
            self.assertEqual(r["distinct_inputs"], 256)
            self.assertEqual(sum(h[f"clock/{k}"] for k in range(4)), 256)
            self.assertTrue(h["places"] > 0)
            self.assertEqual(h["routing"] + h["returns"] - h.get("calls", 0), 256)
        self.assertTrue(sum(r["exposure"].get("replaced/reserved", 0) for r in result) > 0)
        self.assertEqual(
            event_batch(self.c, self.t, self.e, 2, 325).identity,
            event_batch(self.c, self.t, self.e, 2, 325).identity,
        )

    def test_time_and_action_controls(self):
        for i in range(20):
            for family in ("time", "integrated"):
                events = scenario(71, "development", family, i)
                self.assertEqual(len({e.text for e in events}), 1)
                self.assertEqual(events[1].answer, events[2].answer)
                self.assertNotEqual(events[0].answer, events[1].answer)
                self.assertEqual(events[-1].answer, "unknown")
                self.assertEqual(events[1].clock.elapsed - events[0].clock.elapsed, 1)
                self.assertNotEqual(events[1].clock.features(), events[0].clock.features())
            variants = scenario(71, "train", "invariance", i)
            self.assertEqual(len({(e.text, e.answer, e.program) for e in variants}), 1)
            self.assertEqual({e.clock.availability for e in variants}, {0, 1, 2, 3})
            a, b, c, d = scenario(71, "train", "action", i)
            self.assertEqual([e.required for e in (a, b, c, d)], [False, True, False, True])
            self.assertEqual(operands(a), operands(b))
            self.assertEqual(a.clock, b.clock)
        for t in (Clock(None, math.inf), Clock(True), Clock(None, -1), Clock(event=-1)):
            with self.assertRaises(ValueError):
                t.features()

    def test_engine_semantics(self):
        self.assertEqual(execute(self.e, "value -.5", []).result.status, "unavailable")
        self.assertEqual(execute(self.e, "value 1", [[0] * 88] * 8).result.status, "invalid")
        self.assertEqual(
            support(self.e, ((2, 0, 1),), ((1, 1, 32), (2, 32, 0)), (4, 9)), "structural"
        )
        self.assertEqual(support(self.e, ((2, 0, 1),), ((1, 0, 32),), (4, 0)), "accidental")
        self.assertEqual(support(self.e, ((2, 0, 1),), ((3, 0, 1),), (4, 0)), "accidental")

    def test_unused_arithmetic_can_change_execution_domain(self):
        reference = ((1, 0, 32),)
        risky = ((4, 0, 0), (1, 0, 32))
        self.assertEqual(self.e.run(reference, (46340,)).value, self.e.run(risky, (46340,)).value)
        self.assertEqual(self.e.run(risky, (46341,)).status, "overflow")
        self.assertEqual(self.e.run(reference, (46341,)).status, "ok")
        self.assertEqual(support(self.e, reference, risky, (46340,)), "accidental")
        # Local tests still agree at smaller inputs. That does not prove equivalence.
        self.assertEqual(support(self.e, reference, risky, (4,)), "probed")
        self.assertEqual(support(self.e, reference, ((6, 0, 0), (1, 0, 32)), (4,)), "structural")

    def test_schedule_recovery(self):
        cursor = Cursor()
        total = self.c.training.text_targets * 1000
        with self.assertRaises(ValueError):
            cursor.transition(self.c, total)
        for j in range(120):
            stream, i, d = cursor.next(self.c)
            self.assertEqual(stream, "event" if j % 12 == 11 else "text")
            cursor = cursor.applied(self.c)
            self.assertEqual(cursor.update, j + 1)
        self.assertEqual((cursor.event_steps, cursor.text_steps), (10, 110))
        self.assertTrue(cursor.in_band(self.c, total))
        moved = cursor.transition(self.c, total)
        self.assertEqual(moved.next(self.c), ("text", 0, depth(self.c, 1, "text", 0)))
        self.assertEqual(cursor.update, moved.update)
        with self.assertRaises(ValueError):
            replace(cursor, event_steps=9).validate(self.c, expected_update=cursor.update)
        with self.assertRaises(ValueError):
            replace(cursor, event_steps=8).validate(self.c)
