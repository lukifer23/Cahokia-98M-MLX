import math
import unittest
from collections import Counter

from cahokia.compute.program import ProgramEngine, decode, literals
from cahokia.data.events import Clock, event, stream_at


class Events(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.engine = ProgramEngine()

    def test_programs(self):
        training = set()
        for split in ("train", "development"):
            for i in range(2048):
                case = event(split, i)
                self.assertEqual(case, event(split, i))
                if split == "train":
                    training.add(case.text)
                else:
                    self.assertNotIn(case.text, training)
                if case.program:
                    output = self.engine.run(case.program, literals(case.text))
                    self.assertEqual(output.status, "ok")
                    self.assertEqual(str(output.value), case.answer)
                    self.assertLessEqual(output.fuel, 128)
                    self.assertEqual(len(output.features()), 48)

    def test_signed_literals_and_bad_programs(self):
        self.assertEqual(literals("x -7. y +13, z 5."), (-7, 13, 5))
        for invalid in ["7.4", "42-1", "2,203", "1/2", "5a", "2147483648", "5 " * 33]:
            with self.assertRaises(ValueError):
                literals(invalid)
        for program in [(), ((1, 1, 32),), ((1, -1, 32),), ((4, True, 0),),
                        ((1, 0, 32),) * 9, ((0, 32, 32),)]:
            self.assertEqual(self.engine.run(program, (1,)).status, "invalid")
        overflow = self.engine.run(((4, 0, 0),), (-2**31,))
        self.assertEqual(overflow.status, "overflow")
        self.assertIsNone(overflow.value)
        self.assertEqual(sum(overflow.features()[:32]), 0)
        minus = self.engine.run(((1, 0, 32),), (-1,))
        self.assertEqual(sum(minus.features()[:32]), 32)

    def test_pointer_mask(self):
        rows = [[0.] * 88 for _ in range(8)]
        rows[0][1] = rows[0][11] = 10.
        rows[0][40] = 2.
        self.assertEqual(decode(rows, 1), ((1, 32, 32),))
        self.assertEqual(decode(rows, 4), ((1, 3, 32),))

    def test_clock(self):
        self.assertEqual(Clock().features()[:8], [0.] * 8)
        self.assertEqual(len(Clock(1., 0., 2).features()), 12)
        self.assertNotEqual(Clock().features(), Clock(0., 0.).features())
        for invalid in (Clock(math.nan), Clock(elapsed=-1.), Clock(event=-1)):
            with self.assertRaises(ValueError):
                invalid.features()

    def test_schedule(self):
        counts = Counter()
        depths = {True: Counter(), False: Counter()}
        for index in range(800):
            procedure, cursor, depth = stream_at(index)
            self.assertEqual(cursor, counts[procedure])
            counts[procedure] += 1
            depths[procedure][depth] += 1
        self.assertEqual(counts[True], 40)
        for count in depths.values():
            self.assertEqual(count[2], count[1] * 2)
            self.assertEqual(count[1], count[3])


class Cursor(unittest.TestCase):
    def test_restart_cursors(self):
        from cahokia.data.events import BATCH
        from cahokia.training.ii import cursor_at, validate_cursor
        text = events = 0
        for i in range(500):
            self.assertEqual(cursor_at(i), (text, events))
            row = dict(mastery_updates=9, update=i+9, mastered=True, next_source_cursor=text,
                       next_event_cursor=events, targets_seen=text+7, event_targets_seen=7)
            validate_cursor(row)
            with self.assertRaises(ValueError):
                validate_cursor({**row, "next_source_cursor": text+1})
            if stream_at(i)[0]:
                events += BATCH
            else:
                text += 4096
