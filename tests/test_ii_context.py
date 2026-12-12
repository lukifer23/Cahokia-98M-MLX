import unittest
from collections import Counter, defaultdict

from cahokia.data.context import II_SIZES, Document, Windows, context_plan, ii_depth, ii_length


class SingleDocumentSchedule(unittest.TestCase):
    def test_variable_update_count_and_depth_replay(self):
        pools = {size: Windows(size, [Document(0, 2**25, size)]) for size in II_SIZES}
        plan, used = context_plan(pools, 256, 16384, successor=True)
        self.assertEqual(set(used), set(II_SIZES))
        prior = Counter()
        totals = defaultdict(list)
        for step, (length, cursor, count) in enumerate(plan):
            self.assertEqual(length, ii_length(step, 16384))
            self.assertEqual(cursor, prior[length])
            self.assertEqual(length * count, max(8192, length))
            self.assertGreater(count, 0)
            totals[length].append(ii_depth(cursor, count))
            prior[length] += count
        self.assertEqual(dict(prior), used)
        for depths in totals.values():
            self.assertGreaterEqual(len(depths), 4)
            for index in range(0, len(depths)-3, 4):
                self.assertEqual(depths[index:index+4], [2, 1, 2, 3])
        self.assertEqual(max(x[0] for x in plan[:48]), 8192)
        self.assertEqual(max(x[0] for x in plan[:64]), 12288)
        self.assertEqual(max(x[0] for x in plan), 16384)
        self.assertEqual(max(ii_length(i, 12288) for i in range(256)), 12288)

    def test_capacity_shortage_is_never_a_zero_batch(self):
        pools = {size: Windows(size, [Document(0, 2**24, size)]) for size in II_SIZES}
        pools[12288] = Windows(12288, [Document(0, 12288, 1)])
        with self.assertRaisesRegex(ValueError, "insufficient 12288"):
            context_plan(pools, 64, 12288, successor=True)
        with self.assertRaises(ValueError):
            ii_depth(1, 2)
