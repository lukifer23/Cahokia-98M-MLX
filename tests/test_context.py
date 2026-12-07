from collections import Counter, defaultdict
import unittest

from cahokia.data.context import Document, SIZES, TARGETS_PER_UPDATE, Windows, context_plan, planned_context
from cahokia.training import scheduled_depth
from cahokia.training.context import BUCKET_DEPTH_POLICY, context_depth, learning_fraction


class ContextPlanTest(unittest.TestCase):
    def test_window_targets_stay_within_one_document(self):
        pool = Windows(4, [Document(0, 10, 111), Document(10, 9, 222)])
        self.assertEqual({pool.at(index) for index in range(len(pool))}, {0, 4, 10, 14})
        with self.assertRaises(ValueError):
            pool.at(len(pool))

    def test_curriculum_steps_up_to_full_length_and_preserves_short_batches(self):
        windows = {size: Windows(size, [Document(0, 256 * TARGETS_PER_UPDATE + 1, size)]) for size in SIZES}
        plan, used = context_plan(windows, 40, 8192)
        self.assertEqual(max(length for length, _, _ in plan[:16]), 2048)
        self.assertEqual(max(length for length, _, _ in plan[:32]), 4096)
        self.assertEqual(max(length for length, _, _ in plan), 8192)
        self.assertEqual(sum(size * count for size, count in used.items()), 40 * TARGETS_PER_UPDATE)
        self.assertTrue(all(planned_context(index, 1024) == 1024 for index in range(40)))
        self.assertGreater(used[1024], 0)
        with self.assertRaises(ValueError):
            context_plan({size: Windows(size, []) for size in SIZES}, 1, 8192)

    def test_depth_balances_each_length_over_full_schedule_and_resume(self):
        windows = {size: Windows(size, [Document(0, 6500 * TARGETS_PER_UPDATE + 1, size)]) for size in SIZES}
        plan, _ = context_plan(windows, 6484, 8192)
        for phase in range(20):
            def depths(entries, start=0, policy=BUCKET_DEPTH_POLICY):
                return [context_depth(policy, index=index, cursor=cursor, count=count,
                                      base_update=4250 + phase, standard_updates=250)
                        for index, (_, cursor, count) in enumerate(entries, start)]

            full = depths(plan)
            for boundary in (16, 32, 251, 1023, 4883):
                self.assertEqual(depths(plan[boundary:], boundary), full[boundary:])
            buckets = defaultdict(list)
            for depth, (length, cursor, count) in zip(full, plan, strict=True):
                self.assertEqual(cursor, count * len(buckets[length]))
                buckets[length].append(depth)
            self.assertEqual(set(buckets), set(SIZES))
            for series in buckets.values():
                for start in range(0, len(series) - 19, 20):
                    self.assertEqual(Counter(series[start:start + 20]), {1: 3, 2: 14, 3: 3})
            self.assertEqual(depths(plan, policy=None),
                             [scheduled_depth(index + 4250 + phase, True, 250) for index in range(len(plan))])

    def test_cooldown_depends_on_committed_update_boundary(self):
        self.assertEqual(learning_fraction(7, 10, 2), 1.0)
        self.assertAlmostEqual(learning_fraction(8, 10, 2), 0.55)
        self.assertAlmostEqual(learning_fraction(9, 10, 2), 0.1)
