import unittest

from cahokia.data.context import Document, SIZES, TARGETS_PER_UPDATE, Windows, context_plan, planned_context
from cahokia.training.context import learning_fraction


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

    def test_cooldown_depends_on_committed_update_boundary(self):
        self.assertEqual(learning_fraction(7, 10, 2), 1.0)
        self.assertAlmostEqual(learning_fraction(8, 10, 2), 0.55)
        self.assertAlmostEqual(learning_fraction(9, 10, 2), 0.1)
