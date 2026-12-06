import unittest

import mlx.core as mx

from cahokia.training.policy import advantages, policy_terms
from cahokia.training.reward import Task, depth_stats, reward, tasks


class RewardTest(unittest.TestCase):
    def test_numeric_rewards_reject_answer_stuffing_and_unfinished_answers(self):
        task = Task(0, "local_arithmetic", "Add 4 and 9.", "13")
        self.assertEqual(reward(task, "13"), (True, True))
        self.assertEqual(reward(task, "13 or 14"), (False, False))
        self.assertEqual(reward(task, "14"), (False, True))
        self.assertEqual(reward(task, "13", terminated=False), (False, False))

    def test_group_gate_requires_mixed_group_signal(self):
        hit = {"reward": 1, "valid": True, "sampled_ids": [12, 5], "latency_seconds": 0.1,
               "grading_seconds": 0.001}
        wrong = {**hit, "reward": 0}
        groups = [[hit, wrong, wrong, wrong] for _ in range(5)] + [[wrong] * 4 for _ in range(19)]
        self.assertTrue(depth_stats(groups, 60)["meets_signal"])
        self.assertFalse(depth_stats([[wrong] * 4 for _ in range(24)], 60)["meets_signal"])
        self.assertIsNone(advantages([1, 1, 1, 1]))
        self.assertEqual(advantages([0, 1, 0, 1]), [-1.0, 1.0, -1.0, 1.0])

    def test_clips_only_the_gain_that_exceeds_bound(self):
        with mx.stream(mx.cpu):
            current = mx.log(mx.array([1.5, 1.5, 0.5, 0.5]))
            zero = mx.zeros((4,))
            loss, kl, clipped = policy_terms(current, zero, current, mx.array([1.0, -1.0, 1.0, -1.0]))
            self.assertTrue(mx.allclose(loss, mx.array([-1.2, 1.5, -0.5, 0.8])).item())
            self.assertTrue(mx.all(kl == 0).item() and mx.all(clipped).item())

    def test_training_only_difficulty_adjustment_relabels_task(self):
        selected = list(tasks(24, "short-answer"))
        self.assertEqual(len({task.prompt for task in selected}), 24)
        self.assertTrue(all(task.family == "decision_only" for task in selected))
        self.assertTrue(all(reward(task, task.answer) == (True, True) for task in selected))
