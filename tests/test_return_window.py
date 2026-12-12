import runpy
import unittest
from pathlib import Path


CHECK = runpy.run_path(str(Path(__file__).resolve().parents[1] / "scripts/check-returns.py"))


class ReturnWindowTest(unittest.TestCase):
    def test_only_first_ten_periodic_observations_count(self):
        before = [dict(update=n, evaluation="periodic") for n in CHECK["REFERENCE"]]
        after = [dict(update=CHECK["BOUNDARY"] + i, evaluation="periodic") for i in range(1, 12)]
        events = [*before, dict(update=CHECK["BOUNDARY"], evaluation="before"), after[0], *after]
        self.assertEqual(CHECK["select"](events), (before, after[:10]))
        self.assertEqual(CHECK["select"](before + after[:1]), (before, after[:1]))
        with self.assertRaises(ValueError):
            CHECK["select"](events[1:])
        with self.assertRaises(ValueError):
            CHECK["select"](events + [dict(after[-1], changed=True)])
