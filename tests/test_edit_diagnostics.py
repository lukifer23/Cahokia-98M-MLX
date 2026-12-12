import runpy
import unittest
from pathlib import Path


SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


class EditDiagnosticsTest(unittest.TestCase):
    def test_edited_label_is_fixed_across_prompts_in_both_directions(self):
        probe = runpy.run_path(str(SCRIPTS / "decision-probe.py"))
        measures = runpy.run_path(str(SCRIPTS / "score-edits.py"))["measures"]
        rows = []
        for pair, (before, after) in enumerate((("accept", "reject"), ("reject", "accept"))):
            for variant, label in zip(probe["V2_VARIANTS"], (before, after, before, after), strict=True):
                rows.append(dict(pair=pair, variant=variant, gold=dict(decision=label)))
        edited = probe["edited_labels"](rows)
        self.assertEqual(edited, {0: "reject", 1: "accept"})
        for pair in edited:
            odds = {}
            for row in rows:
                if row["pair"] == pair:
                    losses = {k: 1. if row["gold"]["decision"] == k else 2. for k in ("accept", "reject")}
                    odds[row["variant"]] = probe["edited_log_odds"](losses, edited[pair])
            self.assertEqual(odds["entity_swap"], 1.)
            self.assertEqual(measures(odds)["relevant_minus_irrelevant"], 2.)
            self.assertEqual(measures(odds)["correct_flip"], 1)
            self.assertEqual(measures({k: -v for k, v in odds.items()})["reverse_flip"], 1)
