import json
import unittest
from dataclasses import asdict

from cahokia.eval.records import Answer, score


class RecordScorerTest(unittest.TestCase):
    def test_scores_format_separately_from_corrections_and_decision(self):
        gold = Answer({"announced": False, "fee": 1}, ["row-4"], [], 101, "cap", "accept")
        response = asdict(gold)
        self.assertTrue(score(json.dumps(response), gold)["exact"])
        response["facts"]["fee"] = True
        response["evidence"] = ["row-1"]
        result = score(json.dumps(response), gold)
        self.assertTrue(result["format"])
        self.assertTrue(result["decision"])
        self.assertFalse(result["facts"])
        self.assertFalse(result["evidence"])
        self.assertFalse(result["exact"])

    def test_rejects_duplicate_keys_duplicate_citations_and_answer_stuffing(self):
        gold = Answer({}, ["row-4"], ["fee"], None, "missing", "abstain")
        canonical = json.dumps(asdict(gold))
        invalid = (
            canonical[:-1] + ', "decision": "accept"}',
            canonical.replace('["row-4"]', '["row-4", "row-4"]'),
            "accept reject abstain " + canonical,
            canonical + canonical,
        )
        for response in invalid:
            self.assertFalse(score(response, gold)["format"])
