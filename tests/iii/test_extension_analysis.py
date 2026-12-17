"""Exercise secondary analyses against published evidence and the native scoring semantics."""

from copy import deepcopy
from unittest import TestCase

from cahokia.iii.artifacts import check
from cahokia.iii.events import scenario
from cahokia.iii.scoring import decimal_score, writer_counts
from scripts import iii_extension_analysis as analysis
from scripts.confluence_next.recipe import config
from scripts.retention import development, extension, panels, result


class Evidence(TestCase):
    @classmethod
    def setUpClass(cls):
        record = check(development.publication(result.NAME), extension.handoff()["decision_record"])
        refs = record["panels"]
        cls.measured = record["verdict"]
        cls.native = check(development.publication(development.NAME), refs["review"])
        cls.held = check(
            development.publication(panels.name("transfer", "candidate")),
            refs["transfer-candidate"],
        )
        cls.probe = check(
            development.publication(panels.name("probe", "candidate")), refs["probe-candidate"]
        )

    def test_recover_all_measurable_thresholds_from_the_matched_release(self):
        summary = self.probe["summary"]
        actual = analysis.prior_checks(
            self.native, self.held["standard"], self.probe["state"], summary["arithmetic"]
        )
        self.assertEqual(summary["roles"]["equal"]["joint"], 128)
        self.assertIsNone(actual["safeguards"]["distinct_equal"])
        for k in ("away", "deducted"):
            self.assertEqual(
                self.native["focus"][k]["counts"]["joint"], summary["roles"][k]["joint"]
            )
        for k in ("safeguards", "challenges", "paired", "original", "targets"):
            expected = deepcopy(self.measured[k])
            if k == "safeguards":
                expected["distinct_equal"] = None
            self.assertEqual(actual[k], expected)

    def test_wrong_long_number_denominator_does_not_count_as_retention(self):
        arithmetic = deepcopy(self.probe["summary"]["arithmetic"])
        arithmetic["counts"]["autonomous/width/6"]["n"] -= 1
        with self.assertRaisesRegex(ValueError, "unmatched retention panel"):
            analysis.prior_checks(
                self.native, self.held["standard"], self.probe["state"], arithmetic
            )

    def test_alignment_and_termination_are_different_failures(self):
        def cause(value, stop=True):
            return analysis.classify_number(
                dict(numeric=decimal_score("-135790", value), exact=False, stopped=stop)
            )

        self.assertEqual(cause("-134791"), "digit_3")
        self.assertEqual(cause("-13579"), "width")
        self.assertEqual(cause("-135790", False), "stop")
        self.assertEqual(cause("135790"), "sign")
        self.assertEqual(cause("-0135790"), "malformed")

    def test_reference_halt_is_separate_from_an_omitted_instruction(self):
        for family in ("register", "reduction"):
            for event in scenario(config().seed, "development", family, 0):
                reference = event.program
                self.assertGreater(len(reference), 1)

                def classify(tape):
                    return analysis.writer([dict(writer=writer_counts(reference, tape))])

                n = len(reference)
                self.assertEqual(classify(reference)["first_mismatch"], {"match": 1})
                omitted = classify(reference[:-1])
                self.assertEqual(omitted["lengths"]["short"], 1)
                self.assertEqual(omitted["first_mismatch"], {str(n) + "/missing": 1})
                self.assertEqual(omitted["positions"][str(n)]["emitted"], 0)
                self.assertEqual(
                    classify(reference + reference[:1])["first_mismatch"], {"extra": 1}
                )
