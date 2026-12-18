"""Check actual native measurements and the scope of each scientific comparison."""

from unittest import TestCase

from scripts import iii_deliberation_report as report
from scripts import iii_deliberation_review as native
from scripts import iii_paper as paper
from tests.iii.test_deliberation_training import change


class EndpointReview(TestCase):
    @classmethod
    def setUpClass(cls):
        with report.replay():
            cls.review = report.public("review")
            cls.baseline = report.public("baseline")
            cls.training = report.public("training")

    def test_last_generation_unchanged(self):
        v = self.review["attempt"]
        proof = self.training["proof"]
        self.assertEqual(v["before"], self.training["attempts"][-1]["after"])
        self.assertEqual(v["incoming"], v["checkpoint"])
        self.assertEqual(v["chain"], proof["continuity"])
        report.verify_restore(v, proof)
        self.assertEqual(
            self.review["panels"]["standard"]["candidate"]["checkpoint"], proof["checkpoint"]
        )
        self.assertFalse(self.review["composition"])

    def test_unnecessary_correct_call_stays_out_of_retrieval(self):
        sample = self.review["panels"]["standard"]["candidate"]
        self.assertEqual(sample["numeric"]["exact"], 524)
        self.assertEqual(sample["details"]["direct"]["records"]["called_exact"], 1)
        self.assertEqual(native.clean_numeric(sample), 523)
        self.assertEqual(
            self.review["comparisons"]["standard"]["control"]["pairs"]["numeric"]["rows"]["after"],
            523,
        )
        bad = change(
            self.review,
            ("panels", "standard", "candidate", "details", "direct", "records", "called_exact"),
            0,
        )
        with self.assertRaises(ValueError):
            native.clean_numeric(bad["panels"]["standard"]["candidate"])

    def test_whole_scenario_changes(self):
        p = paper.endpoint_panels(self.baseline, self.training, self.review)
        for split, views in p.items():
            self.assertEqual(
                {k: v["update"] for k, v in views.items()},
                dict(parent=40783, transition=49161, control=76369, candidate=76369),
            )
            for name, pair in self.review["comparisons"][split].items():
                self.assertIn(name, ("parent", "control", "transition"))
                for task, n, r in (("numeric", 896, 336), ("current", 128, 64)):
                    v = pair["pairs"][task]
                    for key, total in (("rows", n), ("roots", r)):
                        self.assertEqual(v[key]["n"], total)
                        self.assertEqual(sum(v[key][g] for g in ("gains", "losses", "ties")), total)
                    self.assertEqual(v["roots"]["presentations"], n)
                    self.assertEqual(sum(pair["distribution"][task]["draws"].values()), 2000)
                    rows = v["rows"]
                    self.assertAlmostEqual(
                        v["roots"]["delta"], (rows["after"] - rows["before"]) / n
                    )

    def test_calculator_support_and_exact_termination(self):
        for split in ("standard", "transfer"):
            v = self.review["panels"][split]["candidate"]
            detail = v["details"]
            required = detail["computation"]["all"]
            self.assertEqual(sum(detail["stages"]["all"].values()), 1408)
            self.assertEqual(required["supported_exact"], v["counts"]["joint"])
            self.assertEqual(
                required["supplied_success"] - required["supported_exact"],
                required["rescued_by_marker"],
            )
            for mode in ("autonomous", "marker"):
                q = v["all_programs"][mode + "/all"]
                p = v["proof"][mode + "/all"]
                self.assertEqual(q["n"], 1408)
                self.assertEqual(q["historical"], p["joint"])
                self.assertLessEqual(
                    q["proven"], q.get("audit/reference", 0) + q.get("audit/structural", 0)
                )
                self.assertLessEqual(p.get("exact/inequivalent", 0), q.get("audit/inequivalent", 0))
                self.assertEqual(sum(x for key, x in q.items() if key.startswith("audit/")), 1408)
            self.assertEqual(
                v["counts"]["false"],
                detail["direct"]["all"]["wrong_called"] + detail["direct"]["all"]["called_exact"],
            )

    def test_inherited_comparisons_and_displays(self):
        native.inherited(self.review)
        for stage, part, n in (
            ("foundation", "criteria", 10),
            ("elementary", "criteria", 14),
            ("companion", "checks", 13),
        ):
            r = self.review[stage]
            self.assertEqual(len(r[part]), n)
            self.assertEqual(r["passed"], all(r[part].values()))
        z = self.review["display_and_clock"]["display"]
        for kind in ("sum", "difference"):
            x = z[kind]
            self.assertEqual(x["both"] + x["original_only"], x["original"])
            self.assertEqual(x["both"] + x["swapped_only"], x["swapped"])
            self.assertLessEqual(x["both"] + x["original_only"] + x["swapped_only"], 64)
        self.assertEqual(
            z["sum"]["original"] + z["difference"]["original"],
            self.review["panels"]["standard"]["candidate"]["families"]["records"]["joint"],
        )

    def test_tampered_replay(self):
        r = self.review
        with report.replay():
            for path, altered in (
                (("attempt", "restore"), self.training["attempts"][-1]["restore"]),
                (("attempt", "before"), self.training["attempts"][-1]["before"]),
                (("panels", "transfer", "candidate", "checkpoint"), self.training["origin"]),
                (("comparisons", "standard", "transition", "pairs", "numeric", "rows", "n"), 895),
                (("panels", "standard", "candidate", "all_programs", "marker/all", "n"), 1407),
                (("strata", "standard", "conditions", "verified", "n"), 1471),
                (("display_and_clock", "display", "sum", "both"), 65),
                (("companion", "passed"), not r["companion"]["passed"]),
            ):
                bad = change(r, path, altered)
                with self.subTest(path=path), self.assertRaises(ValueError):
                    native.verify_native(bad, "review")
