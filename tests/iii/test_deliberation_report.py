"""Check the actual approved schedule, handoff, cost and exclusions."""

from copy import deepcopy
from unittest import TestCase

from cahokia.iii.artifacts import sign
from scripts import iii_deliberation_report as report


class Preparation(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.record = report.public("preparation")

    def test_transition(self):
        z = self.record
        self.assertEqual(z["attempt"]["ledger"], 454)
        self.assertEqual(z["attempt"]["before"], report.prior()["budget"]["digest"])
        self.assertEqual(z["attempt"]["incoming"], report.prior()["checkpoint"])
        self.assertEqual(z["incoming"]["proof"], report.prior()["next"])
        self.assertEqual(z["work"]["added_targets"] + report.prior()["targets"], 283398144)
        self.assertEqual(z["changed"] + 24487, z["work"]["steps"])
        self.assertEqual(z["architecture"]["inventory"]["parameters"], 82051792)
        self.assertEqual(z["architecture"]["retained"], 79968063)
        self.assertEqual(z["cells"]["addresses"]["same"], 2)
        self.assertEqual(sum(v["n"] for v in z["corpus"]["sample"].values()), 360)
        self.assertEqual(sum(z["cells"]["reduction"].values()), 2720)
        self.assertEqual(z["research"]["roots"], 192)
        self.assertEqual(sum(z["cells"]["route"].values()), 2704)

    def test_reject_substitution(self):
        for path, value in [
            (("window",), report.spec.BINDING),
            (("attempt", "after"), report.spec.PREFIX),
            (("attempt", "charged"), 0),
            (("attempt", "storage"), 52580963841),
            (("attempt", "resources", "on_ac"), False),
            (("incoming", "proof", "loss"), 3.52),
            (("pending", "pending"), 0),
            (("work", "start", "event_steps"), 4444),
            (("work", "update"), 76368),
            (("rate", "intervals", 0, 0), 41161),
            (("research", "depth"), 2),
            (("cells", "time", "4.1.1"), 0),
            (("cells", "routing", "1/0"), 0),
            (("corpus", "stream", "math", "targets"), 0),
        ]:
            record = deepcopy(self.record)
            target = record
            for k in path[:-1]:
                target = target[k]
            target[path[-1]] = value
            del record["identity"]
            with self.subTest(path=path), self.assertRaises(ValueError):
                report.verify_preparation(sign(record))


class Transition(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.r = report.public("baseline")

    def test_claims_use_observed_requests(self):
        standard = self.r["panels"]["standard"]["transition"]
        transfer = self.r["panels"]["transfer"]["transition"]
        self.assertEqual(standard["numeric"]["exact"], 686)
        self.assertEqual(transfer["numeric"]["exact"], 567)
        self.assertEqual(transfer["details"]["preferences"]["direct/all"]["call_roots"], 79)
        self.assertEqual(transfer["counts"]["false"], 164)
        self.assertEqual(
            standard["usage"]["calls_without"], dict(edit=84, integrated=3, reduction=47)
        )
        self.assertEqual(standard["address"]["sum/autonomous"]["slots/0/1"], 49)
        self.assertEqual(standard["address"]["sum/marker"]["old"], 52)
        self.assertEqual(self.r["display_and_clock"]["display"]["sum"]["both"], 0)
        self.assertEqual(self.r["state"]["development"]["all_four"], 36)
        self.assertEqual(self.r["state"]["transfer"]["all_four"], 46)

    def test_probed_and_proven_are_separate(self):
        for split, expected in (("standard", (16, 0, 12, 859)), ("transfer", (16, 0, 11, 903))):
            group = self.r["panels"][split]
            for key, number in zip(("parent", "control", "transition"), expected[:3], strict=True):
                cell = group[key]["proof"]["autonomous/all"]
                self.assertEqual(cell.get("probed", 0), number)
                self.assertEqual(cell.get("exact/inequivalent", 0), number)
                self.assertEqual(cell.get("result/unavailable", 0), 0)
            detail = group["transition"]["all_programs"]
            self.assertEqual(detail["autonomous/all"]["proven"], expected[-1])
            self.assertEqual(detail["autonomous/reduction"]["proven"], 0)

    def test_private_fields_stay_private(self):
        forbidden = set(
            "tokens output observations members programs text root tape findings witness password private answers".split()
        )

        def visit(a, path=()):
            if isinstance(a, dict):
                self.assertFalse(set(a) & forbidden, set(a) & forbidden)
                for key, v in a.items():
                    if key == "hits":
                        self.assertEqual(path[-2], "primary")
                        self.assertIs(type(v), int)
                    visit(v, path + (key,))
            if isinstance(a, list):
                self.assertLessEqual(len(a), 8)
                for v in a:
                    visit(v, path)

        visit(self.r)

    def test_unpaired_effect_or_changed_score_rejected(self):
        for path in [
            ("panels", "transfer", "transition", "details", "preferences", "direct/all", "calls"),
            ("panels", "standard", "parent", "proof", "marker/all", "result/inequivalent"),
            ("panels", "standard", "transition", "numeric", "exact"),
            ("comparisons", "standard", "parent", "pairs", "current", "rows", "gains"),
            ("display_and_clock", "display", "sum", "both"),
        ]:
            o = deepcopy(self.r)
            m = o
            for k in path[:-1]:
                m = m[k]
            m[path[-1]] += 1
            del o["identity"]
            with self.subTest(path=path), self.assertRaises(ValueError):
                report.review.verify_native(sign(o))


class Qualification(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.m = report.public("migration")
        cls.q = report.public("qualification")

    def test_inventory_and_paths(self):
        m = self.m
        self.assertEqual(m["next"], report.prior()["next"])
        self.assertEqual(m["copied"]["copied"], report.prior()["tensors"])
        self.assertEqual((m["copied"]["weights"], m["copied"]["slots"]), (126, 174))
        self.assertEqual(
            sum(s[a + "/bytes"] for s in m["inventory"].values() for a in ("retained", "fresh")),
            718021092,
        )
        self.assertEqual([v["commit"] for v in m["paths"].values()], [1, 2, 2])
        for v in m["paths"].values():
            self.assertEqual(v["dispatched"], 1)
            self.assertTrue(v["generation"]["marker"]["called"])
            self.assertFalse(v["generation"]["verified"]["called"])
        self.assertEqual(len(m["activity"]), 10)
        self.assertTrue(all(v > 0 for v in m["activity"].values()))

    def test_count_updates_once(self):
        q = self.q
        self.assertEqual(q["through"] - report.spec.BASE, 128)
        self.assertEqual(q["attempts"][0]["incoming"], self.m["checkpoint"])
        self.assertEqual(q["publications"][0]["update"], 49162)
        self.assertEqual(q["publications"][-1]["state"], q["proof"]["checkpoint"])
        self.assertEqual(q["proof"]["next"]["schedule"], ["text", 18938, 2])
        self.assertEqual(q["targets"], 183570432)
        self.assertEqual(q["added"], 115 * 4096)
        self.assertEqual(q["counts"]["rows"], 13 * 16)
        self.assertEqual(q["qualification"]["read"], 24)
        self.assertEqual(q["qualification"]["terminated"], 41)
        self.assertEqual(q["blocks"], [])
        self.assertEqual(q["streams"]["event"]["components"]["refiner"]["nonzero"], 13)
        self.assertLess(q["charged_rate"], q["synchronized_rate"])

    def test_reject_migration_or_history_change(self):
        for record, verify, path, value in (
            (self.m, report.move.verify_migration, ("paths", "2", "dispatched"), 2),
            (self.m, report.move.verify_migration, ("paths", "3", "cached", 1, "marker"), 0.11),
            (self.m, report.move.verify_migration, ("copied", "new_moments"), 0),
            (self.m, report.move.verify_migration, ("activity", "clock.periods"), 0),
            (self.q, report.train.verify_training, ("qualification", "read"), 17),
            (self.q, report.train.verify_training, ("attempts", 0, "from_update"), 49160),
            (self.q, report.train.verify_training, ("publications", 1, "parent"), self.m["parent"]),
            (self.q, report.train.verify_training, ("charged_rate",), 3000.0),
        ):
            d = deepcopy(record)
            dest = d
            for k in path[:-1]:
                dest = dest[k]
            dest[path[-1]] = value
            del d["identity"]
            with self.subTest(path=path), self.assertRaises(ValueError):
                verify(sign(d))
