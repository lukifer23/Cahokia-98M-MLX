"""Authenticate the two measured endpoints and the terminal ledger using public data."""

from copy import deepcopy
from unittest import TestCase

from cahokia.iii.artifacts import sign
from scripts.retention import book, continuation, comparison, development as dev, panels, result


class CompletedRelease(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dev, cls.probes, cls.held = result.inputs()
        cls.obj = dev.publication(result.NAME)

    def test_checked_costs_and_targets(self):
        final = result.verify(self.obj, self.dev, self.probes, self.held)
        self.assertEqual(final["verified"], self.dev["standard"]["checkpoint"])
        self.assertEqual(final["receipt"]["job"], "verify")
        self.assertEqual(final["charges"][0]["id"], 430)
        self.assertEqual(
            [v["job"] for v in final["charges"] if v["outcome"] == "completed"].count("train"), 1
        )
        self.assertLessEqual(sum(v["seconds"] for v in final["charges"]), book.LIMIT)
        for key, n in dict(original=3, targets=9, paired=2, safeguards=15, challenges=4).items():
            self.assertEqual(len(final["verdict"][key]), n)
        self.assertFalse(final["verdict"]["composition"])
        for arm in panels.ARMS:
            p, t = self.probes[arm], self.held[arm]
            self.assertEqual(p["source"], t["source"])
            self.assertNotEqual(p["receipt"]["decision"], t["receipt"]["decision"])
            self.assertEqual(p["summary"]["arithmetic"]["groups"], 64)
            self.assertEqual(p["summary"]["arithmetic"]["counts"]["autonomous/all"]["n"], 896)
            self.assertEqual(p["state"]["transfer"]["n"], 256)
            self.assertEqual(len(p["local"]), 12)
            self.assertEqual(t["standard"]["roots"], 768)
            self.assertNotIn("official", t["standard"])
            self.assertEqual(
                t["completion"]["pooled"]["groups"], t["repetition"]["pooled/generated"]["n"]
            )
        q = final["comparisons"]["probe"]["by_width"]
        self.assertEqual(q["long"]["presentations"], 400)
        self.assertEqual(q["all"]["n"], 64)

    def test_reject_independent_ledger_and_panel_edits(self):
        for path in (
            ("future", "summary", "slices", 0, "end"),
            ("future", "summary", "counts", "rows"),
            ("future", "summary", "decision", "extended"),
            ("followup", "candidate", "material", "overlap"),
            ("followup", "candidate", "summary", "display", "difference", "both"),
            ("followup", "control", "numerical", "n"),
            ("charges", 2, "seconds"),
            ("charges", 3, "policy", "physical_floor"),
            ("charges", 4, "policy", "reserved_ceiling"),
            ("charges", 6, "applied"),
            ("after", "budget_seconds"),
            ("future", "summary", "counts", "routing"),
            ("after", "ledger_seconds"),
            ("verdict", "targets", "clean"),
            ("verdict", "extended"),
            ("comparisons", "probe", "by_width", "long", "presentations"),
            ("comparisons", "probe", "states", "transfer", "all_four", "after"),
        ):
            with self.subTest(path=path):
                r = deepcopy(self.obj)
                r.pop("identity")
                v = r
                for k in path[:-1]:
                    v = v[k]
                a = v[path[-1]]
                v[path[-1]] = not a if type(a) is bool else a + 1
                with self.assertRaises(ValueError):
                    result.verify(sign(r), self.dev, self.probes, self.held)

    def test_next_work_and_published_panels(self):
        x = continuation.handoff(self.dev, self.obj)
        self.assertEqual(x, dev.publication("iii-retention-handoff"))
        self.assertFalse(x["authorization"])
        self.assertEqual(x["period"]["rows"], 80)
        self.assertEqual(x["superperiod_offset"], 53)
        self.assertEqual(x["next"]["schedule"], ["text", 11283, 3])
        self.assertEqual(x["projection"]["first"][-1]["index"], 1253)
        self.assertEqual(x["projection"]["update"], 76369)
        self.assertEqual(x["prepared"]["slices"][-1]["end"], 76369)
        changed = deepcopy(self.dev)
        changed["next"]["schedule"][-1] = 1
        with self.assertRaises(ValueError):
            continuation.handoff(changed, self.obj)
        for path, source in comparison.render(self.dev, self.probes, self.held, self.obj).items():
            self.assertEqual(path.read_text(), source)

    def test_reject_changed_conditions_and_arm_swap(self):
        for panel, arms in (("probe", self.probes), ("transfer", self.held)):
            for label, r in arms.items():
                opposite = next(k for k in panels.ARMS if k != label)
                with self.assertRaises(ValueError):
                    panels.verify(r, panel, opposite, self.dev)
                altered = deepcopy(r)
                altered.pop("identity")
                if panel == "probe":
                    altered["summary"]["arithmetic"]["counts"]["autonomous/width/6"]["n"] += 1
                else:
                    altered["repetition"]["pooled/generated"]["n"] += 1
                with self.assertRaises(ValueError):
                    panels.verify(sign(altered), panel, label, self.dev)
