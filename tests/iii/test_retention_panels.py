"""Public diagnostic joins. Verify measured controls, matched work and split integrity."""

from copy import deepcopy
from unittest import TestCase

from cahokia.iii.artifacts import sign
from scripts.retention import development as dev, figures, panels


class MeasuredPanels(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dev = dev.verify(dev.publication(dev.NAME))
        cls.probe, cls.held = [
            panels.verify(dev.publication(panels.name(k, "candidate")), k, "candidate", cls.dev)
            for k in panels.PANELS
        ]

    def test_roles_and_state(self):
        x = self.probe
        self.assertEqual(x["source"], self.held["source"])
        self.assertEqual(x["summary"]["arithmetic"]["groups"], 64)
        self.assertEqual(x["numerical"]["all"]["n"], 896)
        self.assertEqual(x["state"]["transfer"]["n"], 256)
        for k in ("deducted", "away"):
            self.assertEqual(x["summary"]["roles"][k]["groups"], 32)
            self.assertEqual(x["summary"]["roles"][k]["marker"]["counts"]["n"], 384)
        for path in ("features", "1", "2"):
            self.assertEqual(x["clock"][path]["boundary"]["n"], 64)
        for arm in ("control", "candidate"):
            self.assertCountEqual(
                [r["depth"] for r in x["local"] if r["arm"] == arm], [1, 1, 2, 2, 3, 3]
            )

    def test_equal_arithmetic_and_clock_support(self):
        key = panels.name("probe", "elementary")
        control = panels.verify(dev.publication(key), "probe", "elementary", self.dev)
        self.assertEqual(control["scope"], self.probe["scope"])
        self.assertNotEqual(control["source"]["checkpoint"], self.probe["source"]["checkpoint"])
        pair = dict(elementary=control, candidate=self.probe)
        for x in pair.values():
            for w in "123456":
                cell = x["summary"]["arithmetic"]["counts"]["verified/width/" + w]
                self.assertEqual(cell["n"], x["numerical"][w]["n"])
                self.assertEqual(cell["exact"], x["numerical"][w]["exact"])
            self.assertEqual(
                sum(r["parameters"] for r in x["summary"]["displacement"].values()), 79_968_063
            )
        for name, chart in figures.diagnostic_figures(self.dev, pair).items():
            self.assertEqual((dev.FIGURES / f"iii-retention-{name}.svg").read_text(), chart)

    def test_transfer_is_separate(self):
        x = self.held
        self.assertNotEqual(x["standard"]["identity"], self.dev["standard"]["identity"])
        self.assertNotIn("official", x["standard"])
        self.assertEqual(x["standard"]["roots"], 768)
        self.assertEqual(x["depths"]["2"]["language"], self.dev["standard"]["language"])
        self.assertEqual(
            x["completion"]["pooled"]["groups"], x["repetition"]["pooled/generated"]["n"]
        )

    def test_bad_scope_and_inconsistent_counts_rejected(self):
        for panel, path in (
            ("probe", ("clock", "1", "boundary", "n")),
            ("probe", ("clock", "2", "boundary", "aliased")),
            ("probe", ("local", 0, "text_norm")),
            ("probe", ("state", "development", "all_four")),
            ("transfer", ("repetition", "python/generated", "turn")),
            ("transfer", ("layout", "first", "sum_joint")),
            ("transfer", ("depths", "3", "language", "python", "groups")),
            ("transfer", ("standard", "roots")),
        ):
            with self.subTest(field=path):
                d = deepcopy(self.probe if panel == "probe" else self.held)
                d.pop("identity")
                obj = d
                for key in path[:-1]:
                    obj = obj[key]
                obj[path[-1]] += 300
                with self.assertRaises(ValueError):
                    panels.verify(sign(d), panel, "candidate", self.dev)
