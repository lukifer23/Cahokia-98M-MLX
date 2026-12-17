"""Public reconstruction of the 30% review and its historical references."""

from copy import deepcopy
from unittest import TestCase
from xml.etree import ElementTree

from cahokia.iii.artifacts import sign
from scripts import iii_extension_result as review
from scripts import iii_extension_tables as tables


class ElementaryReview(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.x = review.verify(review.dev.publication(review.NAME))
        cls.training = review.training.verify(review.dev.publication(review.training.NAME))
        cls.old, cls.start, cls.probe, cls.transfer = review.prior()

    def test_frozen_endpoint_and_review_only_charge(self):
        x = self.x
        self.assertEqual(x["source"], self.start["standard"]["checkpoint"])
        self.assertEqual(
            x["checkpoint"], "9732218c5faacb46d799db8714581d724d1b36c92c7fd50ab549098ce0db1c95"
        )
        self.assertEqual(
            x["previous"], "8afb77fa3eafd3d4545a5af849707ab25c6d76a1bd8181da16b6d335dc91b63a"
        )
        self.assertEqual(
            x["restore"], "404e739327559e451f1a142079f734369bbfb370dc3258d1c1a99906891590cd"
        )
        self.assertEqual(x["next"]["schedule"], ["text", 43310, 3])
        self.assertEqual(x["next"]["loss"], 3.626315116882324)
        self.assertFalse(x["composition"])
        self.assertEqual(self.training["update"], 76369)
        self.assertEqual(self.training["targets"], 283398144)
        self.assertEqual(self.training["cursor"]["stage"], 1)
        self.assertEqual(self.training["cursor"]["event_steps"], 7164)
        charges = review.accounting(x, self.training, self.old)
        self.assertAlmostEqual(charges["charged"] - charges["assessment"], 40961.882612665984)
        self.assertGreater(charges["assessment"], 0)
        self.assertLessEqual(charges["elapsed"], 64800)
        self.assertLessEqual(charges["charged"], 57600)

    def test_reconstruct_incoming_outcomes_and_root_changes(self):
        x = self.x
        for key, old, new in (
            ("standard", self.start, x["development"]),
            ("transfer", self.transfer, x["transfer"]),
        ):
            a = x["diagnostics"][key]
            before = old["standard"]["counts"]["total"]
            after = new["standard"]["counts"]["total"]
            self.assertEqual(
                sum(a["changes"]["gains"].values()) - sum(a["changes"]["losses"].values()),
                after["joint"] - before["joint"],
            )
            self.assertEqual(before["joint"], 900 if key == "standard" else 937)
            self.assertEqual(before["clean"], 747 if key == "standard" else 708)
            for panel in ("before", "after"):
                g = a[panel]
                self.assertEqual(g["conditional"]["n"], 64)
                self.assertEqual(sum(v["n"] for v in g["direct"].values()), 1216)
                self.assertEqual(sum(sum(v.values()) for v in g["pipeline"].values()), 1408)
                self.assertEqual(g["programs"]["reduction/marker"]["positions"]["1"]["n"], 256)
            self.assertEqual(x["paired"][key]["language"]["pooled"]["group_mean"]["n"], 168)
        self.assertIsNone(x["retention"]["safeguards"]["distinct_equal"])
        self.assertEqual(x["paired"]["arithmetic"]["autonomous/long"]["presentations"], 400)
        self.assertEqual(x["paired"]["records"]["computations"]["n"], 64)
        self.assertEqual(x["paired"]["display"]["sum/both"]["before"], 0)
        self.assertEqual(x["paired"]["display"]["difference/both"]["before"], 54)
        self.assertEqual(x["paired"]["focus"]["deducted"]["n"], 32)

    def test_exploratory_splits_tie_to_native_totals(self):
        for name, net, omissions in (("standard", -98, 45), ("transfer", -57, 44)):
            d = self.x["diagnostics"][name]
            paired = d["changes"]["numeric_direct"]
            self.assertEqual((paired["n"], paired["presentations"]), (336, 896))
            self.assertAlmostEqual(896 * paired["delta"], net)
            self.assertEqual(d["after"]["addresses"]["sum"]["01"], omissions)
            self.assertEqual(d["before"]["addresses"]["sum"], {"02": 64})
            self.assertEqual(
                d["after"]["programs"]["integrated/marker"]["first_opcode"], {"2": 192}
            )
        profile = self.x["diagnostics"]["standard"]["after"]
        self.assertEqual(
            profile["malformed"], {"integrated": {"declined": 80}, "reduction": {"declined": 26}}
        )
        self.assertEqual(
            self.x["paired"]["records"]["computations"],
            self.x["diagnostics"]["standard"]["changes"]["paired"]["records/required"],
        )

    def test_regenerate_public_review(self):
        self.assertEqual(tables.PAGE.read_text(), tables.markdown(self.x))
        chart = tables.effect_chart(self.x)
        self.assertTrue(ElementTree.fromstring(chart).tag.endswith("svg"))
        self.assertEqual(tables.EFFECTS.read_text(), chart)

    def test_reject_altered_records_even_with_recomputed_outer_hash(self):
        for path in (
            ("next", "loss"),
            ("tensors", "optimizer"),
            ("after", "other_remaining_seconds"),
            ("charges", -1, "decision"),
            ("storage", "temporary"),
            ("transfer", "panel"),
            ("diagnostics", "standard", "after", "conditional", "clean"),
            ("diagnostics", "standard", "after", "malformed", "integrated", "declined"),
            ("diagnostics", "transfer", "after", "addresses", "sum", "01"),
            ("diagnostics", "standard", "changes", "numeric_direct", "n"),
            ("diagnostics", "standard", "after", "programs", "reduction/marker", "section", "n"),
            ("diagnostics", "transfer", "after", "pipeline", "register", "success"),
            ("paired", "display", "sum/both", "before"),
            ("paired", "arithmetic", "autonomous/long", "presentations"),
            ("contrasts", "display", "sum", "both"),
            ("development", "standard", "counts", "total", "joint"),
            ("retention", "safeguards", "distinct_equal"),
        ):
            with self.subTest(path=path):
                body = deepcopy(self.x)
                del body["identity"]
                node = body
                for k in path[:-1]:
                    node = node[k]
                k = path[-1]
                v = node.get(k, 0)
                node[k] = "0" * 64 if isinstance(v, str) else True if v is None else v + 1
                with self.assertRaises(ValueError):
                    review.verify(sign(body))
