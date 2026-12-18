"""Replay the recorded training interval and exercise its public invariants."""

from copy import deepcopy
from unittest import TestCase
from xml.etree import ElementTree

from cahokia.iii.artifacts import sign
from scripts import iii_binding_performance as render, iii_binding_training as train


class BindingTraining(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.x = train.verify(train.development.publication(train.NAME))
        cls.old = train.base.verify(train.development.publication(train.base.NAME))

    def test_first_interval_and_tickets(self):
        x = self.x
        self.assertEqual([a["job"] for a in x["attempts"][:3]], ["qualify", "qualify", "train"])
        self.assertEqual(x["attempts"][1]["next"]["loss"], 3.3443942070007324)
        self.assertEqual(x["attempts"][2]["next"]["loss"], 3.02105712890625)
        first = x["blocks"][0]
        self.assertEqual((first["start"], first["end"]), (40648, 41047))
        self.assertAlmostEqual(first["rate"], 3155.4025207408845)
        self.assertTrue(first["diagnostic"])
        self.assertFalse(first["slow"])
        first_diag = x["diagnostics"][0]
        self.assertEqual(first_diag["end"], first["end"])
        self.assertEqual(sum(d["n"] for d in first_diag["strata"].values()), 264)
        self.assertAlmostEqual(
            sum(render.difference(v) for v in first_diag["strata"].values()),
            first["synchronized_seconds"] - self.old["blocks"][0]["synchronized_seconds"],
        )
        self.assertEqual(x["health"][0]["update"], 41116)
        self.assertEqual(x["targets"], 152215552 + x["counts"]["natural"])
        self.assertEqual(x["counts"]["rows"], x["streams"]["event"]["n"] * 16)

    def test_boundary_costs(self):
        v = render.speed(self.x, self.old)
        self.assertEqual(v, train.development.publication("iii-binding-speed"))
        self.assertEqual(v["complete"]["n"], len(self.x["blocks"]))
        self.assertEqual(v["complete"]["n"], sum(a["n"] for a in v["groups"].values()))
        first = v["intervals"][0]
        self.assertEqual(first["ledgers"], [451, 452, 453])
        self.assertEqual(first["inherited"], 136)
        self.assertEqual(v["groups"]["inherited"]["n"], 1)
        self.assertEqual(v["warm"]["cold_event"], 0)
        self.assertEqual(v["warm"]["cold_text"], 0)
        self.assertEqual(v["warm_first"]["n"] + v["warm_last"]["n"], v["warm"]["n"])
        self.assertEqual(v["complete"]["latest"], self.x["blocks"][-1]["rate"])
        self.assertEqual(v["remaining_at_close"]["binding_seconds_authorized"], 0)
        self.assertEqual(self.x["disposition"], "operator-transition")
        self.assertFalse(self.x["fixed_endpoint_reached"])
        self.assertGreater(v["checkpoint_seconds"], 0)

    def test_rendering(self):
        self.assertEqual(render.markdown(self.x), render.PAGE.read_text())
        figure = render.chart(self.x, self.old)
        self.assertEqual(figure, render.PLOT.read_text())
        self.assertTrue(ElementTree.fromstring(figure).tag.endswith("svg"))

    def test_refuse_inconsistent_public_evidence(self):
        for path, value in [
            (("fixed_endpoint_reached",), True),
            (("lineage",), train.c.LINEAGE),
            (("control",), self.x["checkpoint"]),
            (("attempts", 1, "approval"), self.x["attempts"][0]["approval"]),
            (("attempts", 2, "next", "loss"), 0.0),
            (("attempts", 2, "reserve"), 0),
            (("attempts", 2, "storage", "temporary"), 0),
            (("attempts", 2, "charged"), 60.0),
            (("publications", 4, "chain"), "invalid"),
            (("publications", 4, "parent"), train.pause.FORK),
            (("work",), train.c.ORDER),
            (("slices",), [{"start": 40783, "end": 52783, "work": train.c.ORDER}]),
            (("attempts", 2, "reason"), "slice"),
            (("blocks", 0, "diagnostic"), False),
            (("blocks", 0, "cold_event"), 0),
            (("blocks", 0, "ledgers"), [453]),
            (("blocks", 1, "kind"), "crossing"),
            (("edges", "carried", "n"), 0),
            (("diagnostics",), []),
            (("health", 0, "false_cases"), ["unregistered"]),
            (("counts", "natural"), 0),
            (("timing", "text/1", "warm", "synchronized_seconds"), 1.0),
            (("rank", "event", "upper", "n"), 1),
            (("streams", "event", "n"), 1),
            (("synchronized_rate",), self.x["charged_rate"]),
            (("targets",), 0),
        ]:
            with self.subTest(path=path):
                data = deepcopy(self.x)
                del data["identity"]
                part = data
                for key in path[:-1]:
                    part = part[key]
                part[path[-1]] = value
                with self.assertRaises(ValueError):
                    train.verify(sign(data))
