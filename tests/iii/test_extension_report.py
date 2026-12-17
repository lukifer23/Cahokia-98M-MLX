"""Public replay of the elementary extension. Never imports the training worker."""

from copy import deepcopy
from unittest import TestCase
from xml.etree import ElementTree

from cahokia.iii.artifacts import sign
from scripts import iii_extension_report as training
from scripts import iii_extension_training as render


class ExtensionEvidence(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.x = training.verify(training.dev.publication(training.NAME))

    def test_real_resume_and_inherited_partial_interval(self):
        x = self.x
        a = x["attempts"][0]
        self.assertEqual(a["ledger"], 446)
        self.assertEqual(a["durable"], 40783)
        self.assertEqual(a["next"]["loss"], 3.8006043434143066)
        self.assertEqual(a["next"]["schedule"], ["text", 11283, 3])
        self.assertEqual(
            x["publications"][0]["state"],
            "f86760a62f8a8892980de590705ed36fac8c9f16d7b8167c63440e65d75eb347",
        )
        first = x["blocks"][0]
        self.assertEqual((first["start"], first["end"]), (40648, 41047))
        self.assertEqual((first["text"]["n"], first["event"]["n"]), (237, 27))
        self.assertEqual(x["health"][0]["update"], 41132)
        self.assertEqual(
            x["health"][0]["review"],
            "edb526e1bd9d1c713f2940dbdafaef09d232acad8bbba39fb12c74338379c52f",
        )
        if x["update"] == training.END:
            self.assertEqual(x["counts"]["natural"], 131182592)
            self.assertEqual(x["counts"]["rows"], 56944)
            self.assertEqual(x["targets"], 283398144)
            self.assertEqual(
                x["work"], "c4c70c62282ba8475bdaaf5dd645eb412baec4760017660c929915e4eda9c8cb"
            )
            self.assertGreater(x["charged"], 0)

    def test_unnecessary_calls_are_reported_on_the_right_controls(self):
        checks = {item["update"]: item for item in self.x["health"]}
        self.assertEqual(checks[52328]["false_cases"], ["integrated/missing"])
        self.assertEqual(checks[55503]["false_cases"], [])
        self.assertEqual(checks[57091]["false_cases"], ["binding/revision", "integrated/missing"])
        for cases in ([], ["binding/revision"], ["time/missing", "time/missing"], ["unrecognized"]):
            with self.subTest(cases=cases):
                copy = deepcopy(self.x)
                del copy["identity"]
                check = next(v for v in copy["health"] if v["update"] == 52328)
                check["false_cases"] = cases
                with self.assertRaises(ValueError):
                    training.verify(sign(copy))

    def test_first_token_margin_and_forced_calls(self):
        checks = {item["update"]: item["routing"] for item in self.x["health"]}
        self.assertEqual(checks[69782]["binding"]["calls"], 4)
        self.assertEqual(checks[69782]["required"]["calls"], 23)
        self.assertEqual(checks[69782]["other_direct"]["calls"], 1)
        self.assertGreater(checks[69782]["binding"]["margin"], 19)
        self.assertLess(checks[68196]["binding"]["margin"], -18)

    def test_regenerate_page_and_plot(self):
        self.assertEqual(render.markdown(self.x), render.PAGE.read_text())
        svg = render.chart(self.x)
        self.assertEqual(svg, render.PLOT.read_text())
        self.assertTrue(ElementTree.fromstring(svg).tag.endswith("svg"))

    def test_invalid_provenance_and_cost(self):
        for path in (
            ("window",),
            ("origin",),
            ("deadline",),
            ("active_limit",),
            ("attempts", 0, "schedule"),
            ("attempts", 0, "next", "loss"),
            ("attempts", 0, "storage", "temporary"),
            ("attempts", 0, "seconds"),
            ("publications", 0, "parent"),
            ("checkpoint",),
            ("chain",),
            ("charged_rate",),
            ("cursor", "event_steps"),
            ("counts", "natural"),
            ("counts", "routing"),
            ("streams", "text", "labels", "natural"),
            ("streams", "event", "clipped"),
            ("rank", "event", "upper", "n"),
            ("rank", "text", "rest", "loss"),
            ("blocks", 0, "text", "n"),
            ("blocks", 0, "rate"),
            ("health", 0, "routing", "binding", "calls"),
            ("health", 0, "routing", "other_direct", "probability"),
            ("health", 0, "routing", "required", "n"),
            ("health", 0, "clock", "n"),
            ("health", 0, "clock", "transition"),
        ):
            with self.subTest(path=path):
                body = deepcopy(self.x)
                del body["identity"]
                dst = body
                for key in path[:-1]:
                    dst = dst[key]
                k = path[-1]
                v = dst[k]
                dst[k] = "0" * 64 if isinstance(v, str) else 1 if v is None else v + 1
                with self.assertRaises(ValueError):
                    training.verify(sign(body))
