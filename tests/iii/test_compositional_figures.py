"""Check published charts and their tabular denominators against authenticated aggregates."""

from unittest import TestCase
from xml.etree import ElementTree

from scripts import iii_compositional_figures as figures
from scripts import iii_compositional_report as report, iii_paper


class Figures(TestCase):
    def test_public_reproduction(self):
        for name, source in figures.figures().items():
            stored = report.FIGURES / f"iii-compositional-{name}.svg"
            self.assertEqual(source + "\n", stored.read_text())
            svg = ElementTree.fromstring(source)
            self.assertEqual(svg.attrib["role"], "img")
            self.assertEqual(svg.find("{*}title").text, svg.attrib["aria-label"])
            for node in svg.iter():
                self.assertIn(
                    node.tag.split("}")[-1],
                    (
                        "svg",
                        "title",
                        "desc",
                        "text",
                        "rect",
                        "circle",
                        "line",
                        "path",
                        "g",
                        "polyline",
                        "polygon",
                    ),
                )
                self.assertFalse(any(k.endswith("href") for k in node.attrib))

    def test_routing_and_length_counts(self):
        d = report.public("material")["data"]
        old = iii_paper.load("iii-deliberation-preparation")
        text = (report.FIGURES.parent / "iii/COMPOSITIONAL_DATA.md").read_text()
        for name, k in (
            ("Presentations", "rows"),
            ("Routing decisions", "routing"),
            ("Required calls", "calls"),
            ("Supervised assistant tokens", "assistant"),
            ("Supervised program fields", "fields"),
            ("Numerical reader positions", "places"),
        ):
            self.assertIn(f"| {name} | {old['counts'][k]:,} | {d['counts'][k]:,} |", text)
        self.assertIn(
            "| Required programs | "
            + " | ".join(f"{d['audit']['coverage']['writes'][str(k)]:,}" for k in range(1, 9))
            + " |",
            text,
        )
        t = d["audit"]["tables"]
        self.assertEqual(
            t["routing/keyword"]["correct"], d["audit"]["coverage"]["word_rule"]["correct"]
        )
        self.assertEqual(t["routing/give_only"]["correct"], d["counts"]["calls"])
        for k in (
            "routing/keyword",
            "routing/literal_count",
            "routing/first_word",
            "reduction/setting",
        ):
            self.assertIn(f"{t[k]['accuracy']:.2%}", text)
        groups = d["corpus"]["intervals"]["matched"]
        self.assertEqual(sum(v["targets"] for v in groups.values()), d["added_targets"])
        for key, v in groups.items():
            name = "Mathematics" if key == "math" else key.capitalize()
            self.assertIn(
                f"| {name} | {v['targets']:,} | {v['targets'] / d['added_targets']:.0%} |", text
            )

    def test_measured_commitment_layout(self):
        contents = figures.figures()["inference"]
        svg = ElementTree.fromstring(contents)
        paths = report.public("origin")["data"]["fork"]["engineering"]["paths"]
        slots = [v for v in svg.findall("{*}text") if v.text and v.text.startswith("Pass ")]
        self.assertEqual(len(slots), 6)
        self.assertEqual(
            [v.text for v in slots if v.attrib["fill"] == figures.WHITE],
            [f"Pass {paths[str(i)]['commit']}" for i in (1, 2, 3)],
        )
        self.assertIn(
            "iii-compositional-inference.svg",
            (report.FIGURES.parent / "architecture.md").read_text(),
        )
