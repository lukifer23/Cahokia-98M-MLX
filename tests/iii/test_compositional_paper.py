"""Check manuscript inputs, pair counts, published links and data-dependent illustrations."""

from copy import deepcopy
from unittest import TestCase
from xml.etree import ElementTree
import re

from scripts import iii_compositional_paper as paper
from scripts import iii_compositional_report as report
from tests.iii.test_paper import Links


class Manuscript(TestCase):
    def test_deterministic_pages_and_figures(self):
        html = paper.manuscript()
        self.assertEqual(paper.manuscript(), html)
        self.assertEqual(html.count("<section "), 18)
        self.assertEqual(html.count("<footer>"), 18)
        self.assertEqual(html.count("<h1>"), 1)
        self.assertIn("Interim evidence through row 478", html)
        illustrations = re.findall(r"<svg .*?</svg>", html, re.DOTALL)
        self.assertEqual(len(illustrations), 13)
        for figure in illustrations:
            image = ElementTree.fromstring(figure)
            self.assertTrue(image.get("aria-label"))
            self.assertTrue(image.get("viewBox"))
        for key in ("users/", "file://", "safetensors", "<img ", "<iframe ", ".jsonl"):
            self.assertNotIn(key, html.lower())

    def test_navigation_and_external_sources(self):
        html = paper.manuscript()
        reader = Links()
        reader.feed(html)
        index = set()
        sources = set()
        for tag, url in reader.links:
            self.assertEqual(tag, "a")
            if url.startswith("#"):
                self.assertEqual(html.count(f'id="{url[1:]}"'), 1)
                index.add(url)
            elif url.startswith("https://arxiv.org/abs/"):
                sources.add(url.rsplit("/", 1)[-1])
            else:
                base = paper.layout.REPO + "/blob/main/"
                self.assertTrue(url.startswith(base), url)
                path = (paper.layout.ROOT / url.removeprefix(base).split("#")[0]).resolve()
                self.assertTrue(path.is_relative_to(paper.layout.ROOT) and path.is_file(), url)
        self.assertEqual(index, {f"#page-{i}" for i in range(2, 19)})
        self.assertEqual(sources, {"1711.00350", "1912.09713", "1807.03819", "1611.01989"})

    def test_matched_requests_and_loss_of_power(self):
        pairs, stops = paper.observations()
        html = paper.screen_page(pairs)
        doc = (report.FIGURES.parent / "iii/COMPOSITIONAL_TRAINING.md").read_text()
        for old, new in pairs:
            counts = []
            for task, metric, total in (("direct", "clean", 18), ("required", "joint", 23)):
                a, b, gained, lost, ties, n = paper.changes(new, task)
                self.assertEqual((a, b, n), (old[metric], new[metric], total))
                self.assertEqual(gained + lost + ties, total)
                counts.extend((gained, lost, ties))
            row = [f"{old['update']:,}", f"{new['update']:,}", *map(str, counts)]
            self.assertIn("| " + " | ".join(row) + " |", doc)
            for name, r in (("III.2", old), ("III.3", new)):
                values = (
                    f"{name} · {r['update']:,}",
                    r["clean"],
                    r["false"],
                    r["calls"],
                    r["joint"],
                    r["exact"],
                    f"{r['pooled']:.4f}",
                    f"{r['python']:.4f}",
                )
                self.assertIn("<tr>" + "".join(f"<td>{k}</td>" for k in values) + "</tr>", html)
        self.assertEqual(paper.switching_chart(pairs[-1][1]).count("<rect "), 18)
        bad = deepcopy(pairs[-1][1])
        bad["paired"]["direct/time"]["gains"] -= 1
        with self.assertRaises(ValueError):
            paper.switching_chart(bad)
        self.assertIn(f"{stops[478]['seconds']:.1f} s", paper.power_stop_page(stops))
        changed = deepcopy(stops)
        changed[478]["abandoned"]["positions"] = 405
        with self.assertRaises(ValueError):
            paper.power_stop_page(changed)

    def test_objective_denominators_and_covered_work(self):
        a = report.public("recovery")["data"]
        early = a["interim"]["early"]
        page = paper.learning_page()
        for k in ("opcode", "left", "right", "routing", "direct", "returned", "termination"):
            one, two = [v[k] for v in early["candidate"][:2]]
            prev, later = [v[k]["mean"] for v in early["previous"][:2]]
            vals = (
                f"{one['n']:,}",
                f"{two['n']:,}",
                f"{one['mean']:.5f}",
                f"{two['mean']:.5f}",
                f"{two['mean'] / one['mean'] - 1:+.1%}",
                f"{later / prev - 1:+.1%}",
            )
            self.assertIn("".join(f"<td>{v}</td>" for v in vals), page)
        original = early["candidate"][-1]["natural"]
        adjustment = a["actual"]["natural"]["nll"] - a["original"]["natural"]["nll"]
        self.assertIn(f"{(original['nll'] + adjustment) / original['n']:.5f}", page)
        d = report.public("material")["data"]
        with self.assertRaises(ValueError):
            paper.opening(dict(d, steps=d["steps"] + 1), *paper.observations())
