"""Public chart inputs and publication boundaries for the research draft."""

from html.parser import HTMLParser
from unittest import TestCase

from scripts import iii_paper as paper


class Links(HTMLParser):
    def __init__(self):
        super().__init__()
        self.links = []

    def handle_starttag(self, tag, attrs):
        for k, v in attrs:
            if k in {"href", "src"}:
                self.links.append((tag, v))


class Paper(TestCase):
    def test_reproducible_charts(self):
        html = paper.manuscript()
        self.assertEqual(html, paper.manuscript())
        self.assertGreaterEqual(html.count("<section "), 13)
        self.assertGreaterEqual(html.count("<svg "), 8)
        self.assertEqual(html.count("<section "), html.count("<footer>"))
        self.assertIn("1,472 / 1,472", html)
        self.assertIn("0 / 64", html)
        self.assertIn("49,161", html)
        self.assertIn("8,378", html)
        for name, digest in paper.SOURCES.items():
            self.assertIn(digest[:16], html)
            self.assertIn(name + ".json", html)
        for value in ("/Users/", "file://", "localhost", "<iframe", "<script src", "<img "):
            self.assertNotIn(value, html)
        links = Links()
        links.feed(html)
        self.assertGreater(len(links.links), len(paper.SOURCES))
        for tag, url in links.links:
            self.assertEqual(tag, "a")
            if url != paper.REPO:
                prefix = paper.REPO + "/blob/main/"
                self.assertTrue(url.startswith(prefix))
                path = (paper.ROOT / url.removeprefix(prefix).split("#")[0]).resolve()
                self.assertTrue(path.is_relative_to(paper.ROOT) and path.is_file())

    def test_raw_counts_and_uncertainty(self):
        parent, result, training, end, audit, coverage, models, z = paper.read()
        self.assertEqual(z["publications"][-1]["state"], z["checkpoint"])
        self.assertFalse(z["fixed_endpoint_reached"])
        self.assertEqual(z["control"], training["checkpoint"])
        self.assertEqual(end["source"], result["verified"])
        self.assertEqual([m["update"] for m in models], [40783, 40783, 76369])
        self.assertEqual(sum(v["diagnostic"] for v in z["blocks"]), 11)
        self.assertEqual(sum(v["slow"] for v in z["blocks"]), 0)
        for item in (
            parent["records"]["elementary"]["computations"],
            end["paired"]["records"]["computations"],
        ):
            self.assertEqual(item["n"], 64)
            self.assertEqual(item["presentations"], 128)
            self.assertEqual(sum(item[k] for k in ("gains", "losses", "ties")), 64)
            self.assertLessEqual(item["interval"][0], item["delta"])
            self.assertGreaterEqual(item["interval"][1], item["delta"])
