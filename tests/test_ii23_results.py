"""Check the published denominators, accounting and figure without any private artifacts."""

import json
import runpy
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
FIGURES = ROOT/"docs"/"figures"


class PublishedScreen(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = json.loads((FIGURES/"ii23-screen.json").read_bytes())

    def test_recovery_and_exposure(self):
        d = self.data
        self.assertTrue(d["restore_match"])
        self.assertEqual([d[k]["step"] for k in ("proof", "covering", "final")], [1, 2, 512])
        self.assertEqual(d["depth_counts"], {"1": 128, "2": 256, "3": 128})
        self.assertEqual([b["start"] for b in d["blocks"]], list(range(1, 512, 32)))
        for key in ("targets", "examples", "clipped"):
            self.assertEqual(sum(b[key] for b in d["blocks"]), d["steps"][key])
        self.assertEqual(d["steps"]["targets"], d["support"]["counts"]["tokens"])
        self.assertEqual(d["steps"]["examples"], d["support"]["rows"])
        self.assertEqual(d["policy"]["pair_digest"], d["support"]["sha256"])
        self.assertLess(d["timing"]["charged"], d["policy"]["training_seconds"])

    def test_nested_denominators(self):
        d = self.data
        for arm in ("before", "after"):
            m = d[arm]["numerical"]["primary"]
            sizes = d["supplement"][arm]["by_digits_and_tokens"].values()
            self.assertEqual(sum(x["n"] for x in sizes), 96)
            self.assertEqual(sum(x["place_n"] for x in sizes), 290)
            self.assertEqual(sum(x["hits"] for x in sizes), m["place_hits"])
            self.assertEqual(sum(x["exact"] for x in sizes), m["exact"])
            self.assertLessEqual(m["follow_roots"], m["correct_roots"])
            self.assertLessEqual(m["correct_roots"], m["exact"])
            self.assertLessEqual(m["correct_roots"], d["paired"]["scenarios"])
        self.assertEqual(d["documents"]["documents"]["before"], d["documents"]["documents"]["after"])
        self.assertEqual(d["supplement"]["actions"]["successful_roots"], 1)
        self.assertEqual(d["supplement"]["actions"]["complete"], 0)
        self.assertFalse(d["reader_pass"])
        self.assertFalse(d["integrated_pass"])

    def test_figure(self):
        make = runpy.run_path(str(ROOT/"scripts"/"ii23-figure.py"))["render"]
        figure = make(self.data)
        ET.fromstring(figure)
        self.assertEqual(figure, (FIGURES/"ii23-screen.svg").read_text())
