"""Public replay needs no campaign home, weights or accelerator."""

import json
import unittest
from xml.etree import ElementTree

from scripts.iii_confluence_figure import EARLY, PAUSE, health


class Figure(unittest.TestCase):
    def test_frozen_health(self):
        sample = json.loads(PAUSE.read_text())
        svg = health(sample)
        self.assertEqual(svg, EARLY.read_text())
        self.assertEqual(ElementTree.fromstring(svg).attrib["role"], "img")
        sample["health"][0]["candidate"]["update"] += 1
        with self.assertRaises(ValueError):
            health(sample)
