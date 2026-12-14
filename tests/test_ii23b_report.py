"""Authentic public aggregates and structural checks. No candidate outcome fixtures."""

import json
import runpy
import unittest
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
TOOLS=runpy.run_path(str(ROOT/"scripts/ii23b-report.py"))


class Historical(unittest.TestCase):
    def test_frozen_arithmetic(self):
        rows=TOOLS["historical"]()
        self.assertEqual((rows["sample"],rows["places"]),(96,290))
        self.assertEqual((rows["exact"],rows["magnitude"],rows["sign"],rows["changed"]),(0,0,96,60))
        self.assertEqual(rows["hits"],[25,41])
        self.assertEqual(rows["net_places"],[2,2,13,-2,1])
        self.assertEqual(rows["contrast"],[30,2,8,7,63])
        self.assertEqual(rows["fit"],[[7,8],[0,56]])
        self.assertAlmostEqual(rows["saturation"],.49386533,places=7)
        self.assertEqual((rows["action"],rows["paired"],rows["temporal"]),(1,0,0))

    def test_identity_and_denominator(self):
        data=json.loads((ROOT/"docs/figures/ii23-screen.json").read_text())
        blocks=data["blocks"]
        # Reflexive comparisons have zero paired movement even on nonconstant outcomes.
        def compare(rows):
            return TOOLS["differences"](blocks,rows,lambda b:(b["start"],),lambda b:b["clipped"]>0)
        self.assertEqual(compare(blocks)["interval"],[0,0,0])
        for other in (blocks[::-1],blocks[:-1],blocks[1:]+blocks[:1]):
            with self.assertRaises(ValueError):
                compare(other)
        with self.assertRaises((KeyError,ValueError)):
            TOOLS["plot"](data)

    def test_patterns(self):
        from cahokia.eval.ii23b import features_of
        self.assertEqual(features_of("-10100"),dict(digits=5,internal_zero=True,
                                                     trailing_zero=True,repeated=True))
        self.assertEqual(features_of("0"),dict(digits=1,internal_zero=False,
                                                trailing_zero=False,repeated=False))

    def test_historical_source(self):
        from cahokia.runtime.ii23_screen import policy
        data=json.loads((ROOT/"docs/figures/ii23-screen.json").read_text())
        self.assertEqual(policy(data["policy"]["revision"]), data["policy"])
