"""Authentic public aggregates and structural checks. No candidate outcome fixtures."""

import json
import math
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


class MatchedRelease(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.table=ROOT/"docs/figures/ii23b-aggregate.json"
        cls.release=json.loads(cls.table.read_bytes())

    def test_paired_decision(self):
        d=self.release
        paired=d["paired"]
        a,b=(d["arms"][key] for key in ("A","B"))
        self.assertEqual(d["revision"],"dcf616f9c5edcec7edacbaa8d10f17e6f861a99d")
        self.assertEqual(d["mode"],"matched")
        for arm in (a,b):
            numbers=arm["primary"]["numerical"]
            primary=numbers["primary"]
            for field in ("exact","n","place_n","place_hits","sign","length"):
                self.assertEqual(primary[field],sum(numbers[k][field] for k in TOOLS["panel"].PRIMARY))
            self.assertEqual(sum(p["right"] for p in primary["places"]),primary["place_hits"])
            self.assertEqual(sum(p["n"] for p in primary["places"]),290)
            self.assertEqual([arm["fit"][str(i)]["n"] for i in range(1,6)],[48]*5)
            self.assertEqual((arm["held"]["n"],arm["held"]["exact"]),(64,0))
            self.assertTrue(all(arm["gates"]["retention"].values()))
            self.assertFalse(arm["reader"] or arm["integrated"])
        for field,score in (
            ("primary",lambda x:x["primary"]["numerical"]["primary"]["exact"]),
            ("multidigit_fit",lambda x:sum(v["exact"] for k,v in x["fit"].items() if k!="1")),
            ("held",lambda x:x["held"]["exact"])
        ):
            self.assertEqual(score(b)-score(a),paired[field]["corrections"]-paired[field]["regressions"])
        self.assertEqual(paired["primary"]["interval"],paired["passive"]["exact"])
        self.assertTrue(paired["rendering_advantage"])
        self.assertFalse(any(paired[k] for k in ("improved_fit","transfer_supported","integration_study_candidate")))

    def test_exposure_and_charges(self):
        d=self.release
        charges=d["charges"]
        self.assertEqual(set(charges),set(TOOLS["plan"].schedule("matched")))
        self.assertAlmostEqual(math.fsum(charges.values()),d["seconds"])
        self.assertLessEqual(d["seconds"],1800)
        for key,arm in d["arms"].items():
            timing=arm["timing"]
            self.assertEqual(arm["endpoint"]["step"],512)
            self.assertEqual(sum(b["examples"] for b in timing["blocks"]),8192)
            self.assertEqual(sum(b["targets"] for b in timing["blocks"]),d["support"]["counts"]["labels"][key])
            self.assertAlmostEqual(timing["charged"],charges[key+"-proof"]+charges[key+"-continue"])
            self.assertLessEqual(timing["charged"],240)
            self.assertLessEqual(charges[key+"-qualify"]+charges[key+"-review"],600)

    def test_figure_and_missing_arm(self):
        rendered=TOOLS["plot"](self.release)+"\n"
        self.assertEqual(rendered,self.table.with_suffix(".svg").read_text())
        with self.assertRaises(ValueError):
            TOOLS["plot"](dict(self.release,arms={"A":self.release["arms"]["A"]}))

    def test_closed_release_binding(self):
        d=self.release
        arms=d["arms"]
        for bad in (dict(d,arms={"A":arms["B"],"B":arms["A"]}),
                    {k:v for k,v in d.items() if k!="paired"},
                    dict(d,revision=d["revision"][:-1]),
                    dict(d,report=d["historical"])):
            for action in ("plot","review"):
                with self.subTest(action=action,keys=tuple(bad)), self.assertRaisesRegex(
                        ValueError,"unrecognized II.3b release"):
                    TOOLS[action](bad)

    def test_post_hoc_review(self):
        result=TOOLS["review"](self.release)
        self.assertEqual(result["discordant_roots"],4)
        self.assertEqual(result["sign_test_two_sided"],.125)
        self.assertEqual(result["unresolved_after_k"],[1242,2888,2893,1708,548,0])
        for key,counts in result["pooled_shares"].items():
            self.assertAlmostEqual(sum(counts.values()),1)
            n=self.release["arms"][key]["timing"]["labels"]
            self.assertAlmostEqual(counts["turn"]*n,8192)
            self.assertAlmostEqual(counts["minus"]*n,4038)
            cache=result["primary_cache"][key]
            self.assertEqual((cache["n"],cache["disagreements"]),(314,1))
            self.assertLess(cache["maximum"],.05)

    def test_length_accounting(self):
        counts=self.release["support"]["counts"]
        with self.assertRaisesRegex(ValueError,"token histogram"):
            TOOLS["label_mix"](dict(counts,A_tokens=counts["B_tokens"]))
        with self.assertRaisesRegex(ValueError,"digit exposure"):
            TOOLS["label_mix"](dict(counts,places=counts["B_tokens"]))
