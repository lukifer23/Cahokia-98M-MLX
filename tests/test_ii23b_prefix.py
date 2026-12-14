"""Public arithmetic and optional exact reproduction from closed local receipts."""

import json
import os
from pathlib import Path
import runpy
import unittest

ROOT = Path(__file__).resolve().parents[1]
MODULE = runpy.run_path(str(ROOT/"scripts/ii23b-prefix.py"))
TABLE = ROOT/"docs/figures/ii23b-prefix.json"


class PrefixRelease(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.output = MODULE["checked_json"](TABLE,"d2c0f70c013f814d048bb23d1c3d3e3fdd73b4eb7d938140a2982827cead4f74")
        cls.release = json.loads(MODULE["TABLE"].read_bytes())
        MODULE["REPORT"]["check_release"](cls.release)

    def test_stopping_pairs(self):
        self.assertEqual(self.output["release"],MODULE["REPORT"]["RELEASE"])
        self.assertEqual(self.output["registration"],MODULE["REGISTRATION"])
        self.assertEqual(self.output["intervals"]["scenarios"],32)
        for arm,data in self.output["arms"].items():
            teacher = self.release["arms"][arm]["teacher"]
            for condition,groups in data["stopping"].items():
                count = groups["changed"]
                self.assertEqual(groups["identical"]["n"],0)
                self.assertEqual(count["n"],96)
                self.assertEqual(sum(count.values()),2*count["n"])
                for key,field in (("A","left_only"),("B","right_only")):
                    self.assertEqual(count["both"]+count[field],teacher[key][condition]["turn"])
                if condition=="native":
                    self.assertEqual(self.output["intervals"][arm][0],
                                     (count["right_only"]-count["left_only"])/96)
        a,b = (self.output["intervals"][k][0] for k in ("A","B"))
        self.assertEqual(self.output["intervals"]["interaction"][0],b-a)

    def test_denominators_and_generations(self):
        for name,data in self.output["arms"].items():
            arm = self.release["arms"][name]
            primary = arm["primary"]["numerical"]["primary"]
            free = data["generated"]
            self.assertEqual(free["canonical"],primary["integer"])
            self.assertEqual(free["cache_positions"],primary["cache"]["n"])
            self.assertEqual(free["cache_flips"],primary["cache"]["disagreements"])
            self.assertEqual(free["cache_affected_exact"],0)
            for key in ("n","exact","length","long"):
                self.assertEqual(sum(group[key] for group in free["steps"].values()),primary[key])
            for key,summary in data["continuation"].items():
                teacher = arm["teacher"][key]
                self.assertEqual(summary["first_suffix"]["n"],teacher["native"]["suffix_n"])
                self.assertEqual(summary["subsequent"],teacher["native"]["next_n"])
                for side,field in (("native","left_only"),("swapped","right_only")):
                    x = summary["suffix_swap"]
                    self.assertEqual(x[field]+x["both"],teacher[side]["suffix"])
                    self.assertEqual(summary[side+"_hits"],teacher[side]["next_hits"])
            digit = data["continuation"]["B"]
            self.assertEqual(digit["free_exact"],primary["exact"])
            self.assertEqual(digit["swapped_foil_exact"],primary["swapped_exact"])
            for fields in (("positive","negative"),MODULE["PRIMARY"],
                           ("2_digits","3_digits","4_digits","5_digits")):
                for k in ("n","turn","suffix","first"):
                    self.assertEqual(sum(data["digits"][f][k] for f in fields),
                                     arm["teacher"]["B"]["native"][k])

    def test_substituted_input_rejected(self):
        with self.assertRaises(ValueError):
            MODULE["checked_json"](TABLE,self.release["receipts"]["B-review"])

    @unittest.skipUnless(os.environ.get("CAHOKIA_PREFIX_RECEIPTS")=="1",
                         "explicit local receipt check only")
    def test_receipts_and_order(self):
        reproduced = MODULE["analyze"]()
        self.assertEqual(json.dumps(reproduced,sort_keys=True,allow_nan=False,indent=2)+"\n",
                         TABLE.read_text())
        rows,_ = MODULE["reviews"](self.release)
        result = rows["B"]
        result["original"]["numbers"].reverse()
        with self.assertRaisesRegex(ValueError,"panel order"):
            list(MODULE["paired_rows"](result,self.release["arms"]["B"]))
        result["original"]["numbers"].reverse()
        result["decisions"].reverse()
        with self.assertRaisesRegex(ValueError,"answer paths"):
            list(MODULE["paired_rows"](result,self.release["arms"]["B"]))
