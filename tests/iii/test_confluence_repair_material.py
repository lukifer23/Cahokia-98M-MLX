"""Verify training-only aggregate counts and original initialization on a public checkout."""

import unittest
from copy import deepcopy
from cahokia.iii.artifacts import read_json
from scripts.confluence_analysis import report, repair_material as rm


class Accepted(unittest.TestCase):
    def setUp(self):
        self.data = read_json(report.FIGURES / "iii-confluence-repair-material.json")
        self.base = read_json(report.FIGURES / "iii-confluence-matched.json")

    def test_complete(self):
        rm.verify(self.data, self.base)
        names = self.data["distribution"]["tables"]["name_role"]
        self.assertEqual(len(names), 83)
        self.assertTrue(all(k.isdecimal() for k in names))
        self.assertFalse(
            {"work", "blocked", "forbidden", "observations"} & set(self.data)
        )
        self.assertEqual(
            self.data["distribution"]["associations"]["operation_sign/visible"]["bits"],
            0,
        )
        self.assertEqual(self.data["qualified"]["repair"]["applied"], 25239)
        self.assertEqual(
            self.data["qualified"]["original"]["tensors"],
            self.data["qualified"]["repair"]["tensors"],
        )

    def test_corruption(self):
        for keys in (
            ("training", "calls"),
            ("visible", "joint", "2/1/0/neg/4"),
            ("visible", "cells", "3/2/pos/6"),
            ("distribution", "tables", "clock_route", "0", "direct"),
            ("distribution", "cells", "routes/visible", "required"),
            ("identifiers", "action/direct", "pieces", "1"),
            ("qualified", "repair", "charged_rate"),
            (
                "qualified",
                "repair",
                "gradients",
                "event",
                "components",
                "selector",
                "nonzero",
            ),
        ):
            x = deepcopy(self.data)
            row = x
            for k in keys[:-1]:
                row = row[k]
            row[keys[-1]] += 1
            with self.assertRaises(ValueError):
                rm.verify(x, self.base)
        q = self.data["qualified"]["repair"]
        q["tensors"]["model"] = "0" * 64
        with self.assertRaises(ValueError):
            rm.verify(self.data, self.base)

    def test_paired_health(self):
        from scripts.confluence_analysis import repair_health

        x = read_json(report.FIGURES / "iii-confluence-repair-health.json")
        repair_health.verify(x)
        self.assertEqual(
            repair_health.figure(x),
            (report.FIGURES / "iii-confluence-repair-health.svg").read_text(),
        )
        with self.assertRaises(ValueError):
            repair_health.figure(dict(x, observations=x["observations"][:1]))
        with self.assertRaises(ValueError):
            repair_health.verify(dict(x, documents="0" * 64))
        with self.assertRaises(ValueError):
            repair_health.verify(dict(x, observations=x["observations"] * 2))
        x["observations"][0]["sample"]["counts"]["joint"] = 23
        with self.assertRaises(ValueError):
            repair_health.verify(x)
        with self.assertRaises(ValueError):
            repair_health.figure(x)
