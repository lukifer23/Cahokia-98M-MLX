"""Replay the published release costs and source bindings without private data."""

from copy import deepcopy
import unittest

from cahokia.iii.artifacts import read_json, sign
from scripts.confluence_analysis import ledger


class Window(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = read_json(ledger.FILE)

    def test_release(self):
        ledger.verify(self.data)
        rows = self.data["charges"]
        self.assertEqual(
            rows[3]["revision"], "8efc9fdf03e0f5bd7c7e2b383d7e779910162ede"
        )
        self.assertEqual(rows[3]["job"], "resume")
        self.assertEqual(rows[3]["revision"], rows[4]["revision"])
        self.assertAlmostEqual(sum(x["seconds"] for x in rows[:3]), 1414.991, places=3)
        self.assertEqual(rows[9]["job"], "public-test")
        self.assertNotIn("decision", rows[9])
        self.assertEqual(len(self.data["sources"][rows[3]["revision"]]["files"]), 130)

    def test_reject(self):
        plans = self.data["charges"]
        for path, v in (
            (("window", "start"), self.data["window"]["start"] + 60),
            (("active",), self.data["active"] - plans[9]["seconds"]),
            (("after", "broad_remaining_seconds"), 0),
            (("before", "data_seconds"), 0),
            (("charges", 9, "decision"), "0" * 64),
            (("charges", 3, "decision"), plans[2]["decision"]),
            (("charges", 4, "id"), 408),
            (("charges", 4, "cap"), 3600),
            (("charges", 3, "finish_utc"), None),
            (("charges", 3, "start_utc"), plans[2]["start_utc"]),
            (("charges", 3, "phase"), "iii-qualify"),
            (("charges", 3, "revision"), plans[9]["revision"]),
            (("charges", 2, "seconds"), 0),
            (("charges", 2, "seconds"), plans[2]["seconds"] + 1),
        ):
            x = deepcopy(self.data)
            x.pop("identity")
            dst = x
            for k in path[:-1]:
                dst = dst[k]
            dst[path[-1]] = v
            with self.subTest(field=path), self.assertRaises(ValueError):
                ledger.verify(sign(x))

    def test_paths(self):
        revision = self.data["charges"][0]["revision"]
        for paths in (
            [],
            ["src/../outside"],
            ["tests/model\nHEAD"],
            ["uv.lock", "uv.lock"],
            [".git/config"],
        ):
            with self.subTest(paths=paths), self.assertRaises(ValueError):
                ledger.git_digests(revision, paths)
