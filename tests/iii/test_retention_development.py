"""Replay counts and gates against the released observations. No MLX or private home."""

from copy import deepcopy
from unittest import TestCase

from cahokia.iii.artifacts import sign
from scripts.retention import development as dev, review_tables, progress, report
from scripts.retention.custody import CONTROL, CORRECTION, ASSESSMENT, REVIEW


class StandardRecord(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.release = dev.publication(dev.NAME)

    def test_endpoint_source_and_conditions(self):
        d = dev.verify(self.release)
        current = d["standard"]
        frames = dev.references()
        previous = frames["elementary"]
        self.assertEqual((previous["checkpoint"], previous["identity"]), (CONTROL, ASSESSMENT))
        base = frames["corrected"]
        self.assertEqual((base["checkpoint"], base["identity"]), (CORRECTION, REVIEW))
        self.assertEqual(current["update"], previous["update"])
        self.assertNotIn(current["checkpoint"], {r["checkpoint"] for r in frames.values()})
        self.assertEqual(current["roots"], 768)
        self.assertEqual(current["language"]["pooled"]["groups"], 168)
        self.assertEqual(current["language"]["python"]["groups"], 24)
        for key, count in dict(
            required=1408,
            direct=1216,
            marker=1408,
            verified=1472,
            swapped=64,
            missing=64,
            opposite=57,
        ).items():
            self.assertEqual(current["conditions"][key]["n"], count)
        self.assertEqual(len(current["official"]["criteria"]), 10)
        self.assertEqual(len(d["longitudinal"]["criteria"]), 14)
        self.assertEqual(len(d["decision"]["checks"]), 13)
        self.assertEqual(
            d["next"]["work"], "5276b53819f9352c0835885f61fbb47f9f513b6877ab30c548e53e3259eb67b1"
        )
        sealed = dev.publication(report.NAME)
        trajectory = dev.publication(progress.NAME)
        for key in ("work", "natural"):
            self.assertEqual(d["exposure"][key], sealed[key])
            self.assertEqual(d["exposure"][key], trajectory[key])
        self.assertEqual(d["records"]["elementary"]["computations"]["n"], 64)
        first, second = d["layout"]["first"], d["layout"]["second"]
        self.assertEqual((first["sum_joint"], second["sum_joint"]), (0, 32))
        self.assertEqual((first["sum_stale"], second["sum_stale"]), (32, 0))
        self.assertEqual(first["sum_first_and_update"] + second["sum_first_and_update"], 64)
        self.assertEqual(d["records"]["elementary"]["both"]["before"], 0)
        self.assertEqual(d["records"]["corrected"]["both"]["before"], 25)
        self.assertEqual(d["records"]["elementary"]["latest_both"]["before"], 48)

    def test_inconsistent_signed_reports(self):
        for path in (
            ("receipt", "endpoint"),
            ("next", "work"),
            ("exposure", "chain"),
            ("exposure", "applied"),
            ("layout", "first", "sum_joint"),
            ("records", "elementary", "both", "before"),
            ("records", "corrected", "computations", "n"),
            ("paired", "elementary", "rates", "direct/clean", "presentations"),
            ("focus_delta", "corrected", "base3", "gains"),
            ("longitudinal", "criteria", "actions"),
            ("decision", "checks", "records"),
        ):
            with self.subTest(field=path):
                obj = deepcopy(self.release)
                obj.pop("identity")
                sub = obj
                for k in path[:-1]:
                    sub = sub[k]
                value = sub[path[-1]]
                sub[path[-1]] = (
                    not value
                    if type(value) is bool
                    else "1" * 64 if isinstance(value, str) else value + 1
                )
                with self.assertRaises(ValueError):
                    dev.verify(sign(obj))

    def test_figures_and_all_six_arms(self):
        self.assertEqual(set(review_tables.ORDER), set(self.release["paired"]) | {"candidate"})
        for file, content in review_tables.render(self.release).items():
            self.assertEqual(content, file.read_text(), file.name)
