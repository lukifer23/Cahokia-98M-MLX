"""Replay the private material summary from aggregate counts and detect changed evidence."""

from copy import deepcopy
import unittest

from cahokia.iii.artifacts import read_json, sign
from scripts.retention import report, figures


class Material(unittest.TestCase):
    def setUp(self):
        self.path = report.FIGURES / (report.NAME + ".json")
        self.row = read_json(self.path)

    def test_material(self):
        data = report.verify(self.row)
        v = data["exposure"]
        self.assertEqual(sum(v["replenished"].values()), 3526)
        self.assertEqual(v["widths"]["supplied"]["6"], 600)
        self.assertEqual(v["widths"]["executed"]["6"], 206)
        self.assertEqual(v["shortcuts"]["newest"], 1162)
        self.assertEqual(sum(v["opcodes"].values()), 6965)
        self.assertEqual(
            v["tables_by_family"]["operation_sign/visible"]["2"], dict(pos=188, neg=188, zero=24)
        )
        self.assertEqual(v["exposure"]["address/1/a/intermediate"], 1008)
        self.assertNotIn("name_role", v["tables_by_family"])

    def test_independent_rejections(self):
        for path in (
            "inputs.corrected.checkpoint",
            "inputs.elementary.review",
            "domains.remaining",
            "exposure.labels.binding.assistant",
            "exposure.temporal.no",
            "exposure.gaps.time",
            "exposure.widths.executed.6",
            "exposure.slots.records/current/other",
            "exposure.associations.frame_op.n",
            "exposure.exposure.op/0/2",
            "exposure.replenished.edit/reserved",
        ):
            with self.subTest(path=path):
                record = deepcopy(self.row)
                record.pop("identity")
                d = record
                *parts, k = path.split(".")
                for part in parts:
                    d = d[part]
                d[k] = d[k] + 1 if isinstance(d[k], int) else "0" * 64
                with self.assertRaises(ValueError):
                    report.verify(sign(record))

    def test_regenerate_figure(self):
        self.assertEqual(figures.material(self.row), self.path.with_suffix(".svg").read_text())
