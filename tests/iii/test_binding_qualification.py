"""Validate the actual post-maintenance ticket and its signed predecessor."""

from copy import deepcopy
from unittest import TestCase

from cahokia.iii.artifacts import sign
from scripts import iii_binding_qualification as q


class BindingQualification(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.record = q.development.publication(q.NAME)

    def test_both_legs(self):
        d = q.verify(self.record)
        self.assertEqual(d["update"] - d["attempt"]["start"], 43)
        self.assertEqual(d["cursor"]["text_steps"] * 4096, 152449024)
        self.assertEqual(d["streams"]["event"]["labels"]["termination"], 112)
        self.assertEqual(d["restored"]["next"]["work"], d["first"]["work"])
        self.assertEqual(d["restored"]["next"]["loss"], 3.3443942070007324)
        self.assertEqual(d["first"]["loss"], 3.3446598052978516)

    def test_refuse_rewritten_qualification(self):
        for path, value, reason in [
            (("restored", "next", "loss"), 3.3446598052978516, "resume"),
            (("restored", "tensors", "optimizer"), self.record["tensors"]["optimizer"], "resume"),
            (("first", "work"), self.record["next"]["work"], "resume"),
            (("cursor", "text_steps"), 37220, "resume"),
            (("attempt", "charged"), 80, "charge"),
            (("publications", 2, "parent"), self.record["checkpoint"], "publication"),
            (("exposure", "rows"), 111, "delivery"),
            (("streams", "event", "components", "bridge", "nonzero"), 0, "delivery"),
        ]:
            with self.subTest(path=path):
                obj = deepcopy(self.record)
                field = obj
                for key in path[:-1]:
                    field = field[key]
                field[path[-1]] = value
                del obj["identity"]
                with self.assertRaisesRegex(ValueError, reason):
                    q.verify(sign(obj))
