"""Reconcile resource observations and inode accounting at the published boundary."""

from copy import deepcopy
from unittest import TestCase

from cahokia.iii.artifacts import sign
from scripts import iii_binding_storage as storage, iii_binding_telemetry as telemetry
from scripts import iii_binding_training as train
from scripts.retention.development import publication


class BindingInventory(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.x = train.verify(publication(train.NAME))
        cls.inventory = storage.verify(publication(storage.NAME))
        cls.samples = telemetry.verify(publication(telemetry.NAME), cls.x)

    def test_publication_and_joins(self):
        inv = self.inventory
        closing = inv["publications"]
        pubs = self.x["publications"]
        self.assertEqual(closing["durable"], self.x["update"])
        self.assertEqual(closing["checkpoint"], self.x["checkpoint"])
        self.assertEqual(closing["previous"], pubs[-2]["update"])
        self.assertEqual(closing["latest_publication"], pubs[-1]["identity"])
        self.assertEqual(closing["publications"], len(pubs))
        self.assertEqual(closing["journal"], self.x["chain"])
        self.assertGreaterEqual(inv["tail"], self.x["budget"]["tail"])
        if inv["tail"] == self.x["budget"]["tail"]:
            self.assertEqual(inv["ledger"], self.x["budget"]["digest"])
        self.assertEqual(closing["staging_entries"], 0)
        self.assertGreater(inv["totals"]["repeated_allocation"], inv["shared_tensors"]["origins"])
        self.assertGreaterEqual(
            inv["binding"]["rolling pair"], 2 * inv["shared_tensors"]["origins"]
        )

    def test_observed_status(self):
        sample = train.snapshot.verify(publication(train.snapshot.NAME))
        summary = self.samples["tickets"][str(sample["ledger"])]
        self.assertLessEqual(summary["first"], sample["applied"])
        self.assertGreaterEqual(summary["last"], sample["applied"])
        for item in ("memory", "resources"):
            for k, v in sample[item].items():
                if type(v) is not bool:
                    self.assertLessEqual(summary[k]["minimum"], v)
                    self.assertGreaterEqual(summary[k]["maximum"], v)
        speed = publication("iii-binding-speed")
        self.assertEqual(self.samples["tickets"], speed["observations"])

    def test_reject_inconsistent_inventory(self):
        for path in (
            ("totals", "allocated"),
            ("totals", "inodes"),
            ("large", "bytes_hashed"),
            ("binding", "rolling pair"),
            ("shared_tensors", "origins"),
            ("allocation", "temporary"),
            ("allocation", "physical_floor"),
            ("publications", "serialization_pointer_tracks_publication"),
        ):
            with self.subTest(path=path):
                data = deepcopy(self.inventory)
                del data["identity"]
                data[path[0]][path[1]] = 0
                with self.assertRaises(ValueError):
                    storage.verify(sign(data))

    def test_reject_wrong_ticket_and_impossible_range(self):
        for field in ("on_ac", "first", "last", "peak"):
            with self.subTest(field=field):
                data = deepcopy(self.samples)
                del data["identity"]
                row = data["tickets"]["453"]
                if field == "peak":
                    row[field]["maximum"] = 2**40
                else:
                    row[field] = 0
                with self.assertRaises(ValueError):
                    telemetry.verify(sign(data), self.x)
