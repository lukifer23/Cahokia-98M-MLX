"""Check the recorded allocated space, checkpoint identities and simultaneous reservations."""

from copy import deepcopy
from unittest import TestCase

from scripts import iii_compositional_report as report
from scripts import iii_compositional_storage as space
from scripts.compositional import policy
from tests.iii.test_compositional_report import resign


class Inventory(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.archive = report.public("storage")

    def test_shared_origin_and_real_projection(self):
        new = self.archive["snapshots"]["qualification"]
        actual = new["totals"]
        reserve = new["forecast"]
        self.assertGreater(actual["logical"], policy.receipt()["maximum_allocated"])
        self.assertEqual(actual["rolling_bytes"], 2 * new["shared"]["origin"])
        self.assertEqual(actual["paths"] - actual["inodes"], actual["links"])
        self.assertEqual(new["current"]["summary"]["previous"], 49162)
        self.assertEqual(new["current"]["summary"]["durable"], 49289)
        self.assertFalse(new["current"]["summary"]["pinned"])
        combined = actual["allocated"] + sum(
            reserve[k]
            for k in (
                "active_growth",
                "production",
                "serialization",
                "future_pin",
                "temporary",
                "evidence",
            )
        )
        self.assertGreaterEqual(reserve["reserved_ceiling"], combined)
        self.assertLess(reserve["reserved_ceiling"] - combined, 2**20)
        self.assertLess(reserve["reserved_ceiling"], policy.receipt()["maximum_allocated"])
        self.assertEqual(reserve["temporary"], 2 * 2**30)
        self.assertEqual(reserve["physical_floor"], 15 * 2**30)

    def test_reject_duplicate_allocation_or_generation(self):
        for field in ("paths", "allocated", "rolling_tensors", "rolling_bytes", "links"):
            changed = deepcopy(self.archive)
            changed["snapshots"]["qualification"]["totals"][field] += 1
            with self.assertRaises(ValueError):
                space.checked(resign(changed))
        for key in ("current", "previous"):
            changed = deepcopy(self.archive)
            a = changed["snapshots"]["qualification"][key]["records"]
            a[0] = a[1]
            with self.assertRaises(ValueError):
                space.checked(resign(changed))
        changed = deepcopy(self.archive)
        z = changed["snapshots"]["qualification"]["previous"]["records"][-1]
        z["tensors"]["model"] = policy.MODEL
        with self.assertRaisesRegex(ValueError, "historical generations"):
            space.checked(resign(changed))

    def test_no_unverified_pin_or_missing_reserve(self):
        for k in ("temporary", "production", "physical_floor", "active_growth", "future_pin"):
            changed = deepcopy(self.archive)
            changed["snapshots"]["qualification"]["forecast"][k] = 0
            with self.assertRaises(ValueError):
                space.checked(resign(changed))
        changed = deepcopy(self.archive)
        changed["snapshots"]["qualification"]["current"]["summary"]["pinned"] = True
        with self.assertRaises(ValueError):
            space.checked(resign(changed))

    def test_inventory_table_from_recorded_bytes(self):
        doc = (report.FIGURES.parent / "iii/COMPOSITIONAL_TRAINING.md").read_text()
        z = self.archive["snapshots"]["qualification"]
        for label, k in (
            ("Original production rollback", "production"),
            ("Successor rotation", "active_growth"),
            ("Serialization", "serialization"),
            ("Future pin", "future_pin"),
            ("Evidence", "evidence"),
            ("Temporary work", "temporary"),
            ("Total projected ceiling including current use", "reserved_ceiling"),
        ):
            self.assertIn(f"| {label} | {z['forecast'][k]:,} |", doc)
        for n in (
            z["totals"]["allocated"],
            z["totals"]["logical"],
            z["totals"]["paths"],
            z["totals"]["inodes"],
            z["totals"]["rolling_bytes"],
            z["owners"]["III.3"],
            z["shared"]["origin"],
            z["free"],
            policy.receipt()["maximum_allocated"],
        ):
            self.assertIn(f"{n:,}", doc)
