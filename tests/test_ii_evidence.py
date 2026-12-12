"""Check the published II tables using only public data and the standard library."""

import csv
import json
import math
import unittest
from pathlib import Path


class PublishedReviewTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        root = Path(__file__).resolve().parents[1] / "docs" / "figures"
        cls.receipts = json.loads((root / "ii-opening.json").read_text())
        with (root / "ii-opening.csv").open(newline="") as stream:
            cls.rows = list(csv.DictReader(stream))

    def test_restart_and_exposure(self):
        self.assertEqual([int(x["update"]) for x in self.rows], list(range(1, self.receipts["through"] + 1)))
        digests = {r["update"]: r["digest"] for r in self.receipts["saves"]}
        for segment in self.receipts["segments"][1:]:
            index = segment["from_update"]
            self.assertEqual(segment["verified"], digests[index])
            prior = self.rows[:index]
            self.assertEqual(segment["text_cursor"],
                             sum(int(r["useful_targets"]) for r in prior if r["stream"] == "text"))
            self.assertEqual(segment["event_cursor"], 16 * sum(r["stream"] == "events" for r in prior))
        for review in self.receipts["reviews"]:
            self.assertEqual(review["state"], digests[review["update"]])
            self.assertEqual(review["targets"], sum(int(r["useful_targets"]) for r in self.rows[:review["update"]]))
            self.assertEqual(review["unchanged_verified"], review["outcome"] == "completed")

    def test_pooled_metrics_and_event_denominators(self):
        observed = set()
        for review in self.receipts["reviews"]:
            for row in review["measurements"]:
                if "language" in row:
                    observed.add(("language", row["depth"]))
                    for label in ("language", "subset"):
                        pooled = row[label]
                        domains = pooled["by_domain"].values()
                        for key in ("documents", "targets", "utf8_bytes", "loss_nats"):
                            self.assertAlmostEqual(pooled[key], sum(d[key] for d in domains))
                        loss = pooled["loss_nats"]
                        self.assertAlmostEqual(pooled["bits_per_original_byte"], loss / math.log(2) / pooled["utf8_bytes"])
                        self.assertAlmostEqual(pooled["perplexity"], math.exp(loss / pooled["targets"]))
                    domains = row["language"]["by_domain"]
                    weights = {"educational": .7, "encyclopedic": .2, "code": .1}
                    self.assertAlmostEqual(row["mixture_nll"], sum(
                        weights[k] * d["loss_nats"] / d["targets"] for k, d in domains.items()))
                if "events" in row:
                    observed.add(("events", row["depth"]))
                    events = row["events"]
                    for key, value in events["all"].items():
                        self.assertAlmostEqual(value, sum(d[key] for k, d in events.items() if k != "all"))
                    for d in events.values():
                        self.assertLessEqual(d["exact"], d["terminated"])
                        self.assertLessEqual(d["terminated"], d["cases"])
                        self.assertLessEqual(d["correct_value"], d["execution_ok"])
                        self.assertLessEqual(d["execution_ok"], d["calls"])
                        self.assertLessEqual(d["calls"] - d["false_calls"], d["required"])
        self.assertEqual(observed, {(k, d) for k in ("language", "events") for d in (1, 2, 3)})
