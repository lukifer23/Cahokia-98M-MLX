"""Check the published II tables using only public data and the standard library."""

import csv
import json
import math
import random
import statistics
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

    def test_refinement_windows(self):
        root = Path(__file__).resolve().parents[1] / "docs" / "figures"
        check = json.loads((root / "ii-qualification-71502.json").read_text())
        trial = check["migration"]
        self.assertEqual(trial["before"]["unchanged"], trial["after"]["unchanged"])
        self.assertEqual(trial["after"]["steps"], [71502]*3)
        self.assertEqual(check["parameters"], 97536768)
        paths = list(root.glob("ii-windows-*.json"))
        self.assertTrue(paths)
        for path in paths:
            info = json.loads(path.read_text())
            mixed, *refined = info["segments"]
            self.assertEqual(mixed["saves"][-1]["digest"], trial["original"])
            previous, spent = mixed, 0.
            for row in refined:
                self.assertEqual(row["from_update"], previous["through"])
                self.assertEqual(row["verified"], previous["saves"][-1]["digest"])
                self.assertEqual(row["text_cursor"], previous["text_cursor"] + previous["text"]["targets"])
                self.assertEqual(row["event_cursor"], previous["event_cursor"] + previous["events"]["updates"]*16)
                self.assertEqual(row["selected_batches"], 0)
                self.assertEqual(row["commit"], check["commit"])
                self.assertEqual(row["parent"], trial["parent"])
                self.assertEqual(row["saves"][-1]["update"], row["through"])
                self.assertEqual(row["evaluations"][-1]["kind"], "after")
                self.assertAlmostEqual(row["text"]["targets"]/row["seconds"], row["charged_targets_s"])
                profile = row["profile"]
                self.assertAlmostEqual(profile["first"]["update_seconds"] +
                                       sum(p["update_seconds"] for p in profile["by_depth"].values()),
                                       row["seconds_synchronized"])
                previous = row
                spent += row["seconds"]
            self.assertAlmostEqual(info["refinement_seconds"], spent)
            self.assertEqual(info["through"], previous["through"])

    def test_periodic_accounting(self):
        root = Path(__file__).resolve().parents[1] / "docs" / "figures"
        data = json.loads((root / "ii-periodic.json").read_text())
        streams = data["dynamics"]["streams"]
        for stream in streams.values():
            blocks = stream["windows"]
            self.assertEqual(sum(b["n"] for b in blocks), stream["total"]["updates"])
            self.assertEqual(sum(b["clipped"] for b in blocks), stream["total"]["clipped"])
            self.assertAlmostEqual(sum(b["n"]*b["loss"] for b in blocks) / stream["total"]["updates"],
                                   stream["total"]["mean_step_loss"])
        for k in ("updates", "targets", "program_fields"):
            self.assertEqual(streams["events"]["total"][k],
                             sum(streams[g]["total"][k] for g in ("writer", "canonical")))
        for entry in data["evaluations"]:
            self.assertEqual(entry["families"]["arithmetic"]["required"], sum(data["arithmetic_support"].values()))
            self.assertEqual(entry["text_targets"] // 4096 + entry["fresh_examples"] // 16 + 17, entry["update"])
            self.assertEqual(entry["language"]["documents"], 72)
            for field, n in entry["development"].items():
                self.assertEqual(n, sum(r[field] for r in entry["families"].values()))
            support = entry["language"]
            self.assertAlmostEqual(entry["bits_per_original_byte"],
                                   support["loss_nats"]/math.log(2)/support["utf8_bytes"])
        text, events = streams["text"]["total"], streams["events"]["total"]
        self.assertEqual(text["targets"], 4096*text["updates"])
        self.assertEqual(data["through"], text["updates"]+events["updates"]+17)
        self.assertLessEqual(data["evaluations"][-1]["text_targets"], text["targets"])
        self.assertLessEqual(data["evaluations"][-1]["fresh_examples"], events["updates"]*16)
        saves = {s["update"]: s["digest"] for s in data["saves"]}
        for path in root.glob("ii-weights-*.json"):
            record = json.loads(path.read_text())
            for weight in (record["reference"], *record["rolling"]):
                if weight["update"] <= data["through"]:
                    self.assertEqual(saves[weight["update"]], weight["state_digest"])
                if weight["update"] == data["through"]:
                    self.assertEqual(weight["next_source_cursor"], text["targets"])
                    self.assertEqual(weight["next_event_cursor"], events["updates"]*16)

    def test_program_support_and_exposure(self):
        path = Path(__file__).resolve().parents[1] / "docs/figures/ii-periodic.json"
        history = json.loads(path.read_text())
        audit = history.get("continuation_support", history["program_support"])
        events = history["dynamics"]["streams"]["events"]["total"]
        opening = [r for r in self.rows if r["stream"] == "mastery"]
        self.assertEqual(audit["distinct_indices"], (events["updates"] + 1) * 16)
        self.assertEqual(audit["supervised_fields"], events["program_fields"] +
                         sum(int(r["program_fields"]) for r in opening))
        self.assertEqual(audit["assistant_targets"], events["targets"] +
                         sum(int(r["useful_targets"]) for r in opening))
        audit = history["program_support"]
        self.assertEqual(audit["verified_program_indices"] * 2, audit["distinct_indices"])
        self.assertEqual(audit["last_new_program_update"], 248)
        self.assertEqual(audit["distinct_programs"], 16)
        for k, counts in audit["original"].items():
            self.assertEqual(counts["any_family"], 4 if k == "arithmetic" else 0)
        for variants in audit["transfer"].values():
            for label, counts in variants.items():
                self.assertEqual(counts["cases"], 28)
                self.assertEqual(counts["any_family"], 28 if label == "base" else 0)
                self.assertLessEqual(counts["same_family"], counts["any_family"])
                self.assertLessEqual(counts["any_family"], min(counts["all_fields"], counts["op_sequence"]))

    def test_shared_standard_panel(self):
        """Check scoring denominators and reconstruct both runs' mixture NLLs."""
        root = Path(__file__).resolve().parents[1] / "docs/figures"
        weights = {"educational": .7, "encyclopedic": .2, "code": .1}
        observations = json.loads((root / "ii-periodic.json").read_text())["evaluations"]
        support = {}
        for r in observations:
            domains = r["language"]["by_domain"]
            self.assertEqual(set(domains), set(weights))
            for k, d in {**domains, "all": r["language"]}.items():
                denom = d["targets"], d["utf8_bytes"]
                self.assertEqual(support.setdefault(k, denom), denom)
                score = r["bits_per_original_byte"] if k == "all" else r["domains"][k]
                self.assertAlmostEqual(score, d["loss_nats"] / math.log(2) / d["utf8_bytes"])
            self.assertAlmostEqual(r["mixture_nll"], sum(
                w * domains[k]["loss_nats"] / domains[k]["targets"] for k, w in weights.items()))
        with (root / "standard-validation.csv").open(newline="") as stream:
            history = {}
            for r in csv.DictReader(stream):
                x = int(r["applied_targets"])
                if r["evaluation_kind"] != "periodic" or not 100_000_000 <= x <= 229_781_504:
                    continue
                self.assertEqual((r["depth"], r["context"]), ("Standard", "1024"))
                self.assertEqual((int(r["targets"]), int(r["utf8_bytes"])), support[r["domain"]])
                group = history.setdefault(x, {})
                self.assertNotIn(r["domain"], group)
                group[r["domain"]] = r
        self.assertEqual(sum(x <= 150_000_000 for x in history), 9)
        self.assertEqual(sum(x > 150_000_000 for x in history), 14)
        later = [r for r in observations if r["kind"] == "periodic" and 150_000_000 < r["text_targets"] <= 229_781_504]
        self.assertEqual(len(later), 15)
        self.assertAlmostEqual(statistics.mean(r["bits_per_original_byte"] for r in later), 1.450282, places=6)
        self.assertAlmostEqual(statistics.mean(float(r["all"]["bits_per_byte"]) for x, r in history.items()
                                               if x > 150_000_000), 1.437558, places=6)
        for group in history.values():
            self.assertEqual(set(group), set(support))
            # The archived per-domain BPB columns are rounded to nine decimals.
            nll = sum(w * float(group[k]["bits_per_byte"]) * math.log(2) * support[k][1] / support[k][0]
                      for k, w in weights.items())
            self.assertAlmostEqual(nll, float(group["all"]["mixture_nll_nats_per_target"]), delta=2e-9)

    def test_value_and_answer_overlap_through_38545(self):
        source = Path(__file__).resolve().parents[1] / "docs/figures/ii-periodic.json"
        groups = [family for point in json.loads(source.read_text())["evaluations"]
                  if point["kind"] == "periodic" and point["update"] <= 38545
                  for family in point["families"].values() if family["required"]]
        self.assertEqual(len(groups), 28 * 4)
        lower = upper = 0
        for group in groups:
            n, value, exact = group["cases"], group["correct_value"], group["exact"]
            self.assertEqual(group["required"], n)
            self.assertLessEqual(value, group["calls"])
            self.assertLessEqual(exact, group["terminated"])
            lower += max(0, value + exact - n)
            upper += min(value, exact)
        self.assertEqual((lower, upper), (27, 46))
        self.assertEqual(sum(g["correct_value"] for g in groups) - upper, 18)
        self.assertEqual(sum(g["exact"] for g in groups) - upper, 15)

    def test_forward_event_contrast(self):
        source = Path(__file__).resolve().parents[1] / "docs/figures/ii-periodic.json"
        results = json.loads(source.read_text())["dynamics"]["after_events"]
        for key, blocks in (("discovery_through_2285", 97), ("forward_2498_to_3097", 30)):
            r = results[key]["nll"]
            rows = r["placement_contrasts"]
            self.assertEqual(len(rows), blocks)
            for row in rows:
                self.assertGreater(len(row), 1)
                self.assertAlmostEqual(sum(row), 0, places=7)
            self.assertAlmostEqual(statistics.mean(row[0] for row in rows), r["mean_difference"], places=8)
            rng = random.Random(193)
            draws = sorted(sum(rng.choice(row) for row in rows)/blocks for _ in range(2000))
            for i, bound in zip((50, 1950), r["shuffled_95"], strict=True):
                self.assertAlmostEqual(draws[i], bound, places=8)

    def test_call_decisions_include_correct_abstentions(self):
        source = Path(__file__).resolve().parents[1] / "docs/figures/ii-periodic.json"
        for observation in json.loads(source.read_text())["evaluations"]:
            group_total = 0
            for family in observation["families"].values():
                self.assertIn(family["required"], (0, family["cases"]))
                if family["required"]:
                    self.assertEqual(family["false_calls"], 0)
                    group_total += family["calls"]
                else:
                    self.assertEqual(family["false_calls"], family["calls"])
                    group_total += family["cases"] - family["calls"]
                self.assertLessEqual(family["correct_value"], family["execution_ok"])
                self.assertLessEqual(family["execution_ok"], family["calls"])
            events = observation["development"]
            missed = events["required"] - (events["calls"] - events["false_calls"])
            self.assertEqual(group_total, events["cases"] - missed - events["false_calls"])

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
