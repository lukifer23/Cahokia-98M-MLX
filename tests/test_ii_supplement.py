"""Check deterministic, separate diagnostics against the real integer executor and public receipts."""

import contextlib
import io
import json
import runpy
import unittest
from collections import Counter
from pathlib import Path

from cahokia.data.ii_places import START, cases_at
from cahokia.compute.decimal import DecimalEngine
from cahokia.compute.integers import strict_literals
from cahokia.eval import ii_support, ii_supplement

ROOT = Path(__file__).resolve().parents[1]


class Supplement(unittest.TestCase):
    def test_selection_protocol(self):
        parse = runpy.run_path(str(ROOT/"scripts/ii-review.py"))["parse_args"]
        request = "--depth 2 --language --events 32 --execution --supplement"
        for pin in ("ii-pre-refinement", "ii-2h"):
            args = parse(["--pin", pin]+request.split())
            self.assertTrue(args.supplement)
        for bad in ("--supplement", request, "--pin broad-24h "+request, "--pin ii-2h "+request.replace("2 ", "1 ")):
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                parse(bad.split())

    def test_matched_actions(self):
        engine = DecimalEngine()
        counts, ids = Counter(), set()
        for (_, _, clock), (direct, compute) in ii_support.action_pairs():
            self.assertEqual(direct.text.rsplit(" ", 1)[0], compute.text.rsplit(" ", 1)[0])
            self.assertEqual(direct.clock, compute.clock)
            self.assertEqual(direct.answer.startswith("-"), compute.answer.startswith("-"))
            self.assertFalse(direct.program)
            for c in (direct, compute):
                ids.add((c.text, c.clock))
                self.assertEqual(len(c.answer.lstrip("-")), 2)
                counts[clock, c.text.split()[-1], bool(c.program)] += 1
            xs = strict_literals(direct.text)
            self.assertEqual(xs, strict_literals(compute.text))
            self.assertEqual(xs[compute.program[0][1]], int(direct.answer))
            self.assertEqual(engine.run(compute.program, xs).value, int(compute.answer))
        self.assertEqual(len(ids), 256)
        self.assertEqual(set(counts.values()), {16})
        self.assertEqual(len(list(ii_supplement.generation_cases(ii_support.action_pairs()))), 2336)

    def test_applied_prefix(self):
        engine = DecimalEngine()
        executions = []
        for i in range(64):
            for c in cases_at(START+16*i):
                if c.program:
                    xs = strict_literals(c.text)
                    out = engine.run(c.program, xs)
                    self.assertEqual(str(out.value), c.answer)
                    executions.append((c, xs, out))
        info = ii_support.describe(executions)
        saved = json.loads((ROOT/"docs/figures/ii-windows-72772.json").read_text())
        self.assertEqual(info["calls"], sum(r["calls"] for r in saved["segments"][1:]))
        self.assertEqual(info["positions"][4], {1: 12, 2: 3, 3: 3, 4: 3, 5: 3, 6: 9})
        self.assertEqual(info["occupied"][4], 33)
        self.assertEqual(info["odd"][4], 18)
        self.assertEqual(list(ii_support.column_events(-99, -1)), ["carry_1", "carry_2"])
        self.assertEqual(list(ii_support.column_events(-1, 100)), ["borrow_1", "borrow_2"])
        self.assertEqual(list(ii_support.column_events(19, -8)), [])


def table(label):
    return json.loads((ROOT/f"docs/figures/ii-{label}-76804.json").read_text())


class ReleasedEvidence(unittest.TestCase):
    def test_consumed_and_authenticated(self):
        audit = table("assessment")
        data = table("verified-places")
        segments = table("windows")["segments"][1:]
        state = table("weights")["rolling"][-1]
        self.assertEqual(segments[-1]["window"], "c")
        self.assertEqual(segments[-1]["saves"][-1]["digest"], state["state_digest"])
        self.assertEqual(state["state_digest"], audit["after"]["state"])
        self.assertEqual(audit["exposure"]["panel_sha256"], ii_supplement.PANEL)
        self.assertEqual(audit["exposure"]["history_sha256"], ii_supplement.HISTORY)
        self.assertEqual(ii_supplement.HISTORY, data["sha256"])
        self.assertEqual(state["next_event_cursor"], START+16*data["batches"])
        for k, key in (("targets", "targets"), ("program_fields", "fields")):
            self.assertEqual(sum(s["events"][k] for s in segments), data[k])
            self.assertEqual(audit["exposure"][key], data[k])
        distribution = audit["exposure"]["consumed"]
        self.assertEqual(distribution["calls"], sum(s["calls"] for s in segments))
        for j, counts in enumerate(distribution["positions"]):
            self.assertEqual(distribution["occupied"][j], sum(counts.values()))
            self.assertEqual(distribution["odd"][j], sum(v for k, v in counts.items() if int(k) % 2))

    def test_decisions_and_joint_outcomes(self):
        audit = table("assessment")
        for index, label in enumerate(("before", "after")):
            observation = audit["observations"][index]
            groups = observation["groups"]
            self.assertEqual(observation["execution_profile"]["depth"], 2)
            self.assertEqual(audit[label]["checkpoint"], table("places")[label]["checkpoint"])
            self.assertEqual(audit[label]["state"], table("pair-71502")[label]["state"])
            decisions, = [m["decisions"] for m in table("primary")[index]["measurements"]
                          if "decisions" in m and m["decisions"]["depth"] == 2]
            self.assertEqual(groups["original"]["true_calls"], decisions["required"]["calls"])
            self.assertEqual(groups["original"]["false_calls"], decisions["unnecessary"]["calls"])
            for group in groups.values():
                self.assertEqual(group["exact"], sum(group["exact_routes"].values()))
                self.assertEqual(group["joint"], group["exact_routes"].get("joint", 0))
                self.assertLessEqual(group["joint"], min(group["correct"], group["terminated"]))
                self.assertEqual(group["true_calls"] + group["false_calls"], group["called"])
                self.assertLessEqual(group["correct"], min(group["true_calls"], group["ok"]))
            pair = Counter(observation["paired_actions"])
            self.assertEqual(pair["both"] + pair["correct"], groups["actions/compute"]["called"])
            self.assertEqual(pair["both"] + pair["reversed"], groups["actions/read"]["called"])
            self.assertEqual(sum(pair[k] for k in ("both", "neither", "correct", "reversed")), 128)
            wording = Counter(observation["paired_addition"])
            self.assertEqual(wording["pairs"], 64)
            self.assertEqual(wording["pairs"], sum(wording[k] for k in (
                "original_only", "paraphrase_only", "both_called", "neither")))
            self.assertLessEqual(wording["common_roots"], min(8, wording["both_called"]))
            self.assertEqual(groups["crossed/add"]["called"],
                             wording["original_only"]+wording["paraphrase_only"]+2*wording["both_called"])
            crossed, = [m["crossed"] for m in table("controls")[index]["measurements"] if "crossed" in m]
            for variant, label in enumerate(("original", "paraphrase")):
                cells = [v for key, v in crossed["cells"].items()
                         if key.startswith("add/") and int(key.split("/")[2]) == variant]
                self.assertEqual(sum(c["called"] for c in cells), wording["both_called"]+wording[label+"_only"])
                self.assertLessEqual(wording[label+"_correct"], sum(c["correct_program_value"] for c in cells))
        for segment in table("windows")["segments"][2:4]:
            row = segment["evaluations"][-1]
            for key, family in row["families"].items():
                self.assertEqual(family["calls"], 0 if key == "clock" else family["cases"])
                self.assertEqual(min(family["exact"], family["correct_value"]), 0)

    def test_independent_supplied_readout_agrees(self):
        from cahokia.eval.ii_place_pair import MAGNITUDE

        for i, row in enumerate(table("assessment")["observations"]):
            reads = row["readout"]
            control, = [m["places"] for m in table("controls")[i]["measurements"] if "places" in m]
            for key, record in control["outcomes"].items():
                aux = reads["places/"+key.replace("intervention", "swap")]
                for name in ("n", "exact", "integer", "terminated", "matched_digits", "digits", "sign_errors",
                             "margin", "nll"):
                    self.assertEqual(record[name], aux[name])
            primary = table("places")["magnitude"][i]
            rows = [reads[f"contrast/{name}/natural"] for name in MAGNITUDE]
            for field in ("n", "exact", "integer", "terminated", "matched_digits", "digits", "sign_errors"):
                self.assertEqual(sum(r[field] for r in rows), primary[field])
            self.assertEqual(sum(r["margin"] for r in rows) / primary["n"], primary["mean_margin"])
