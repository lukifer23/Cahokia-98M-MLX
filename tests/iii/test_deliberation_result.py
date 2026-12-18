"""Replay the closed release and reject altered measurements, even if rehashed."""

from collections import Counter, defaultdict
from copy import deepcopy
from unittest import TestCase

from cahokia.iii.artifacts import read_json
from scripts import (
    iii_deliberation_report as report,
    iii_deliberation_result as result,
    iii_deliberation_resources as resources,
    iii_deliberation_panel as independent,
    iii_deliberation_diagnostics as diagnostics,
)
from scripts.deliberation import release, spec
from tests.iii.test_deliberation_training import change


class DeliberationResult(TestCase):
    @classmethod
    def setUpClass(cls):
        with report.replay():
            cls.r = report.public("result")
            cls.t = report.public("training")
            cls.native = report.public("review")
            cls.base = report.public("baseline")
            cls.storage = resources.check_final_storage(
                read_json(report.FIGURES / "iii-deliberation-result-storage.json"), cls.t, cls.r
            )
        cls.d = cls.r["diagnostics"]
        cls.p = cls.r["research"]
        cls.reg = cls.p["registered"]

    def test_ledger_cost_and_restore(self):
        with report.replay():
            cost = result.money(self.r, self.t, self.native)
        log = self.r["ledger"]
        items = log["items"]
        self.assertEqual([t["ledger"]["id"] for t in items], list(range(454, 466)))
        self.assertEqual(len(set(t["approval"] for t in items)), len(items))
        self.assertAlmostEqual(sum(t["ledger"]["seconds"] for t in items), cost["active"])
        self.assertAlmostEqual(cost["active"] + cost["remaining"], spec.ACTIVE)
        self.assertAlmostEqual(
            cost["elapsed"] + cost["elapsed_left"], spec.DEADLINE - spec.RECEIVED
        )
        self.assertEqual([a["job"] for a in log["post"]], list(release.POST))
        for x in log["post"]:
            report.verify_restore(x, self.t["proof"])
            self.assertEqual((x["from_update"], x["to_update"], x["durable"]), (76369,) * 3)
            self.assertEqual(x["chain"], self.t["proof"]["continuity"])
            self.assertTrue(x["resources"]["on_ac"])
            self.assertFalse(x["resources"]["thermal_warning"])
            self.assertLessEqual(x["memory"]["peak"], 11 * 2**30)
        self.assertEqual(self.storage["tail"], log["after"]["tail"])
        self.assertEqual(self.storage["current"]["checkpoint"], self.r["checkpoint"])
        self.assertEqual(self.storage["current"]["previous"], 75349)
        self.assertEqual(self.storage["current"]["staging_entries"], 0)
        self.assertEqual(
            self.storage["usage"]["project_allocated_bytes"], self.storage["totals"]["allocated"]
        )
        for path, value in (
            (("ledger",), self.t["attempts"][-1]["after"]),
            (("current", "staging_entries"), 1),
            (("current", "pinned"), False),
            (("current", "checkpoint"), self.t["origin"]),
        ):
            with self.subTest(path=path), self.assertRaises(ValueError):
                resources.check_final_storage(change(self.storage, path, value), self.t, self.r)

    def test_adjudication(self):
        actual = self.r["decision"]
        verdict = actual["outcome"]
        self.assertTrue(self.r["complete"])
        self.assertEqual(result.decision(actual, self.base, self.native, self.d), verdict["passed"])
        self.assertEqual(self.r["eligible"], verdict["passed"] and self.reg["passed"])
        self.assertEqual(len(verdict["preserved"]), 12)
        self.assertEqual(len(verdict["recovery"]), 6)
        self.assertEqual(len(verdict["primary"]), 2)
        self.assertFalse(any(verdict["recovery"].values()))
        self.assertFalse(any(verdict["primary"].values()))
        self.assertFalse(self.r["eligible"])
        self.assertFalse(self.reg["trained_timing_isolated"])
        bad = deepcopy(actual)
        bad["outcome"]["passed"] = True
        with self.assertRaises(ValueError):
            result.decision(bad, self.base, self.native, self.d)

    def test_record_tables_use_clean_answers_and_display_intersections(self):
        from scripts import iii_paper as paper
        from scripts.iii_deliberation_review import clean_numeric

        display = (
            paper.load("iii-retention-result")["followup"]["candidate"]["summary"]["display"],
            self.base["display_and_clock"]["display"],
            paper.load("iii-extension-result")["contrasts"]["display"],
            self.native["display_and_clock"]["display"],
        )

        def panels(split):
            previous = self.base["panels"][split]
            return [previous[k] for k in ("parent", "transition", "control")] + [
                self.native["panels"][split]["candidate"]
            ]

        cases = panels("standard")
        data = [
            [clean_numeric(p) for p in cases],
            [p["families"]["records"]["joint"] for p in cases],
            [p["counts"]["false"] for p in cases],
            [p["counts"]["false"] for p in panels("transfer")],
            [p["sum"]["both"] for p in display],
            [p["difference"]["both"] for p in display],
        ]
        article = (paper.ROOT / "docs/iii/DELIBERATION_RESULTS.md").read_text()
        table = article.split("| Recovery requirement |", 1)[1].split("\n\n", 1)[0]
        rows = table.splitlines()[2:]
        self.assertEqual(len(rows), 6)
        for row, values in zip(rows, data, strict=True):
            self.assertEqual([int(x.strip(" *")) for x in row.split("|")[2:6]], values)
        self.assertNotEqual(cases[-1]["numeric"]["exact"], data[0][-1])
        self.assertNotEqual(display[1]["sum"]["original"], data[4][1])

    def test_published_independent_tables(self):
        article = (report.FIGURES.parent / "iii/DELIBERATION_RESULTS.md").read_text()

        def numbers(header, first=1):
            table = article.split("| " + header + " |", 1)[1].split("\n\n", 1)[0]
            return [
                [int(s.strip(" *").replace(",", "")) for s in line.strip("|").split("|")[first:]]
                for line in table.splitlines()[2:]
            ]

        outcomes = (
            "state/direct",
            "state/required",
            "routing/direct",
            "routing/required",
            "threshold/direct",
            "elapsed/direct",
            "chain/required",
        )
        self.assertEqual(
            numbers("Autonomous task"),
            [
                [
                    self.p["matched"][k][f]
                    for f in ("n", "before", "after", "gains", "losses", "ties")
                ]
                for k in outcomes
            ],
        )
        counts = self.reg["summary"]["candidate"]["challenges"]["counts"]
        self.assertEqual(
            numbers("List length", 0),
            [
                [size]
                + [counts[f"chain/{size}/{f}"] for f in ("sum", "minimum", "maximum", "adjusted")]
                + [counts[f"chain/{size}"]]
                for size in (3, 4, 6, 8)
            ],
        )
        audits = [self.p[k]["audit"]["all/autonomous"] for k in ("control", "candidate")]
        self.assertEqual(
            numbers("Across 1,408 calculations"),
            [
                [
                    m[key]
                    for key in (
                        "registered",
                        "removed",
                        "all/reference",
                        "all/structural",
                        "strict",
                    )
                ]
                for m in audits
            ],
        )
        inventories = [
            read_json(report.FIGURES / f"iii-{name}-storage.json")["totals"]
            for name in ("binding", "deliberation-training", "deliberation-result")
        ]
        self.assertEqual(
            numbers("Campaign inventory"),
            [[453, 459, 465]]
            + [[entry[key] for entry in inventories] for key in ("allocated", "inodes", "links")],
        )

    def test_offset_columns_match_the_recorded_direction(self):
        from scripts.iii_deliberation_panel import OFFSETS

        self.assertEqual(OFFSETS, ("far_below", "below", "equal", "above", "far_above", "missing"))
        article = (report.FIGURES.parent / "iii/DELIBERATION_RESULTS.md").read_text()
        table = article.split("| Correct at each offset /128 |", 1)[1].split("\n\n", 1)[0]
        rows = [[s.strip() for s in line.strip("|").split("|")] for line in table.splitlines()]
        self.assertEqual(
            rows[0][1:],
            [
                "Far below",
                "One below",
                "Equal",
                "One above",
                "Far above",
                "Missing",
                "Complete sets",
            ],
        )
        expected = []
        for family, label in (("threshold", "Written number"), ("elapsed", "Elapsed time")):
            for arm, model in (("control", "III.1"), ("candidate", "III.2")):
                groups = self.p[arm]["boundary"]["groups"][f"{family}/all"]
                self.assertEqual(groups["n"], 128)
                values = []
                for offset in OFFSETS:
                    if family == "threshold" and offset == "missing":
                        values.append("—")
                        continue
                    counts = self.p[arm]["confusions"][f"{family}/{offset}"]
                    self.assertEqual(sum(counts.values()), 128)
                    self.assertEqual(groups[offset], counts.get("clean", 0))
                    values.append(str(groups[offset]))
                expected.append([f"{label}, {model}", *values, str(groups["complete"])])
        self.assertEqual(rows[2:], expected)

    def test_linked_design_indices(self):
        """Count the actual slots once. Retries change values, never the template indices."""
        from scripts.deliberation.curriculum import plan

        members = defaultdict(dict)
        for slots in plan().values():
            for slot in slots:
                if slot.legacy or slot.carried or slot.part:
                    continue
                bucket = members[slot.family]
                self.assertNotIn(slot.world, bucket)
                bucket[slot.world] = slot.parameter
        for group in members.values():
            self.assertEqual(sorted(group), list(range(len(group))))
        counts = report.public("preparation")["cells"]
        for family, label in (
            ("route", "0.0"),
            ("records", "0.original"),
            ("integrated", "0.0"),
            ("time", "0.0.0"),
            ("conditional", "0.0.0"),
        ):
            self.assertEqual(counts[family][label], len(members[family]))
        self.assertEqual(Counter(w % 6 for w in members["records"] if w % 3 == 0), {0: 38, 3: 38})
        terms = [(w % 6 < 3, w // 3 % 6, w % 2, w % 6) for w in members["route"]]
        self.assertEqual(Counter(a for a, *_ in terms), {True: 339, False: 337})
        self.assertEqual({(a, t % 2) for a, t, _, _ in terms}, {(True, 0), (False, 1)})
        self.assertEqual(
            Counter((order, op) for small, _, order, op in terms if small),
            {(0, 0): 113, (1, 1): 113, (0, 2): 113},
        )
        self.assertEqual(
            Counter((w % 4, w % 2) for w in members["time"]),
            {(0, 0): 25, (1, 1): 24, (2, 0): 24, (3, 1): 24},
        )
        self.assertEqual(
            Counter(w % 4 for w in members["conditional"]), dict.fromkeys(range(4), 34)
        )
        self.assertEqual(Counter(members["reduction"].values()), {3: 123, 4: 82, 6: 71, 8: 64})
        self.assertEqual(counts["reduction"]["7"], 512)
        self.assertNotIn("8", counts["reduction"])

    def test_matched_research(self):
        for mode in ("autonomous", "marker"):
            m = self.reg["paired"][mode]
            independent.paired(m, self.p["histograms"][mode])
            self.assertEqual(m["cells"], 192)
            self.assertEqual(m["gains"] + m["losses"] + m["ties"], 192)
            self.assertEqual(m["root_gains"] + m["root_losses"] + m["root_ties"], 32)
            self.assertEqual(m["draws"], 2000)
        for name, measurement in self.reg["summary"].items():
            cells = measurement["cells"]
            q = self.p[name]
            self.assertEqual(cells["all/direct"]["n"], 3264)
            self.assertEqual(cells["all/required"]["n"], 1408)
            self.assertEqual(q["seconds"]["all"]["n"], 4672)
            self.assertEqual(q["chain"]["all"]["n"], 512)
            self.assertEqual(q["verified"]["all"]["n"], 1408)
            for f in ("all", "chain", "state", "routing"):
                m = cells[f + "/marker"]
                self.assertEqual(m["strict"], m.get("structural", 0) + m.get("reference", 0))
                self.assertEqual(m["strict"], q["flow"][f]["marker"])
                a = cells[f + "/required"]
                self.assertLessEqual(a["strict"], min(a["called"], a["exact"], a["computed"]))
                self.assertLessEqual(a["strict"], a.get("structural", 0) + a.get("reference", 0))
                self.assertLessEqual(a["strict"] + q["flow"][f]["nominal_disproved"], a["n"])
            self.assertEqual(q["state"]["marker"]["all"]["n"], 768)
            for length in (3, 4, 6, 8):
                v = q["chain"]["size/" + str(length)]
                self.assertEqual(v["shorter"] + v["longer"] + v["correct_length"], 128)
                self.assertLessEqual(v["proven"], v["all_reach_last"])
                self.assertLessEqual(v["all_reach_last"], v["all_literals_mentioned"])

    def test_direct_answers_and_thresholds(self):
        for arm in ("control", "candidate"):
            a = self.p[arm]
            for f, n in (("state", 1536), ("threshold", 640), ("elapsed", 960)):
                counts = a["confusions"][f]
                self.assertEqual(sum(counts.values()), n)
                self.assertEqual(
                    counts.get("clean", 0),
                    self.reg["summary"][arm]["cells"][f + "/direct"]["strict"],
                )
            for f in ("threshold", "elapsed"):
                g = a["boundary"]["groups"][f + "/all"]
                self.assertEqual(g["n"], 128)
                self.assertLessEqual(g["complete"], g["crossed"])
                self.assertLessEqual(g["crossed"], g["changed"])
                self.assertEqual(
                    g["complete"],
                    self.p["matched"][f + "/groups"]["before" if arm == "control" else "after"],
                )
            self.assertEqual(a["boundary"]["flips"]["utc_pairs"], 384)
            self.assertEqual(len(a["routing"]), 8)
            self.assertTrue(all(g["n"] == 32 for g in a["routing"].values()))

    def test_frozen_comparisons(self):
        for kind in ("extra_before", "extra_after", "same_depth"):
            p = self.p["sensitivity"][kind]["pairs"]
            self.assertEqual(p["all/marker"]["n"], 1408)
            self.assertEqual(p["all/verified"]["n"], 1408)
            self.assertEqual(p["state/marker"]["n"], 768)
            for part in ("raw", "blend", "final"):
                v = p["state/marker"]
                s = part + "/correct/"
                self.assertEqual(v[s + "before"] + v[s + "gains"] - v[s + "losses"], v[s + "after"])
            if kind == "same_depth":
                self.assertEqual(p["all/autonomous"]["n"], 1408)
                self.assertEqual(p["all/autonomous"]["route_changes"], 0)
            else:
                self.assertNotIn("all/autonomous", p)
            if kind == "extra_after":
                self.assertEqual(p["all/marker"]["changed_tape"], 0)
        self.assertEqual(
            self.p["sensitivity"]["same_depth"]["pairs"]["state/marker"]["final/correct/after"],
            self.p["candidate"]["state"]["marker"]["all"]["final/correct"],
        )

    def test_matched_diagnostics(self):
        for arm, n in (("control", 79968063), ("candidate", 82051792)):
            a = self.d["models"][arm]
            self.assertEqual(self.p["observed"][arm], a["checkpoint"])
            self.assertEqual(a["roles"]["equal"]["marker"]["counts"]["n"], 128)
            self.assertEqual(a["paths"]["all"]["n"], 1408)
            self.assertEqual(a["paths"]["reduction"]["n"], 256)
            for ncase in ("all", "reduction", "records", "integrated"):
                v = a["paths"][ncase]
                self.assertLessEqual(v["autonomous_faithful_wrong"], v["autonomous_wrong"])
                self.assertLessEqual(v["autonomous_wrong"], v["wrong"])
            for depth in ("1", "2", "3"):
                self.assertEqual(a["depth"]["measured"]["all/" + depth]["n"], 288)
                self.assertEqual(a["language"][depth]["domains"]["pooled"]["groups"], 168)
                self.assertEqual(self.d["language"][depth]["pooled"]["n"], 168)
            self.assertEqual(a["language"]["2"]["versus_native"]["pooled"]["ties"], 168)
            obj = self.d["objectives"][arm]
            self.assertEqual(sum(v["parameters"] for v in obj["movement"].values()), n)
            self.assertEqual(set(obj["objectives"]), {"control", "candidate"})
            self.assertEqual(len(obj["updates"]), 6)
            self.assertEqual(
                obj["objectives"]["control"]["text_norm"],
                obj["objectives"]["candidate"]["text_norm"],
            )

    def test_declined_family_has_no_invocation_group(self):
        old, new = (self.d["models"][name] for name in ("control", "candidate"))
        self.assertEqual(old["paths"]["integrated"]["calls"], 0)
        self.assertNotIn("integrated/autonomous", old["programs"])
        self.assertEqual(old["programs"]["integrated/marker"]["counts"]["called"], 0)
        self.assertEqual(new["programs"]["integrated/autonomous"]["counts"]["n"], 159)
        altered = deepcopy(self.d)
        del altered["models"]["candidate"]["programs"]["integrated/autonomous"]
        with self.assertRaisesRegex(ValueError, "missing invoked program group"):
            diagnostics.verify(altered, self.r["checkpoint"])
        altered = deepcopy(self.d)
        altered["models"]["control"]["programs"]["integrated/marker"]["counts"]["called"] = 1
        with self.assertRaisesRegex(ValueError, "wrong autonomous count"):
            diagnostics.verify(altered, self.r["checkpoint"])

    def test_wrong_source_or_reused_receipt(self):
        with report.replay():
            for path, value in (
                (("ledger", "items", 1, "approval"), self.r["ledger"]["items"][0]["approval"]),
                (("ledger", "post", -1, "after"), self.t["attempts"][-1]["after"]),
                (("ledger", "post", 1, "restore"), self.r["ledger"]["post"][0]["restore"]),
                (("ledger", "after", "tail"), 459),
                (("research", "observed", "candidate"), self.p["observed"]["control"]),
                (
                    ("diagnostics", "models", "control", "review"),
                    self.d["models"]["candidate"]["review"],
                ),
                (("eligible",), True),
            ):
                with self.subTest(path=path), self.assertRaises(ValueError):
                    result.verify(change(self.r, path, value))

    def test_independent_recounts(self):
        for path, value in (
            (("matched", "threshold/groups", "n"), 127),
            (("registered", "paired", "marker", "draws"), 1),
            (("registered", "checks", "gain"), not self.reg["checks"]["gain"]),
            (("sensitivity", "extra_after", "pairs", "all/marker", "changed_tape"), 1),
            (("candidate", "state", "marker", "all", "final/correct"), 769),
            (("candidate", "toggles", "binary/direct", "new_calls"), 33),
            (("control", "chain", "8/adjust", "n"), 31),
            (("candidate", "chain", "all", "writes/7"), 513),
            (("candidate", "state", "marker", "difference", "first_op/3"), 385),
            (("candidate", "boundary", "groups", "elapsed/all", "solved_strict"), 2),
            (("candidate", "boundary", "flips", "utc_pairs"), 383),
            (("sensitivity", "same_depth", "address_effects", "kept", "before"), 769),
            (("control", "chain", "all", "n"), 513),
            (("candidate", "confusions", "state", "clean"), 1537),
        ):
            altered = change(self.r, ("research", *path), value)["research"]
            with self.subTest(path=path), self.assertRaises(ValueError):
                independent.verify(altered)
        for path, value in (
            (("models", "control", "paths", "all", "n"), 1407),
            (("models", "candidate", "paths", "reduction", "autonomous_wrong"), 257),
            (("models", "candidate", "display", "attribution", "sum/original", "n"), 63),
            (("objectives", "candidate", "batches"), self.t["origin"]),
        ):
            altered = change(self.r, ("diagnostics", *path), value)["diagnostics"]
            with self.subTest(path=path), self.assertRaises(ValueError):
                diagnostics.verify(altered, self.r["checkpoint"])
