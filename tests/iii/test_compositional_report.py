"""Public evidence checks. Every counterexample begins from an actual verified aggregate."""

from copy import deepcopy
from unittest import TestCase

from cahokia.iii.artifacts import sign
from scripts import iii_compositional_report as report
from scripts.compositional import policy, release


def resign(v):
    return sign({k: data for k, data in v.items() if k != "identity"})


class Material(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.record = report.public("material")

    def test_matched_and_replenished(self):
        v = self.record
        t = v["accounting"]
        s = v["data"]
        self.assertEqual(t["attempts"][0]["evidence"], release.FAILURE)
        self.assertEqual(t["attempts"][0]["outcome"], "failed")
        self.assertEqual(t["attempts"][1]["prior"], release.FAILED_PREFIX)
        self.assertEqual(v["origin"], policy.ORIGIN)
        self.assertEqual(s["compare_text"], dict(extension=s["natural"], deliberation=s["natural"]))
        self.assertEqual(s["independent"]["autonomous"], 4672)
        self.assertEqual(s["new"]["ordered"], 256)
        self.assertGreater(s["counts"]["replaced/records/reserved"], 0)
        self.assertEqual(s["audit"]["tables"]["focused/keyword"]["accuracy"], 0.5)
        self.assertEqual(s["audit"]["coverage"]["word_rule"]["total"], 38108)

    def test_evaluation_guide_matches_the_seals(self):
        from scripts.compositional import fresh
        from scripts.deliberation import panel

        text = (report.FIGURES.parent / "iii/EVALUATION.md").read_text()
        d = self.record["data"]
        for scope, module, titles, key in (
            (
                "independent",
                panel,
                ("Updated records", "Routing", "Signed thresholds", "Elapsed time", "Lists"),
                "research",
            ),
            (
                "new",
                fresh,
                (
                    "Revised accounts",
                    "Request and inactive label",
                    "Elapsed rates",
                    "Signed journals",
                ),
                "fresh",
            ),
        ):
            seal = d[scope]
            self.assertIn(d[key], text)
            self.assertEqual(seal["space"], module.SPACE)
            for label, (n, variants, calls) in zip(titles, module.COUNTS.values(), strict=True):
                self.assertIn(
                    f"| {label} | {n} | {variants} | {n * (variants - calls):,} | "
                    f"{n * calls:,} | {n * variants:,} |",
                    text,
                )
            total, required = seal["autonomous"], seal["required"]
            self.assertIn(
                f"| Total | {seal['roots']} | Varies | {total - required:,} | "
                f"{required:,} | {total:,} |",
                text,
            )

    def test_reject_relabelled_exposure(self):
        for key in ("bounded/1", "fields", "rows", "routing"):
            v = deepcopy(self.record)
            v["data"]["counts"][key] += 1
            with self.assertRaises(ValueError):
                report.validate_report(resign(v), "material")
        for key in ("order", "natural", "research", "fresh"):
            v = deepcopy(self.record)
            v["data"][key] = v["origin"]
            with self.assertRaises(ValueError):
                report.validate_report(resign(v), "material")

    def test_charge_and_coverage_must_survive(self):
        v = deepcopy(self.record)
        t = v["accounting"]
        t["charged"] -= t["attempts"][0]["seconds"]
        t["remaining"] += t["attempts"][0]["seconds"]
        with self.assertRaises(ValueError):
            report.validate_report(resign(v), "material")
        for name in (
            "focused/give_only",
            "routing/keyword",
            "integrated/downstream",
            "reduction/quarter",
        ):
            v = deepcopy(self.record)
            cell = next(iter(v["data"]["audit"]["tables"][name]["counts"].values()))
            cell[next(iter(cell))] += 1
            with self.assertRaises(ValueError):
                report.validate_report(resign(v), "material")


class MigratedOrigin(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.record = report.public("origin")

    def test_three_sources_at_one_cursor(self):
        d = self.record["data"]
        before = report.native_references(True)["standard"]
        self.assertEqual(before["binding"]["checkpoint"], report.spec.TRANSITION)
        self.assertEqual(before["binding"]["update"], 49161)
        self.assertEqual(d["observed"], policy.ORIGIN)
        self.assertEqual(d["fork"]["linked"], report.FORK)
        self.assertEqual(
            len({d["observed"], d["fork"]["linked"], before["binding"]["checkpoint"]}), 3
        )
        self.assertEqual(d["fork"]["next"]["schedule"], ["text", 18823, 1])
        self.assertEqual(d["panels"]["standard"]["update"], 49161)
        self.assertEqual(before["deliberation"]["checkpoint"], policy.COMPARATOR)
        self.assertEqual(before["deliberation"]["update"], 76369)
        self.assertEqual(report.review.clean_numeric(before["deliberation"]), 523)
        self.assertEqual(report.review.clean_numeric(before["parent"]), 651)
        self.assertEqual(report.review.clean_numeric(before["control"]), 553)

    def test_migration_and_full_width_activity(self):
        for name in ("opcode", "left", "right"):
            v = deepcopy(self.record)
            v["data"]["fork"]["engineering"]["gradients"]["bounded"]["eighth"][name] = 0
            with self.assertRaisesRegex(ValueError, "incoming tensors or gradients"):
                report.validate_report(resign(v), "origin")
        v = deepcopy(self.record)
        v["data"]["fork"]["engineering"]["paths"]["3"]["commit"] = 1
        with self.assertRaisesRegex(ValueError, "commitment"):
            report.validate_report(resign(v), "origin")

    def test_cannot_swap_an_entire_reference(self):
        v = deepcopy(self.record)
        c = v["data"]["comparisons"]["standard"]
        c["control"], c["deliberation"] = c["deliberation"], c["control"]
        with self.assertRaisesRegex(ValueError, "native margins"):
            report.validate_report(resign(v), "origin")
        v = deepcopy(self.record)
        v["data"]["panels"]["transfer"]["checkpoint"] = report.FORK
        with self.assertRaisesRegex(ValueError, "native source"):
            report.validate_report(resign(v), "origin")

    def test_separate_supported_return_answer_and_proof(self):
        sources = report.native_references(True)
        for panel, refs in sources.items():
            report.verify_proof(self.record["data"]["panels"][panel])
            for name in ("deliberation", "binding"):
                report.verify_proof(refs[name])
        dev = sources["standard"]["deliberation"]
        total = dev["counts"]
        audit = dev["all_programs"]["autonomous/all"]
        self.assertEqual((total["supported"], total["joint"], audit["proven"]), (848, 847, 846))
        changed = deepcopy(dev)
        changed["counts"]["joint"] = total["supported"]
        with self.assertRaisesRegex(ValueError, "joint success"):
            report.verify_proof(changed)

    def test_reject_reassigned_programs_and_displays(self):
        bad = deepcopy(self.record)
        scores = bad["data"]["panels"]["standard"]["all_programs"]
        for name in ("autonomous/reduction", "autonomous/all"):
            scores[name]["proven"] = scores[name]["historical"]
        with self.assertRaisesRegex(ValueError, "proof classes"):
            report.validate_report(resign(bad), "origin")
        bad = deepcopy(self.record)
        bad["data"]["display_and_clock"]["display"]["sum"]["both"] += 1
        with self.assertRaisesRegex(ValueError, "display"):
            report.validate_report(resign(bad), "origin")

    def test_program_table_uses_the_same_request(self):
        text = (report.FIGURES.parent / "iii/COMPOSITIONAL_TRAINING.md").read_text()
        for split, refs in report.native_references(True).items():
            for label, panel in (
                ("Binding", refs["binding"]),
                ("Migrated", self.record["data"]["panels"][split]),
                ("III.2", refs["deliberation"]),
            ):
                p = panel["all_programs"]["autonomous/all"]
                self.assertIn(
                    f"| {split.title()} · {label} | {panel['counts']['supported']} | "
                    f"{p['historical']} | {p['proven']} | {p['audit/reference']} | "
                    f"{p.get('audit/structural', 0)} | {p['probed/inequivalent']} |",
                    text,
                )

    def test_migration_table_from_both_reviews(self):
        text = (report.FIGURES.parent / "iii/COMPOSITIONAL_TRAINING.md").read_text()
        d = self.record["data"]
        base = report.native_references(True)
        for split in ("standard", "transfer"):
            for tag, panel in (
                ("Binding", base[split]["binding"]),
                ("Migrated", d["panels"][split]),
            ):
                self.assertIn(
                    f"| {split.title()} · {tag} | {report.review.clean_numeric(panel)} | "
                    f"{panel['families']['records']['joint']} | {panel['counts']['false']} | "
                    f"{panel['counts']['supported']} | {panel['verified']['exact']:,} | "
                    f"{panel['language']['pooled']['bpb']:.6f} | {panel['language']['python']['bpb']:.6f} |",
                    text,
                )
            for k, label in (("numeric", "Retrieval"), ("current", "Current calculation")):
                m = d["comparisons"][split]["binding"]["pairs"][k]
                s = m["rows"]
                a, b = m["roots"]["interval"]
                self.assertIn(
                    f"| {split.title()} · {label} | {s['gains']} | {s['losses']} | {s['ties']} | "
                    f"{100 * m['roots']['delta']:+.2f} | [{100 * a:+.2f}, {100 * b:+.2f}] |",
                    text,
                )


class Qualification(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.artifact = report.public("qualification")

    def test_count_once(self):
        o = report.public("origin")
        v = self.artifact
        d = v["data"]
        p = d["restarts"]
        a = v["accounting"]["attempts"]
        self.assertEqual(a[:-1], o["accounting"]["attempts"])
        self.assertEqual(a[-1]["prior"], o["accounting"]["after"]["digest"])
        self.assertEqual(a[-1]["job"], "qualify")
        self.assertEqual((a[-1]["start"], a[-1]["goal"]), (49161, 49289))
        self.assertEqual(p[0]["first"], 49162)
        self.assertEqual(p[0]["scheduled"], o["data"]["fork"]["next"])
        self.assertEqual(p[0]["recovered"], 0)
        self.assertEqual(p[0]["checkpoint"], report.FORK)
        self.assertEqual([z["update"] for z in d["publications"]], [49162, 49289])
        self.assertEqual(d["streams"]["text"]["n"], 115)
        self.assertEqual(d["added"], 115 * 4096)
        self.assertEqual(d["streams"]["event"]["n"], 13)
        self.assertEqual(d["counts"]["rows"], 13 * 16)
        self.assertEqual(d["blocks"], [])
        self.assertEqual(d["qualification"]["events"], 13)
        self.assertTrue(all(d["qualification"]["checks"].values()))
        self.assertEqual(d["next"]["schedule"], ["text", 18938, 2])

    def test_reject_changed_boundary_or_supervision(self):
        for field, subkey in (("restarts", "first"), ("publications", "update")):
            v = deepcopy(self.artifact)
            v["data"][field][0][subkey] += 1
            with self.assertRaises(ValueError):
                report.validate_report(resign(v), "qualification")
        for k in ("opcode", "left", "right", "places", "termination", "natural"):
            v = deepcopy(self.artifact)
            v["data"]["losses"][k]["n"] += 1
            with self.assertRaises(ValueError):
                report.validate_report(resign(v), "qualification")

    def test_reject_spurious_pass(self):
        for k in ("read", "terminated"):
            v = deepcopy(self.artifact)
            v["data"]["qualification"][k] = 0
            with self.assertRaises(ValueError):
                report.validate_report(resign(v), "qualification")

    def test_qualification_reported_losses(self):
        d = self.artifact["data"]
        text = (report.FIGURES.parent / "iii/COMPOSITIONAL_TRAINING.md").read_text()
        for label, k in (
            ("Natural text", "natural"),
            ("Assistant", "assistant"),
            ("Routing", "routing"),
            ("Opcode including halt", "opcode"),
            ("Left address", "left"),
            ("Right address", "right"),
            ("All program fields", "fields"),
            ("Reader positions", "places"),
            ("Termination", "termination"),
        ):
            loss = d["losses"][k]
            self.assertIn(f"| {label} | {loss['n']:,} | {loss['mean']:.6f} |", text)
        for section in ("writer", "selector", "refiner", "clock", "bridge", "reader", "shared"):
            self.assertEqual(d["streams"]["event"]["components"][section]["nonzero"], 13)
        self.assertEqual(d["counts"]["op/1/0"], d["counts"]["calls"])
        self.assertIn(str(d["restarts"][0]["measured_loss"]), text)
        self.assertIn(str(d["next"]["loss"]), text)
        for save in d["publications"]:
            self.assertIn(save["state"], text)

    def test_save_durations_count_once(self):
        v = deepcopy(self.artifact)
        a = v["accounting"]["attempts"][-1]
        a["saves"][0][1] = 0.0
        with self.assertRaisesRegex(ValueError, "save clocks"):
            report.validate_report(resign(v), "qualification")
