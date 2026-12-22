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
                    f"{panel['families']['records']['supported']} | {panel['counts']['false']} | "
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
