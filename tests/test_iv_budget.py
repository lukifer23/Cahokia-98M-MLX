"""Public arithmetic for the Assembly design, with no device or private campaign access."""

import unittest
from math import prod

from scripts import iv_budget as iv
from scripts.confluence_next.recipe import config
from scripts.deliberation.spec import config as deliberation_config


class AssemblyInventory(unittest.TestCase):
    def test_every_donor_leaf_has_one_disposition(self):
        model = config().model
        weights, optimizer = iv.inventory()
        self.assertEqual(
            {k: s for k, (a, s, _) in weights.items() if a != "initialize"}, model.inventory()
        )
        self.assertEqual(
            {k: (s, d) for k, (a, s, d) in optimizer.items() if a != "initialize"},
            model.optimizer_inventory(),
        )
        self.assertEqual(
            {k for k, (a, _, _) in weights.items() if a == "archive"},
            {
                "writer.weight",
                "blend",
                "selector.conv",
                "selector.bias",
                "selector.role",
                "selector.rel",
                "selector.end",
            },
        )
        self.assertEqual(sum(group == 0 for _, _, group in weights.values()), 84)
        for name, (action, shape, group) in weights.items():
            self.assertEqual(action == "initialize", group == 3)
            for moment in ("v",) if group == 0 else ("m", "v"):
                self.assertEqual(
                    optimizer[f"states.{group}.{name}.{moment}"], (action, shape, "F32")
                )
        self.assertEqual(optimizer["states.3.step"], ("initialize", (), "U64"))
        self.assertEqual(optimizer["states.3.learning_rate"], ("initialize", (), "F32"))

    def test_unique_parameters_and_payloads(self):
        totals = iv.summary()
        p = totals["projected"]
        changes = totals["actions"]
        self.assertEqual(
            p, dict(weights=214, optimizer=352, parameters=98_939_487, bytes=920_673_444)
        )
        self.assertEqual(changes["copy"]["parameters"], 79_406_272)
        self.assertEqual(changes["archive"]["parameters"], 561_791)
        self.assertEqual(changes["initialize"]["parameters"], 19_533_215)
        self.assertEqual(changes["initialize"]["bytes"], 12 * 19_533_215 + 12)
        for module in ("memory", "decoder"):
            self.assertEqual(totals["modules"][module]["parameters"], 8_130_048)
        legacy = deliberation_config().model
        model_bytes = 4 * sum(prod(s) for s in legacy.inventory().values())
        opt_bytes = sum(
            prod(s) * (8 if t == "U64" else 4) for s, t in legacy.optimizer_inventory().values()
        )
        self.assertEqual(p["bytes"] - model_bytes - opt_bytes, 202_652_352)
        sizes = iv.envelope()
        self.assertEqual(sizes["gradient_bytes"], p["parameters"] * 4)
        self.assertEqual(sizes["five_states_bytes"], p["bytes"] * 5)
        self.assertEqual(sizes["fp32_action_scores_bytes"], 32 * 9640 * 4)

    def test_projections_reproduce_the_stated_schedule(self):
        report = iv.costs()
        self.assertEqual(report["iii2_saves"]["count"], 31)
        self.assertAlmostEqual(report["iii2_saves"]["total_seconds"], 150.527385, places=5)
        self.assertEqual(
            report["exposure"], {k: 32 * n for k, n in report["qualification"].items()}
        )
        self.assertEqual(report["exposure"]["presentations"], 131_072)
        self.assertEqual(report["exposure"]["targets"], 100_663_296)
        self.assertEqual(
            [round(c["hours"], 2) for c in report["projections"]], [11.08, 13.88, 19.10]
        )
        for row in report["projections"]:
            self.assertAlmostEqual(
                row["targets_per_second"] * row["hours"] * 3600, report["exposure"]["targets"]
            )
        self.assertEqual(
            [round(x) for x in report["cadence_seconds_at_six_second_save"].values()],
            [208, 416, 720, 1018],
        )
