"""The actual IV inventory has four zeroed clocks and no donor path."""

import unittest
from math import prod
from scripts import iv_budget as iv
from cahokia.iv.spec import ACTIONS, MODEL, GROUPS, additions


class AssemblyInventory(unittest.TestCase):
    def test_every_leaf_has_one_fresh_owner(self):
        weights, optimizer = iv.inventory()
        self.assertTrue(
            all(a == "initialize" for a, _, _ in (*weights.values(), *optimizer.values()))
        )
        self.assertEqual({k: s for k, (_, s, _) in weights.items()}, MODEL.inventory())
        self.assertEqual(
            {k: (s, d) for k, (_, s, d) in optimizer.items()}, MODEL.optimizer_inventory()
        )
        self.assertFalse({"writer", "selector", "blend"} & {k.split(".")[0] for k in weights})
        self.assertEqual(sum(group == 0 for _, _, group in weights.values()), 84)
        for name, (action, shape, group) in weights.items():
            self.assertEqual(
                name in additions() or name.startswith(("reader.", "bridge.")), group == 3
            )
            for moment in ("v",) if group == 0 else ("m", "v"):
                self.assertEqual(
                    optimizer[f"states.{group}.{name}.{moment}"], (action, shape, "F32")
                )
        for i in range(len(GROUPS)):
            self.assertEqual(optimizer[f"states.{i}.step"], ("initialize", (), "U64"))
            self.assertEqual(optimizer[f"states.{i}.learning_rate"], ("initialize", (), "F32"))

    def test_unique_parameters_and_payloads(self):
        totals = iv.summary()
        p = totals["projected"]
        self.assertEqual(
            p, dict(weights=214, optimizer=352, parameters=98_939_487, bytes=920_673_444)
        )
        self.assertEqual(totals["donor_parameters"], 0)
        self.assertEqual(
            totals["groups"]["event"]["parameters"],
            19_533_215
            + sum(
                prod(s)
                for k, s in MODEL.inventory().items()
                if k.startswith(("reader.", "bridge."))
            ),
        )
        self.assertEqual(sum(prod(s) for s in additions().values()), 19_533_215)
        self.assertEqual(MODEL.summary()["state_bytes"], p["bytes"])
        self.assertEqual(MODEL.summary()["parameters"], p["parameters"])
        for module in ("memory", "decoder"):
            self.assertEqual(totals["modules"][module]["parameters"], 8_130_048)
        sizes = iv.envelope()
        self.assertEqual(sizes["gradient_bytes"], p["parameters"] * 4)
        self.assertEqual(sizes["five_states_bytes"], p["bytes"] * 5)
        self.assertEqual(ACTIONS, 9640)
        self.assertEqual(sizes["fp32_action_scores_bytes"], 32 * ACTIONS * 4)

    def test_only_planning_estimates_use_historical_public_costs(self):
        report = iv.costs()
        self.assertEqual(report["iii2_saves"]["count"], 31)
        self.assertAlmostEqual(report["iii2_saves"]["total_seconds"], 150.527385, places=5)
        self.assertEqual(len(report["projections"]), 9)
        for row in report["projections"]:
            self.assertEqual(row["targets_120h"], int(row["targets_per_second"] * 120 * 3600))
        self.assertEqual(round(report["one_billion_120h_required"]), 2315)
        self.assertEqual(
            [round(x) for x in report["cadence_seconds_at_six_second_save"].values()],
            [208, 416, 720, 1018],
        )
