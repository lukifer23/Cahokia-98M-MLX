"""Boundary arithmetic for a possible additional, independently retained candidate."""

from pathlib import Path
import os
import tempfile
import unittest

from cahokia.iii.artifacts import PROJECT_BYTES, FLOOR, RESERVE
from cahokia.iii.snapshots import rotation_growth
from scripts.confluence import spec
from scripts.confluence_analysis.reserves import ceiling, OVERHEAD, ALLOWANCE


class Reserves(unittest.TestCase):
    def test_reserve(self):
        trial = (
            RESERVE
            + OVERHEAD
            + 2 * (spec.config().model.summary()["state_bytes"] + (1 << 20))
        )
        prod = 1 << 30
        usage = dict(
            project_allocated_bytes=PROJECT_BYTES - trial - prod,
            available_bytes=FLOOR + trial + prod,
            project_cap_bytes=PROJECT_BYTES,
            free_space_floor_bytes=FLOOR,
            additional_peak_bytes=trial,
            fits=True,
        )
        self.assertEqual(
            ceiling(usage, prod, allow_contingency=False)["additional_forecast"], 0
        )
        usage["project_allocated_bytes"] += 1
        with self.assertRaises(RuntimeError):
            ceiling(usage, prod, allow_contingency=False)
        policy = ceiling(usage, prod, allow_contingency=True)
        self.assertEqual(policy["additional_forecast"], 1 << 20)
        self.assertEqual(policy["project_cap"], PROJECT_BYTES)
        for change in (
            dict(available_bytes=usage["available_bytes"] - 1),
            dict(project_allocated_bytes=PROJECT_BYTES - trial + 1),
            dict(fits=False),
        ):
            with self.assertRaises(RuntimeError):
                ceiling({**usage, **change}, prod, allow_contingency=True)
        with self.assertRaises(RuntimeError):
            ceiling(
                dict(usage, available_bytes=1 << 45),
                prod + ALLOWANCE,
                allow_contingency=True,
            )
        with self.assertRaises(ValueError):
            ceiling(
                dict(usage, project_cap_bytes=PROJECT_BYTES + 1),
                prod,
                allow_contingency=True,
            )

    def test_linked_generation(self):
        # Exercise the same hard-link accounting used by the production storage planner.
        cfg = spec.config()
        unit = cfg.model.summary()["state_bytes"] + (1 << 20)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "rolls"
            self.assertEqual(rotation_growth(cfg, path, new_pin=True), 3 * unit)
            for i in (1, 2):
                gen = path / (f"u{i:012d}-" + "a" * 32)
                gen.mkdir(parents=True)
                for member in ("model.safetensors", "optimizer.safetensors"):
                    (gen / member).touch()
            (path / "latest").write_text(gen.name)
            self.assertEqual(rotation_growth(cfg, path, new_pin=True), unit)
            for file in gen.iterdir():
                os.link(file, Path(tmp) / file.name)
            self.assertEqual(rotation_growth(cfg, path, new_pin=True), 2 * unit)
