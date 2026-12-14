"""Two CPU applications across a real restart on public inputs. Retain no model state."""

import os
from time import monotonic
import json
import subprocess
import sys
import tempfile
import unittest

from cahokia.campaign import artifact_home, compute_session
from cahokia.iii.artifacts import root, space, read_json, write_json
from cahokia.iii.config import Config, fingerprint


@unittest.skipUnless(
    os.getenv("CAHOKIA_III_BOUNDARY_CPU") == "1", "explicit short optimizer-boundary I/O check"
)
class AppliedBoundary(unittest.TestCase):
    def test_rolls(self):
        from cahokia.iii.checks import cpu_check

        with cpu_check():
            space(2100 * 1024**2)
            scratch = root("scratch")
            scratch.mkdir(exist_ok=True, parents=True)
            with tempfile.TemporaryDirectory(dir=scratch, prefix="public-boundary-") as tmp:
                for leg in ("apply", "restart", "damage"):
                    subprocess.run(
                        [sys.executable, "-m", "tests.iii.test_boundary", leg],
                        env=dict(os.environ, CAHOKIA_HOME=tmp),
                        check=True,
                        timeout=26,
                    )


class Boundary(unittest.TestCase):
    def public(self, leg):
        home = artifact_home()
        if not home.name.startswith("public-boundary-") or leg not in (
            "apply",
            "restart",
            "damage",
        ):
            raise ValueError("public boundary directory required")
        from cahokia.iii.corpus import Corpus, build
        from cahokia.iii.provenance import lineage
        from cahokia.iii.snapshots import head, inspect, pin, rotation_growth
        from cahokia.iii.manager import verify_chain
        from tests.iii.support import source_catalog

        config = Config.load()
        rolls = home / "checkpoints"
        unit = config.model.summary()["state_bytes"] + 2**20
        ledger = {}
        with compute_session("public-boundary-" + leg, receipt=ledger):
            if leg == "apply":
                identity = source_catalog(home / "input", 409600, groups=24)
                build(home / "input", home / "public", expected=identity)
            data = Corpus(home / "public")
            run = lineage(config, "public", data, data.targets)
            if leg == "damage":
                from cahokia.iii.recovery import recovery_plan, repair

                newest = head(rolls)
                self.assertEqual(inspect(newest, config, run)["update"], 2)
                with (newest / "optimizer.safetensors").open("r+b") as f:
                    f.seek(-1, 2)
                    byte = f.read(1)
                    f.seek(-1, 2)
                    f.write(bytes([byte[0] ^ 1]))
                with self.assertRaises(ValueError):
                    inspect(newest, config, run)
                plan = recovery_plan(home, config, run)
                self.assertEqual(plan["uncovered_updates"], 1)
                self.assertEqual(plan["update"], 1)
                self.assertEqual(plan["quarantine"]["generation"], newest.name)
                self.assertEqual(head(rolls), newest)
                repair(home, config, run, plan["identity"])
                self.assertTrue((home / "quarantine" / newest.name).is_dir())
                self.assertEqual(inspect(head(rolls), config, run)["update"], 1)
                self.assertEqual(rotation_growth(config, rolls), unit)
                self.assertEqual(inspect(home / "pins" / "initialized", config, run)["update"], 0)
                return
            import mlx.core as mx

            mx.set_default_device(mx.cpu)
            from dataclasses import replace
            from cahokia.compute.decimal import DecimalEngine
            from cahokia.iii.model import CahokiaIII
            from cahokia.iii.training import Stepper, new_optimizer
            from cahokia.iii.manager import Journal
            from cahokia.iii.state import Progress, verify_boundary
            from cahokia.iii.snapshots import publish, restore

            engine = DecimalEngine()
            model = CahokiaIII(config)
            optimizer = new_optimizer(model)
            stepper = Stepper(model, optimizer, dtype=mx.float32, compile=False)
            if leg == "restart":
                original = read_json(home / "saved.json")
                start = monotonic()
                resumed = restore(head(rolls), config, run, model, optimizer, original["identity"])
                restored = monotonic() - start
                self.assertEqual(resumed, original)
                with self.assertRaisesRegex(ValueError, "state replaced"):
                    stepper.advance(
                        data, engine, verify_boundary(config, run, resumed), data.targets
                    )
                stepper = Stepper(model, optimizer, dtype=mx.float32, compile=False)
                verify_chain(home, resumed, run)
                p = verify_boundary(config, run, resumed)
                self.assertEqual(stepper.probe(data, engine, p, data.targets), resumed["next"])
                self.assertEqual(p.opening, 1)
                self.assertEqual(p.cursor.update, 0)
                self.assertEqual(p.exposure["opening/rows"], 16)
                self.assertGreater(mx.linalg.norm(model.reader.output.weight).item(), 0)
                # The next step must actually read and advance the restored moment trees.
                from cahokia.iii.training import validate_optimizer
                from cahokia.iii.snapshots import digests

                value = model.reader.value.weight
                after, applied = stepper.advance(data, engine, p, data.targets)
                validate_optimizer(config, optimizer, 2)
                self.assertEqual(applied["work"], resumed["next"]["work"])
                self.assertAlmostEqual(applied["loss"], resumed["next"]["loss"], places=5)
                self.assertEqual(applied["lr_fraction"], resumed["next"]["fraction"])
                self.assertEqual(after.opening, 2)
                self.assertEqual(after.cursor, p.cursor)
                self.assertGreater(mx.linalg.norm(model.reader.value.weight - value).item(), 0)
                self.assertNotEqual(
                    digests(model, optimizer)["optimizer"], resumed["tensors"]["optimizer"]
                )
                self.assertEqual(inspect(head(rolls), config, run), resumed)
                decision = fingerprint(ledger)
                row = ledger["ledger_row_id"]
                journal = Journal(home, row, resumed["chain"], decision)
                self.addCleanup(journal.close)
                journal.append(applied)
                self.assertEqual(rotation_growth(config, rolls), unit)
                saved, child = publish(
                    rolls,
                    run,
                    model,
                    optimizer,
                    after,
                    parent=resumed["identity"],
                    probe=stepper.probe(data, engine, after, data.targets),
                    decision=decision,
                    ledger=row,
                    chain=journal.sync(),
                    reason="public-continuation",
                )
                verify_chain(home, child, run)
                self.assertEqual(head(rolls), saved)
                self.assertEqual(sorted(int(x.name[1:13]) for x in rolls.glob("u*-*")), [1, 2])
                self.assertEqual(rotation_growth(config, rolls), 0)
                self.assertEqual(rotation_growth(config, rolls, pin_head=True), unit)
                self.assertEqual(
                    inspect(home / "pins" / "initialized", config, run)["identity"],
                    resumed["parent"],
                )
                if os.environ.get("CAHOKIA_III_TIMINGS") == "1":
                    print(
                        json.dumps(
                            dict(
                                restore_seconds=restored,
                                continuation_seconds=applied["synchronized_seconds"],
                            )
                        )
                    )
                return
            p = Progress()
            initial = stepper.probe(data, engine, p, data.targets)
            p = replace(p, initial_loss=initial["loss"])
            decision = fingerprint(ledger)
            row = ledger["ledger_row_id"]
            journal = Journal(home, row, fingerprint([run["identity"], 0]), decision)
            self.addCleanup(journal.close)
            self.assertEqual(rotation_growth(config, rolls, new_pin=True), 3 * unit)
            first, parent = publish(
                rolls,
                run,
                model,
                optimizer,
                p,
                parent=None,
                probe=initial,
                decision=decision,
                ledger=row,
                chain=journal.sync(),
                reason="public-initialization",
            )
            self.assertEqual(rotation_growth(config, rolls), unit)
            self.assertEqual(rotation_growth(config, rolls, pin_head=True), 2 * unit)
            self.assertEqual(
                pin(home, "initialized", config, run, parent["identity"]), parent["identity"]
            )
            self.assertTrue(
                (first / "model.safetensors").samefile(
                    home / "pins" / "initialized" / "model.safetensors"
                )
            )
            self.assertEqual(rotation_growth(config, rolls), 2 * unit)
            p, metrics = stepper.advance(data, engine, p, data.targets)
            self.assertEqual(metrics["work"], initial["work"])
            self.assertGreater(metrics["post_update_finite_seconds"], 0)
            self.assertAlmostEqual(metrics["loss"], initial["loss"], places=5)
            journal.append(metrics)
            probe = stepper.probe(data, engine, p, data.targets)
            self.assertEqual(probe["schedule"], ["opening", 1, 2])
            self.assertEqual(probe["work"], initial["work"])

            def save(proof):
                return publish(
                    rolls,
                    run,
                    model,
                    optimizer,
                    p,
                    parent=parent["identity"],
                    probe=proof,
                    decision=decision,
                    ledger=row,
                    chain=journal.sync(),
                    reason="public-applied",
                )

            with self.assertRaisesRegex(ValueError, "resume probe"):
                save(dict(probe, fraction=0.0))
            manifest = first / "complete.json"
            pristine = manifest.read_bytes()
            try:
                manifest.write_bytes(b"{}")
                with self.assertRaisesRegex(ValueError, "unverified III generation"):
                    save(probe)
            finally:
                manifest.write_bytes(pristine)
            self.assertEqual(head(rolls), first)
            self.assertEqual(len(list(rolls.glob("u*-*"))), 1)
            saved, updated = save(probe)
            for name in ("model", "optimizer"):
                self.assertNotEqual(updated["tensors"][name], parent["tensors"][name])
            self.assertEqual(len(list(rolls.glob("u*-*"))), 2)
            write_json(home / "saved.json", updated)
            published = read_json(home / "publications" / (saved.name + ".json"))
            actual = sum(x.stat().st_size for x in saved.iterdir())
            from cahokia.iii.report import release_costs

            costs = release_costs(home, [metrics])
            self.assertEqual(
                costs["first_post_update_finite_seconds"], metrics["post_update_finite_seconds"]
            )
            self.assertGreater(costs["median_save_seconds"], 0)
            self.assertLess(config.model.summary()["state_bytes"], actual)
            self.assertLess(actual, config.model.summary()["state_bytes"] + 2**20)
            if os.environ.get("CAHOKIA_III_TIMINGS") == "1":
                print(
                    json.dumps(
                        dict(
                            bytes=actual,
                            save_seconds=published["seconds"],
                            **{k: v for k, v in metrics.items() if k.endswith("_seconds")},
                        )
                    )
                )


if __name__ == "__main__":
    check = Boundary()
    try:
        check.public(sys.argv[1])
    finally:
        check.doCleanups()
