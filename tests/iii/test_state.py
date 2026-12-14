import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from dataclasses import replace

from cahokia.iii.config import Config, fingerprint
from cahokia.iii.state import Progress, opening_batch
from cahokia.iii.artifacts import read_json, space
from cahokia.iii.snapshots import head
from cahokia.iii.provenance import sources
from cahokia.compute.decimal import DecimalEngine
from tests.iii.support import tokenizer


class Continuation(unittest.TestCase):
    def test_counters(self):
        state = Progress()
        c = Config.load()
        total = c.training.text_targets * 100
        self.assertEqual(state.scheduled(c, total), ("opening", 0, 2))
        with self.assertRaises(ValueError):
            state.validate(c, total, 1)
        with self.assertRaises(ValueError):
            replace(state, qualified=True).validate(c, total, 0)
        with self.assertRaises(ValueError):
            replace(state, calibration="bad", initial_loss=4.0).validate(c, total, 0)
        with self.assertRaises(ValueError):
            replace(state, calibration=fingerprint("unmeasured")).validate(c, total, 0)
        with self.assertRaises(ValueError):
            state.advance(c, total, fingerprint("review"))
        batch = opening_batch(c, tokenizer(), DecimalEngine())
        self.assertEqual(len(batch.examples), 16)
        self.assertTrue(batch.counts["fields"] and batch.counts["places"])
        for key in ("model.py", "training.py", "objectives.py", "config.py", "inference.py"):
            self.assertIn("src/cahokia/iii/" + key, sources())

    def test_fail_closed(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            self.assertIsNone(head(d))
            (d / "latest").write_text("../old")
            with self.assertRaises(ValueError):
                head(d)
            (d / "latest").unlink()
            (d / ("u000000000012-" + "a" * 32)).mkdir()
            with self.assertRaises(ValueError):
                head(d)
            (d / "latest").write_text("u000000000011-" + "a" * 32)
            with self.assertRaises(ValueError):
                head(d)


@unittest.skipUnless(
    os.environ.get("CAHOKIA_III_IO_CPU") == "1", "explicit full-size CPU I/O check"
)
class PublicRecovery(unittest.TestCase):
    def test_fresh_process(self):
        from cahokia.iii.checks import cpu_check
        from cahokia.iii.artifacts import root

        with cpu_check():
            space(1200 * 1024**2)
            scratch = root("scratch")
            scratch.mkdir(exist_ok=True, parents=True)
            with tempfile.TemporaryDirectory(dir=scratch, prefix="public-check-") as tmp:
                p = Path(tmp)
                env = dict(os.environ, CAHOKIA_HOME=tmp, TOKENIZERS_PARALLELISM="false")
                for leg in ("save", "restore", "inference"):
                    subprocess.run(
                        [sys.executable, "-m", "tests.iii.test_state", leg],
                        env=env,
                        timeout=28,
                        check=True,
                    )
                original = read_json(p / "save.json")
                recovered = read_json(p / "restore.json")
                self.assertEqual(original, recovered)


def roundtrip(leg):
    """Three sequential CPU processes. A disposable public test directory owns every file."""
    from cahokia.campaign import artifact_home, compute_session

    p = artifact_home()
    if not p.name.startswith("public-check-") or leg not in ("save", "restore", "inference"):
        raise ValueError("test directory required")
    from cahokia.iii.corpus import Corpus, build
    from cahokia.iii.artifacts import write_json
    from cahokia.iii.provenance import lineage
    from cahokia.iii.snapshots import restore, publish, inspect, digests
    from cahokia.iii.state import verify_boundary
    from tests.iii.support import source_catalog
    import mlx.core as mx

    mx.set_default_device(mx.cpu)
    from cahokia.iii.model import CahokiaIII
    from cahokia.iii.training import new_optimizer, Stepper

    record = {}
    with compute_session("public-cpu-io-" + leg, receipt=record):
        c = Config.load()
        if leg == "save":
            digest = source_catalog(p / "input", 409600, groups=24)
            build(p / "input", p / "corpus", expected=digest)
        d = Corpus(p / "corpus")
        run = lineage(c, "public", d, d.targets)
        engine = DecimalEngine()
        if leg == "inference":
            from cahokia.iii.portable import load_bundle, inspect_bundle
            from cahokia.iii.inference import generate
            from cahokia.iii.execution import Clock
            from cahokia.iii.snapshots import tensor_digest

            identity = read_json(p / "bundle.json")["identity"]
            before = read_json(p / "save.json")
            bundle = p / "export"
            for bad in (None, "unapproved", fingerprint("other bundle")):
                try:
                    inspect_bundle(bundle, bad)
                except ValueError:
                    pass
                else:
                    raise AssertionError("missing or wrong bundle identity accepted")
            model, tokens, meta = load_bundle(bundle, identity)
            if (
                meta["checkpoint"] != before["identity"]
                or meta["applied_update"] != 0
                or tensor_digest(model.trainable_parameters()) != before["tensors"]["model"]
            ):
                raise ArithmeticError("export parity failure")
            output = generate(
                model,
                tokens,
                engine,
                "Copy 101.",
                clock=Clock(),
                depth=1,
                limit=2,
                dtype=mx.float32,
            )
            if not output:
                raise AssertionError("no inference record")
            (bundle / "program.wat").write_bytes(b"corrupt")
            try:
                inspect_bundle(bundle, identity)
            except ValueError:
                return
            raise AssertionError("modified WASM accepted")
        m = CahokiaIII(c)
        optimizer = new_optimizer(m)
        stepper = Stepper(m, optimizer, dtype=mx.float32, compile=False)
        storage = p / "checkpoints"
        if leg == "save":
            state = Progress()
            probe = stepper.probe(d, engine, state, d.targets)
            path, receipt = publish(
                storage,
                run,
                m,
                optimizer,
                state,
                parent=None,
                probe=probe,
                decision=fingerprint(record),
                ledger=record["ledger_row_id"],
                reason="public-io",
                chain=fingerprint([run["identity"], 0]),
            )
        else:
            from cahokia.iii.recovery import recovery_plan, repair

            (storage / "latest").unlink()
            plan = recovery_plan(p, c, run)
            if plan["update"] != 0 or plan["quarantine"]:
                raise AssertionError("invalid interrupted publication plan")
            repair(p, c, run, plan["identity"])
            path = head(storage)
            expected = read_json(p / "save.json")["identity"]
            # Equal initialization seeds must not let a no-op restore pass.
            m.reader.output.weight = mx.ones_like(m.reader.output.weight)
            optimizer.optimizers[0].learning_rate = 0.123
            if digests(m, optimizer) == read_json(p / "save.json")["tensors"]:
                raise AssertionError("precondition requires distinct state")
            receipt = restore(path, c, run, m, optimizer, expected)
            for key, value in (
                ("run", "cahokia-ii"),
                ("parent", fingerprint("unrelated parent")),
                ("update", 1),
                ("reason", "qualified"),
                ("witness", {}),
            ):
                changed = dict(receipt)
                changed.pop("identity")
                changed[key] = value
                from cahokia.iii.artifacts import sign

                try:
                    verify_boundary(c, run, sign(changed))
                except ValueError:
                    pass
                else:
                    raise AssertionError("incompatible receipt accepted")
            stepper = Stepper(m, optimizer, dtype=mx.float32, compile=False)
            state = verify_boundary(c, run, receipt)
            probe = stepper.probe(d, engine, state, d.targets)
            if probe != receipt["next"]:
                raise ArithmeticError("replayed batch or loss mismatch")
        write_json(
            p / (leg + ".json"),
            dict(identity=receipt["identity"], next=probe, tensors=digests(m, optimizer)),
        )
        if leg == "restore":
            from cahokia.iii.portable import export_bundle

            dest = p / "export"
            result = export_bundle(dest, c, d, path, receipt)
            if (dest / "model.safetensors").samefile(path / "model.safetensors"):
                raise AssertionError("export aliases checkpoint")
            write_json(p / "bundle.json", result)
            with (path / "optimizer.safetensors").open("r+b") as f:
                f.seek(-1, 2)
                byte = f.read(1)
                f.seek(-1, 2)
                f.write(bytes([byte[0] ^ 1]))
            try:
                inspect(path, c, run)
            except ValueError:
                return
            raise AssertionError("corrupt optimizer accepted")


if __name__ == "__main__":
    roundtrip(sys.argv[1])
