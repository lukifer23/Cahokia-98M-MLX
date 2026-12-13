"""Real integer transport, frozen evidence and II.1 training checks."""

import math
import random
import unittest
from dataclasses import replace

from cahokia.campaign import artifact_home
from cahokia.compute import MAX_I32, MIN_I32
from cahokia.compute.decimal import DecimalEngine, DecimalReturn, digits
from cahokia.compute.program import Execution, ProgramEngine
from cahokia.data.tokenizer import load_tokenizer
from cahokia.eval import ii_encoding, ii_places


class ValueFeatures(unittest.TestCase):
    def test_signed_bijections(self):
        rng = random.Random("ii-encoding-roundtrip")
        values = {MIN_I32, MAX_I32, 0, 1, -1}
        values.update(rng.randint(MIN_I32, MAX_I32) for _ in range(4096))
        for base in (2, 10):
            for k in range(32):
                for i in (-1, 0, 1):
                    v = base**k+i
                    if v <= MAX_I32:
                        values.update((v, -v))
        for kind in ii_encoding.CODES:
            for v in values:
                x = ii_encoding.encode(v, kind)
                self.assertTrue(all(0 <= n <= 1 for n in x))
                self.assertEqual(ii_encoding.decode(x, kind), v)
        for v in (None, True, .5, -2**31-1, 2**31):
            with self.assertRaises(ValueError):
                digits(v)
        for bad in ([0.]*32, digits(10)[:-1]+[math.nan], digits(3)[:20]+[0.]*12):
            with self.assertRaises(ValueError):
                ii_encoding.decode(bad, ii_encoding.VERSION)

    def test_actual_return_metadata(self):
        engines = ProgramEngine(), DecimalEngine()
        for program, args, status in ((((2, 0, 1),), (7, -7), "ok"), (((1, 0, 32),), (MIN_I32,), "ok"),
                                      (((2, 0, 1),), (MAX_I32, 1), "overflow"), ((), (), "invalid")):
            original, candidate = (engine.run(program, args) for engine in engines)
            self.assertEqual(candidate.status, status)
            self.assertEqual(vars(original), vars(candidate))
            self.assertEqual(candidate.features()[32:], original.features()[32:])
            if status == "ok":
                self.assertEqual(candidate.features()[:32], digits(original.value))
                self.assertEqual(replace(candidate, value=1).features()[:32], digits(1))
            else:
                self.assertFalse(any(candidate.features()[:32]))
        self.assertEqual(DecimalReturn("unavailable").features(), Execution("unavailable").features())

    def test_transfer(self):
        path = artifact_home()/"data/broad-v1/tokenizer.json"
        if not path.exists():
            self.skipTest("requires the campaign tokenizer")
        tokenizer = load_tokenizer(path)
        for engine in ProgramEngine(), DecimalEngine():
            self.assertEqual(ii_places.identity(tokenizer, engine), ii_places.FROZEN)
        for (k, i), pair in ii_places.transfer():
            a, b = (int(c.answer) for c in pair)
            self.assertEqual(abs(a-b), 1)
            self.assertGreater(a*b, 0)
            self.assertEqual(k == "reserved", 70000 <= abs(a) < 80000)

class Intervention(unittest.TestCase):
    def test_windows_are_cumulative(self):
        from cahokia.runtime.ii_window import allowance, LIMITS, RESERVE
        from cahokia.runtime.ii_migration import UPDATE

        state = dict(update=UPDATE)
        self.assertEqual(allowance("verify", state, 0), 180-RESERVE)
        for key in (None, "a", "c", "d", "unbounded"):
            with self.assertRaises(ValueError):
                allowance(key, state, 0)
        state.update(update=UPDATE+1, refinement_window="b")
        self.assertEqual(allowance("c", state, 1800), 5400-RESERVE)
        for key, spent in (("c", 1200), ("d", 1800), ("c", 7200), ("b", -1), ("b", float("nan"))):
            with self.assertRaises(ValueError):
                allowance(key, state, spent)
        state["refinement_window"] = "c"
        self.assertEqual(allowance("d", state, 7200), LIMITS["d"]-7200-RESERVE)
        with self.assertRaises(ValueError):
            allowance("d", state, 21600)

    def test_branch_free_restart(self):
        from cahokia.data.ii_places import cases_at, START
        from cahokia.data.events import BATCH
        from cahokia.compute.integers import strict_literals
        from cahokia.eval.ii_places_audit import verify_direct
        from cahokia.eval.ii_supervision import availability

        engine = DecimalEngine()
        for index in (7, 343, 0, 1, 96, 712, 760, 1023):
            cursor = START+index*BATCH
            cases = cases_at(cursor)
            self.assertEqual(cases, cases_at(cursor))
            self.assertEqual(len(cases), BATCH)
            self.assertIn(sum(bool(c.program) for c in cases), (7, 10))
            for c in cases:
                if c.program:
                    result = engine.run(c.program, strict_literals(c.text))
                    self.assertEqual((result.status, str(result.value)), ("ok", c.answer))
                if not c.program or c.family == "threshold":
                    self.assertEqual(verify_direct(c), c.answer)
            for first in (8, 10):
                a, b = cases[first:first+2]
                self.assertEqual((a.text, a.answer, a.program), (b.text, b.answer, b.program))
                self.assertNotEqual(availability(a.clock), availability(b.clock))
            self.assertEqual(len({c.text for c in cases[-4:]}), 1)
            self.assertEqual(cases[-1].answer, "unknown")
            self.assertNotEqual(cases[-4].answer, cases[-3].answer)
            self.assertEqual(cases[-3].answer, cases[-2].answer)
        for cursor in (START-16, START+1, float(START)):
            with self.assertRaises(ValueError):
                cases_at(cursor)

    def test_authentication_on_retained_parent(self):
        import runpy
        import tempfile
        from pathlib import Path
        from cahokia.runtime import ii_migration, ii_refinement, ii_transition

        root = Path(__file__).resolve().parents[1]
        from cahokia.runtime.ii22 import historical_sources
        src = self.enterContext(historical_sources())
        pin = artifact_home()/"milestones/cahokia-ii"/ii_migration.PARENT
        if not pin.exists():
            self.skipTest("requires retained parent")
        verify = runpy.run_path(str(root/"scripts/ii-state.py"))["validate"]
        state = verify(pin)
        manifest = ii_transition.sha(pin/"complete.json")
        ii_migration.authenticate(state, manifest)
        for attr in ("update", "next_event_cursor", "next_source_cursor", "state_digest", "mastery_updates"):
            with self.assertRaises(ValueError):
                ii_migration.authenticate(dict(state, **{attr: None}), manifest)
        with self.assertRaises(ValueError):
            ii_migration.authenticate(state, "0"*64)
        # Use real source hashes and ordered registration, without altering the pin.
        identity = {k: state[k] for k in ("dataset_sha256", "dataset_prefix_sha256", "tokenizer_sha256", "model")}
        files = set(state["sources"])-(set(ii_transition.APPROVED)-set(ii_transition.LEGACY))-{ii_transition.POLICY}
        identity.update(events=ii_transition.SCHEMA, sources={k: ii_transition.sha(src/k) for k in files})
        with tempfile.TemporaryDirectory() as tmp:
            parent = Path(tmp)/f'u{state["update"]:012d}-retained'
            parent.mkdir()
            for name in ("state.json", "complete.json"):
                (parent/name).write_bytes((pin/name).read_bytes())
            new, expected, first = ii_refinement.admission(identity, parent, src)
            self.assertTrue(first)
            self.assertTrue(all(state[k] == v for k, v in expected.items()))
            self.assertEqual(new["representation"], ii_encoding.VERSION)
            later = Path(tmp)/f'u{state["update"]+1:012d}-later'
            self.assertEqual(ii_refinement.admission(identity, later, src), (new, new, False))
            for changes in (dict(tokenizer_sha256="0"*64), dict(dataset_prefix_sha256=state["dataset_prefix_sha256"][::-1]),
                            dict(sources={**identity["sources"], "model/ii.py": "0"*64})):
                with self.assertRaises(ValueError):
                    ii_refinement.admission({**identity, **changes}, parent, src)
            # Missing and altered members are rejected by the real generation inspector.
            with self.assertRaises(OSError):
                verify(parent)
            (parent/"model.safetensors").write_bytes((parent/"state.json").read_bytes())
            with self.assertRaises(ValueError):
                verify(parent)
