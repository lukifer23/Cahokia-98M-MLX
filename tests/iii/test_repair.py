"""Public CPU tests of the isolated preparation path. No trained artifacts or inference."""

from collections import Counter
from dataclasses import replace
import unittest

from cahokia.compute.decimal import DecimalEngine
from cahokia.iii.batch import encode, event_batch, operands, protected
from cahokia.iii.config import Config, END, TURN, fingerprint
from cahokia.iii.execution import support
from cahokia.iii.protocol import ROOTS
from cahokia.iii.schedule import Cursor
from scripts.iii_foundation.binding import CONDITIONS, panel, verify_action
from scripts.iii_foundation.curriculum import audit, example_id, matched_batches
from scripts.iii_foundation.scoring import addresses, continuation, paired_change
from tests.iii.support import tokenizer


class Binding(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.c, cls.t, cls.e = Config.load(), tokenizer(), DecimalEngine()
        cls.plans = list(panel(cls.c, cls.t, cls.e))

    def test_crossed_order_identity_and_disjointness(self):
        self.assertEqual(len(self.plans), ROOTS * len(CONDITIONS))
        roots = set()
        keys = set()
        clock = Counter()
        for i in range(ROOTS):
            block = self.plans[i * len(CONDITIONS) : (i + 1) * len(CONDITIONS)]
            self.assertEqual(tuple(k for k, _ in block), CONDITIONS)
            base = block[0][1].events
            self.assertEqual(len({e.root for _, p in block for e in p.events}), 1)
            roots.add(base[0].root)
            clock[base[0].clock.availability] += 1
            for name, p in block:
                self.assertEqual(p.index, i)
                self.assertEqual(
                    Counter(m for _, m, _ in p.requests),
                    {"autonomous": 8, "marker": 4, "verified": 4},
                )
                self.assertTrue(all(e.clock == base[0].clock for e in p.events))
                for j, event in enumerate(p.events):
                    if name != "range" or event.required:
                        self.assertEqual(base[j].answer, event.answer)
                    if name == "wording":
                        self.assertEqual("minus" in event.text, not event.required)
                    if event.required:
                        self.assertTrue(protected(event))
                        self.assertEqual(event.program[0][0], 3)
                        result = self.e.run(event.program, operands(event))
                        self.assertEqual(
                            (result.status, str(result.value)), ("ok", event.answer)
                        )
                for a, b in ((1, 3), (5, 7)):
                    x, y = p.events[a], p.events[b]
                    self.assertEqual(x.program[0][1:], y.program[0][1:][::-1])
                    self.assertEqual(int(x.answer), -int(y.answer))
                    self.assertNotEqual(x.answer, y.answer)
                self.assertEqual(p.events[1].program, p.events[7].program)
                self.assertEqual(p.events[1].answer, p.events[5].answer)
                if name in ("familiar", "range"):
                    pair = tuple(sorted(operands(p.events[1])))
                    self.assertEqual(max(map(abs, pair)) <= 19, name == "familiar")
                    keys.add(pair)
        self.assertEqual(clock, Counter({i: 16 for i in range(4)}))
        self.assertEqual((len(roots), len(keys)), (64, 128))
        self.assertEqual(
            fingerprint([[n, p.identity] for n, p in self.plans]),
            "549b35763183997aa7aafa6c24f90e7fe783792259cda916389ff440b831df73",
        )
        self.assertEqual(
            fingerprint([[n, p.identity] for n, p in self.plans]),
            fingerprint([[n, p.identity] for n, p in panel(self.c, self.t, self.e)]),
        )

    def test_supplement_scope(self):
        from scripts.iii_foundation.__main__ import manifest
        from scripts.iii_foundation.diagnostic import validate_panel, check_scope
        from cahokia.iii.artifacts import sign
        from scripts.iii_foundation.binding import VERSION

        scope = manifest(self.c, self.t, self.e)
        validate_panel(scope)
        for key in ("roots", "scenarios", "presentations"):
            with self.assertRaises(ValueError):
                validate_panel(dict(scope, **{key: scope[key] - 1}))
        rows = [dict(scenario=p.identity, condition=n, index=p.index) for n, p in self.plans]
        for changed in (rows[:-1], rows[::-1], rows[1:] + rows[1:2]):
            with self.assertRaisesRegex(ValueError, "ordered roots"):
                check_scope(sign(dict(protocol=VERSION, records=changed)))

    def test_result_fingerprint_requires_correct_termination(self):
        from scripts.iii_foundation.diagnostic import terminated
        from cahokia.iii.config import DIGITS, MINUS

        for number in (0, -10, 20, 99, -1010):
            ids = ([MINUS] if number < 0 else []) + [DIGITS[int(x)] for x in str(abs(number))]
            digest = terminated(self.t, number)
            self.assertEqual(digest, fingerprint([ids, "turn", TURN]))
            self.assertNotEqual(digest, fingerprint([ids, "length", None]))
            self.assertNotEqual(digest, terminated(self.t, number + 1))

    def test_labels_disagree_with_display(self):
        event = self.plans[0][1].events[1]
        ex = encode(event, self.t, self.e, 128)
        self.assertEqual(ex.y[ex.position + len(event.answer)], TURN)
        self.assertEqual(ex.roles[ex.position + len(event.answer)], END)
        for bad in (
            replace(ex, position=ex.position - 1),
            replace(ex, fields=ex.fields[::-1]),
            replace(ex, mask=ex.mask[1:] + [False]),
            replace(ex, y=ex.y[1:] + ex.y[:1]),
            replace(ex, event=replace(event, answer=str(-int(event.answer)))),
        ):
            with self.assertRaises(ValueError):
                verify_action(bad, self.t)

    def test_execution_is_not_order(self):
        event = self.plans[0][1].events[1]
        ref = event.program
        inputs = operands(event)
        _, a, b = ref[0]
        reverse = ((3, b, a),)
        duplicate = ((3, b, b),)
        self.assertEqual(support(self.e, ref, ref, inputs), "reference")
        self.assertTrue(addresses(ref, ref)["ordered"])
        self.assertFalse(addresses(ref, reverse)["ordered"])
        self.assertTrue(addresses(ref, duplicate)["duplicate"])
        self.assertFalse(addresses(ref, ())["binary"])
        for tape in (duplicate, reverse):
            value = self.e.run(tape, inputs)
            self.assertEqual(value.status, "ok")
            self.assertNotEqual(str(value.value), event.answer)

    def test_ordered_vs_display_only_execution(self):
        # Exact executor baselines on the real roots. Neither uses or represents a model.
        display, ordered = [], []
        for condition, plan in self.plans:
            if condition != "familiar":
                continue
            for arm, follow_query in ((display, False), (ordered, True)):
                row = Counter()
                for event in plan.events:
                    if not event.required:
                        continue
                    tape = event.program if follow_query else ((3, 0, 1),)
                    value = self.e.run(tape, operands(event))
                    field = (
                        "forward_supported" if event.program[0][1] == 0 else "reverse_supported"
                    )
                    row[field] += value.status == "ok" and str(value.value) == event.answer
                row["all_four_supported"] = int(sum(row.values()) == 4)
                arm.append(row)
        for key, gain in (
            ("forward_supported", 0),
            ("reverse_supported", 1),
            ("all_four_supported", 1),
        ):
            _, paired = paired_change(display, ordered, "familiar", "marker", key)
            self.assertEqual(paired["n"], 64)
            self.assertEqual(paired["improved"], 64 * gain)
            self.assertEqual(paired["interval"], [gain, gain])
            self.assertTrue(paired["constant_observations"])
        with self.assertRaises(ValueError):
            paired_change(display, ordered[:-1], "familiar", "marker", "reverse_supported")
        with self.assertRaises(ValueError):
            paired_change(display, ordered * 2, "familiar", "marker", "all_four_supported")

    def test_registered_echo_teacher_prefixes(self):
        from scripts.iii_foundation.readout import pairs
        from cahokia.iii.config import SIGN

        ids = set()
        core = 0
        for plan, a, b in pairs(self.c, self.t, self.e):
            ids.add(plan.identity)
            core += len(a.event.answer.lstrip("-")) <= 3
            self.assertEqual(a.x[: a.position + 1], b.x[: b.position + 1])
            self.assertEqual(a.payload[32:], b.payload[32:])
            self.assertNotEqual(a.payload[:32], b.payload[:32])
            for ex in (a, b):
                start = ex.position
                n = sum(ex.mask)
                roles = ex.roles[start : start + n]
                target = ex.event.answer
                self.assertEqual(n, len(target) + 1)
                self.assertEqual(
                    roles,
                    ([SIGN] if target.startswith("-") else [])
                    + list(reversed(range(len(target.lstrip("-")))))
                    + [END],
                )
                self.assertEqual(ex.y[start + n - 1], TURN)
                self.assertEqual(ex.x[start + 1 : start + n], ex.y[start : start + n - 1])
        self.assertEqual((len(ids), core), (64, 40))

    def test_free_prefix_counts(self):
        self.assertEqual(continuation("-1001", "-10", "turn")["first/premature"], 1)
        self.assertEqual(continuation("-1001", "-10", "turn")["reached/2"], 1)
        self.assertEqual(continuation("-1001", "-10", "turn")["reached/1"], 0)
        self.assertEqual(continuation("99", "999", "turn")["first/overrun"], 1)
        self.assertEqual(continuation("123", "113", "turn")["repeated_previous"], 1)
        self.assertEqual(continuation("0", "0", "invalid")["exact"], 0)
        self.assertEqual(continuation("100", "-100", "turn")["first/sign"], 1)
        self.assertEqual(continuation("-1001", "-1001", "turn")["exact/internal_zero"], 1)
        self.assertEqual(continuation("99", "99", "length")["correct/0"], 0)


class Pairing(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.c, cls.t, cls.e = Config.load(), tokenizer(), DecimalEngine()
        cls.start = Cursor(0, 23063, 2096)
        cls.total = 944656384

    def test_full_prospective_block(self):
        v = audit(self.c, self.t, self.e, self.start, self.total, 16)
        self.assertEqual(
            (v["text_targets"], v["event_batches"], v["updates"]), (11534336, 256, 3072)
        )
        self.assertEqual(v["end"], vars(Cursor(0, 25879, 2352)))
        a, b = v["arms"].values()
        self.assertNotEqual(a["work"], b["work"])
        for arm in (a, b):
            labels = arm["labels"]
            self.assertEqual(
                (labels["rows"], labels["routing"], labels["calls"], labels["fields"]),
                (4096, 2560, 512, 2048),
            )
            self.assertEqual(arm["actions"]["results"], 512)
        for d, n in ((1, 16), (2, 32), (3, 16)):
            self.assertEqual(
                [v["modes"][f"depth{d}/mode{k}"] for k in (0, 2, 3)], [2 * n, n, n]
            )
        for key in a["actions"]["counts"]:
            if key.startswith(("depth", "style", "availability")):
                self.assertEqual(a["actions"]["counts"][key], b["actions"]["counts"][key])

    def test_signed_distribution_on_real_training_returns(self):
        from scripts.iii_foundation.__main__ import return_counts

        counts = Counter()
        for i in range(16):
            batch = event_batch(self.c, self.t, self.e, 0, i)
            for ex in batch.examples:
                if ex.position < 0:
                    continue
                row = return_counts(ex.event)
                counts.update(row)
                # Independent whole-prefix overflow and underflow test on decimal suffixes.
                a, b = operands(ex.event)
                if ex.event.program[0][0] == 3:
                    b = -b
                x, y = sorted((abs(a), abs(b)), reverse=True)
                mods = [10**j for j in range(1, 11)]
                self.assertEqual(
                    row["carry"], a * b >= 0 and any(x % m + y % m >= m for m in mods)
                )
                self.assertEqual(row["borrow"], a * b < 0 and any(x % m < y % m for m in mods))
                self.assertEqual(row["width" + str(len(str(abs(a + b))))], 1)
        self.assertEqual(counts["rows"], 128)
        self.assertGreater(
            min(counts[k] for k in ("carry", "borrow", "negative", "positive")), 0
        )

    def test_control_and_random_access(self):
        changed = 0
        for i in range(2096, 2112):
            a, b = matched_batches(self.c, self.t, self.e, i)
            self.assertEqual(a.identity, event_batch(self.c, self.t, self.e, 0, i).identity)
            self.assertEqual(b.identity, matched_batches(self.c, self.t, self.e, i)[1].identity)
            for x, y in zip(a.examples, b.examples, strict=True):
                if x.event.family != "action" or not x.event.required:
                    self.assertEqual(x, replace(y, event=replace(y.event, root=x.event.root)))
                    continue
                self.assertEqual(x.event.clock, y.event.clock)
                self.assertEqual(operands(x.event), operands(y.event))
                self.assertEqual(x.fields[0][1:], y.fields[0][1:])
                self.assertFalse(protected(y.event))
                changed += x.event.text != y.event.text
        self.assertEqual(changed, 8)

    def test_refuse_replay_phase_mismatch_and_overrun(self):
        a, b = matched_batches(self.c, self.t, self.e, 2096)
        for ex in (a.examples[0], b.examples[1]):
            with self.assertRaises(ValueError):
                audit(
                    self.c,
                    self.t,
                    self.e,
                    self.start,
                    self.total,
                    16,
                    periods=1,
                    consumed={example_id(ex)},
                )
        with self.assertRaisesRegex(ValueError, "diagnostic prompt"):
            audit(
                self.c,
                self.t,
                self.e,
                self.start,
                self.total,
                16,
                periods=1,
                forbidden={fingerprint(a.examples[0].event.text)},
            )
        for cursor in (Cursor(0, 0, 0), Cursor(0, 23067, 2097), Cursor(0, 34496, 3136)):
            with self.assertRaises(ValueError):
                audit(self.c, self.t, self.e, cursor, self.total, 16)
