"""CPU conformance checks on real development definitions, execution and released evidence."""

import contextlib
import io
import json
import runpy
import unittest
from pathlib import Path

from cahokia.campaign import artifact_home
from cahokia.compute.integers import strict_literals
from cahokia.compute.program import ProgramEngine
from cahokia.config import WIDTH
from cahokia.data.events import event
from cahokia.data.tokenizer import load_tokenizer
from cahokia.eval import ii_probes, ii_transfer
from cahokia.eval.ii_exposure import diversity, support
from cahokia.eval.ii_message import permutation
from cahokia.eval.ii_pair import ordered, paired, verify_order
from cahokia.eval.ii_writer import bit_profile, tape, writer_report

ROOT = Path(__file__).resolve().parents[1]
FIGURES = ROOT / "docs/figures"


def evidence(name):
    return json.loads((FIGURES/f"ii-{name}.json").read_bytes())


class ReviewSelection(unittest.TestCase):
    def test_standalone_and_adjacent(self):
        review = runpy.run_path(str(ROOT / "scripts/ii-review.py"))
        parse = review["parse_args"]
        for option in review["EVENT_REVIEWS"]:
            args = parse(["--pin", "broad-24h", "--"+option])
            self.assertTrue(getattr(args, option))
            self.assertEqual(args.depth, [1, 2, 3])
        self.assertEqual(parse(["--language", "--verify-outgoing"]).depth, [2])
        self.assertEqual(parse(["--events", "32"]).depth, [2])
        for line in ("", "--curriculum", "--curriculum --pin first-2m", "--transfer --pin ../bad",
                     "--language --verify-outgoing --depth 1", "--diagnostics --verify-outgoing",
                     "--transfer --events -1", "--messages --depth 1 1", "--numerics --depth 3 1"):
            with self.subTest(line=line), contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                parse(line.split())


class Decision(unittest.TestCase):
    def test_scenario_binding(self):
        records = [dict(identity=ii_transfer.scenario_id(i, cases), cases=cases)
                   for i, cases in enumerate(ii_transfer.scenarios())]
        verify_order(records)
        self.assertEqual(len({r["identity"] for r in records}), 84)
        for invalid in (records[1:], records[::-1], records[:1]+records):
            with self.assertRaises(ValueError):
                verify_order(invalid)
        records[0]["cases"] = dict(reversed(list(records[0]["cases"].items())))
        with self.assertRaises(ValueError):
            verify_order(records)
        with self.assertRaises(ValueError):
            ordered([], "transfer")

    def test_rehearsal_and_zero_support(self):
        data = evidence("pair-532-64622")
        self.assertEqual(data["order"], "legacy-implicit-rehearsal")
        self.assertEqual(data["before"]["evaluator"], data["after"]["evaluator"])
        self.assertEqual(data["panel"]["sha256"], ii_transfer.FROZEN_SHA256)
        for depth in data["depths"].values():
            for family in depth["families"].values():
                for mode, group in family.items():
                    self.assertEqual(group["scenarios"], 28)
                    self.assertEqual("both_joint" in group, mode == "autonomous")
                    for k, effect in group.items():
                        if k == "scenarios":
                            continue
                        same = effect["unchanged_pass"]+effect["unchanged_fail"]
                        self.assertEqual(same+effect["improved"]+effect["regressed"], 28)
                        self.assertEqual(effect["after"]-effect["before"], effect["improved"]-effect["regressed"])
        standard = data["depths"]["2"]
        chain = standard["families"]["chain"]["supplied"]
        self.assertEqual((chain["base_value"]["improved"], chain["base_value"]["regressed"]), (17, 3))
        self.assertTrue(chain["both_value"]["constant_difference"])
        self.assertEqual(chain["both_value"]["unchanged_fail"], 28)
        fields = standard["writer"][1]["original"]
        self.assertEqual(fields["fields"], [33, 33, 29])
        self.assertEqual(fields["matches"], [8, 26, 23])
        self.assertEqual(fields["loss_targets"]["opcode"], 27)
        self.assertEqual(fields["additional_halt_labels"], 16)
        with self.assertRaises(ValueError):
            paired([], [])

    def test_real_program_accounting(self):
        engine = ProgramEngine()
        cases = [event("development", i) for i in range(32)]
        required = [c for c in cases if c.program]
        reference = writer_report(((c, c.program) for c in required), engine)
        self.assertEqual(reference["fields"], [33, 33, 29])
        self.assertEqual(reference["counts"]["halt_matches"], 16)
        self.assertEqual(reference["counts"]["correct_value"], 16)
        # Execute genuine prefixes of the reference tapes, including the empty prefix.
        truncated = writer_report(((c, c.program[:-1]) for c in required), engine)
        self.assertEqual(truncated["counts"]["premature_halt"], 16)
        self.assertEqual(truncated["counts"]["invalid"], sum(len(c.program) == 1 for c in required))
        with self.assertRaises(ValueError):
            tape([(9, 0, 0)])

    def test_exposure(self):
        old = evidence("curriculum")
        prospective = evidence("prospective")["prospective"]
        self.assertEqual((prospective["all"]["programs"], prospective["all"]["calls"], prospective["rejected"]),
                         (old["programs"], old["verified_calls"], old["rejected_candidate_pairs"]))
        actual = evidence("exposure-65551")["actual"]
        for row in actual:
            all_rows = row["all"]
            self.assertEqual(all_rows["rows"], row["checkpoint"]["next_event_cursor"]+17*16)
            self.assertEqual(sum(all_rows["lengths"].values()), all_rows["calls"])
            self.assertEqual(sum(row["required_by_schedule"]["canonical"].values()), row["canonical_returns"]["n"])
            self.assertAlmostEqual(sum(all_rows["by_slot"]["0"].values()), all_rows["calls"])
        initial = [event("train", i) for i in range(16)]*17 + [event("train", i) for i in range(16, 432)]
        self.assertEqual(diversity(initial)["programs"], actual[0]["all"]["programs"])
        self.assertEqual(support(initial), actual[0]["support"])
        day = actual[1]
        self.assertEqual(day["probe_values"]["seen"], 80)
        self.assertEqual(day["references"]["sign_mismatches"][15:], [0]*17)
        self.assertEqual(day["support"]["chain/edit"]["unsupported"], 28)
        self.assertEqual(actual[-1]["mixed"]["programs"], 98)
        movement = evidence("movement-64634")
        self.assertEqual(movement[0]["start_digest"], day["checkpoint"]["state_digest"])
        self.assertEqual(movement[1]["end_digest"], actual[2]["checkpoint"]["state_digest"])
        self.assertTrue(all(group["displacement_l2"] > 0 for r in movement for group in r["groups"].values()))

    def test_interventions(self):
        indices = permutation(WIDTH)
        self.assertEqual(sorted(indices), list(range(WIDTH)))
        self.assertTrue(all(i != j for i, j in enumerate(indices)))
        engine = ProgramEngine()
        for family, _, pair in ii_probes.numbers():
            a, b = [engine.run(c.program, strict_literals(c.text)) for c in pair]
            self.assertEqual(a.features()[32:], b.features()[32:])
            if family == "equivalent":
                self.assertEqual(a.features(), b.features())
                self.assertNotEqual(pair[0].program, pair[1].program)
            elif family == "low_bit":
                self.assertEqual(sum(x != y for x, y in zip(a.features(), b.features())), 1)
            elif family == "sign":
                self.assertEqual(a.value, -b.value)
            else:
                self.assertEqual(abs(a.value-b.value), 1)
        sample = [(c.family, int(c.answer)) for _, _, pair in ii_probes.numbers() for c in pair]
        self.assertEqual(bit_profile(sample)["sign_mismatches"][15:], [0]*17)
        self.assertEqual(ii_probes.digits("30", "-30")["sign_errors"], 1)
        self.assertEqual(ii_probes.digits("30.", "30")["integer"], 0)

    def test_local_frozen_panels(self):
        path = artifact_home() / "data/broad-v1/tokenizer.json"
        if not path.is_file():
            self.skipTest("requires local campaign tokenizer")
        engine = ProgramEngine()
        tokenizer = load_tokenizer(path)
        data = evidence("prospective")
        self.assertEqual(ii_transfer.identity(tokenizer, engine), data["transfer"])
        audit = ii_probes.frozen(tokenizer, engine)
        self.assertEqual(audit, data["exploratory"])
        self.assertEqual(2*audit["bag_best_call"], audit["binding_cases"])
        self.assertEqual(2*audit["bag_best_opcode"], audit["binding_calls"])
