"""Public exclusion and one-use tests. Never request or generate final material."""

from pathlib import Path
import tempfile
import unittest

from cahokia.compute.decimal import DecimalEngine
from cahokia.data.mixture import signature
from cahokia.iii.admission import authorize_shape
from cahokia.iii.artifacts import write_json, sign
from cahokia.iii.batch import group
from cahokia.iii.config import Config, fingerprint
from cahokia.iii.custody import Exclusions, commitment, documents, spend, verify_use
from cahokia.iii.events import scenario
from cahokia.iii.protocol import Review, panel
from cahokia.iii.sources import catalog, group_digest
from tests.iii.support import tokenizer, source_catalog, vocabulary_documents


class Custody(unittest.TestCase):
    def test_no_diagnostic_or_update(self):
        config = Config.load()
        review = Review(split="protected")
        self.assertFalse(review.eligible)
        self.assertNotEqual(review.identity, Review(split="transfer").identity)
        authorize_shape("final", 10, 0)
        with self.assertRaises(ValueError):
            authorize_shape("final", 10, 1)
        for kw in (dict(roots=16), dict(depth=1), dict(message="zero")):
            with self.assertRaises(ValueError):
                Review(split="protected", **kw)
        engine = DecimalEngine()
        with self.assertRaises(PermissionError):
            panel(config, tokenizer(), engine, review)
        with self.assertRaises(ValueError):
            group(config, tokenizer(), engine, review.split, "echo", 0)
        with self.assertRaises(ValueError):
            scenario(config.seed, review.split, "copy", 0)

    def test_one_use(self):
        plan = sign(dict(request=dict(action="final")))
        approval = sign(dict(decision=plan["identity"]))
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            with self.assertRaises(FileNotFoundError):
                verify_use(path, plan)
            with self.assertRaises(ValueError):
                spend(path, plan, sign(dict(decision=fingerprint("other"))))
            dest = path / "authorizations" / (approval["decision"] + ".json")
            write_json(dest, approval)
            spend(path, plan, approval)
            verify_use(path, plan)
            with self.assertRaises(FileExistsError):
                spend(path, plan, approval)
            dest.unlink()
            with self.assertRaises(FileNotFoundError):
                verify_use(path, plan)

    def test_disjoint_from_public_comparisons(self):
        blocked = Exclusions()
        c = Config.load()
        for family in ("echo", "action", "copy"):
            for i in range(64):
                events = scenario(c.seed, "transfer", family, i)
                blocked.include(events)
                self.assertTrue(blocked.collides(events))
        self.assertEqual(len(blocked.pairs), 62)
        self.assertFalse(blocked.collides(scenario(c.seed, "development", "action", 0)))
        self.assertGreater(len(blocked.numbers), 128)

    def test_language_exclusions(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp) / "source"
            source_catalog(folder)
            spec = catalog(folder)
            reference = fingerprint("development")
            with self.assertRaises(PermissionError):
                commitment(spec, reference)
            spec["final_commitment"] = fingerprint("public validation only")
            dest = folder / "catalog.json"
            write_json(dest, spec, replace=True)
            with self.assertRaisesRegex(ValueError, "exclusions"):
                catalog(folder)
            x = spec["exclude"]
            rows = []
            for i, text in enumerate(vocabulary_documents()[:24]):
                for domain in spec["mix"]:
                    key = f"{domain}/{i}"
                    body = (
                        "def tokens():\n    return " + repr(text.split()[:120]) + "\n"
                        if domain == "python"
                        else text[-600:]
                    )
                    rows.append(
                        dict(
                            id=i,
                            text=body,
                            group=key,
                            domain=domain,
                            generated=False,
                            license="mit",
                            uri="public",
                            revision="1",
                        )
                    )
                    x["groups"].append(group_digest(key))
                    digest, anchors = signature(body)
                    x["documents"].append(digest.hex())
                    x["anchors"].extend(a.hex() for a in anchors)
            write_json(dest, spec, replace=True)
            self.assertEqual(commitment(catalog(folder), reference)["presentations"], 5696)
            ticks = []

            def tick():
                ticks.append(1)

            selected = list(documents(tokenizer(), spec, rows, tick))
            self.assertEqual(len(selected), 48)
            self.assertEqual(len(ticks), 48)
            for key in ("groups", "documents", "anchors"):
                with self.assertRaisesRegex(ValueError, "unprotected"):
                    list(documents(tokenizer(), dict(spec, exclude={**x, key: []}), rows, tick))
            with self.assertRaises(ValueError):
                list(documents(tokenizer(), spec, rows[:-1] + [rows[0]], tick))
            with self.assertRaises(ValueError):
                list(documents(tokenizer(), spec, rows[1:], tick))
