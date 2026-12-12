import unittest

from cahokia.eval.restart import compatible_evaluators, evaluator_identity


class RestartIdentityTest(unittest.TestCase):
    def test_source_identity_is_independent_of_repository_provenance(self):
        before = evaluator_identity("a", False, "0.32.5")
        after = evaluator_identity("b", True, "0.32.5")
        self.assertTrue(compatible_evaluators(before, after))
        self.assertFalse(compatible_evaluators(before, dict(after, mlx="other")))
        self.assertFalse(compatible_evaluators(before, dict(after, python="other")))
        for source in before["sources_sha256"]:
            with self.subTest(source=source):
                changed = {**after["sources_sha256"], source: "changed"}
                self.assertFalse(compatible_evaluators(before, dict(after, sources_sha256=changed)))

    def test_legacy_evidence_requires_exact_match(self):
        legacy = {"commit": "a", "dirty": False}
        self.assertTrue(compatible_evaluators(legacy, legacy.copy()))
        self.assertFalse(compatible_evaluators(legacy, dict(legacy, commit="b")))
        self.assertFalse(compatible_evaluators(legacy, evaluator_identity("a", False, "0.32.5")))
