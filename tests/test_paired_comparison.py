import math
import unittest

from cahokia.eval.confirmation import paired


class PairedComparisonTest(unittest.TestCase):
    def test_repository_weights_and_denominators(self):
        a = [dict(document_id=k, domain="code", targets=10, utf8_bytes=n, loss_nats=10 * math.log(2))
             for k, n in enumerate((100, 200))]
        b = [dict(row, loss_nats=bits * math.log(2)) for row, bits in zip(a, (9, 12), strict=True)]
        comparison = paired(a, b, confirmation=True)
        self.assertAlmostEqual(comparison["pooled"], 1 / 300)
        self.assertAlmostEqual(comparison["equal_repo"], 0)
        self.assertEqual(comparison["improved"], 1)
        with self.assertRaises(ValueError):
            paired(a, b[::-1], confirmation=True)
        with self.assertRaises(ValueError):
            paired(a, [b[0], dict(b[1], targets=11)], confirmation=True)
