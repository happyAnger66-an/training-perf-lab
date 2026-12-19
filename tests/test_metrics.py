import unittest
from src.metrics import summarize


class TestMetrics(unittest.TestCase):
    def test_units(self):
        result = summarize(1000, 1000, 1000, 2, [1, 3])
        self.assertEqual(result["tflops"], 1)
        self.assertAlmostEqual(result["ideal_flops_per_byte"], 1000 / 3)

    def test_p90(self):
        self.assertEqual(summarize(1, 2, 3, 4, range(10, 0, -1))["p90_ms"], 9)

    def test_invalid(self):
        for times in ([], [0], [-1]):
            with self.assertRaises(ValueError):
                summarize(1, 1, 1, 2, times)
