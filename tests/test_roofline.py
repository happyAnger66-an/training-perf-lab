import unittest
from src.roofline import estimate


class TestRoofline(unittest.TestCase):
    def test_compute(self):
        self.assertEqual(estimate(300, 300, 300, 4, 50), (100, 50, 1.08))

    def test_bandwidth(self):
        intensity, rate, us = estimate(64, 4096, 4096, 3, 800)
        self.assertAlmostEqual(intensity, 64 / (1 + 128 / 4096))
        self.assertAlmostEqual(rate, 3 * intensity)
        self.assertAlmostEqual(us, 2 * (4096**2 + 128 * 4096) / 3e6)

    def test_invalid(self):
        with self.assertRaises(ValueError):
            estimate(1, 1, 1, 0, 10)
