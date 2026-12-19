from pathlib import Path
import subprocess
import sys
import unittest

from src.units import seconds_for_flops

ROOT = Path(__file__).resolve().parents[1]


class ArchiveTests(unittest.TestCase):
    def test_seconds(self):
        self.assertAlmostEqual(seconds_for_flops(10**15, 746), 1.34048, places=5)
        self.assertAlmostEqual(seconds_for_flops(10**12, 746), 0.00134048, places=8)
        self.assertAlmostEqual(seconds_for_flops(10**15, 637.3), 1000/637.3)

    def test_report(self):
        output = subprocess.check_output([sys.executable, ROOT / "scripts/compare_h200.py"])
        report = ROOT / "experiments/02-roofline/reports/h200-comparison.md"
        self.assertEqual(output, report.read_bytes())
