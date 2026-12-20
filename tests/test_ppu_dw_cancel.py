"""Test cancellation controls and independent reference reconstruction."""
from pathlib import Path
from runpy import run_path
import tempfile
import unittest
import xml.etree.ElementTree as ET

ROOT=Path(__file__).resolve().parents[1]/"experiments/02.33-ppu-dw-cancel"
M=run_path(str(ROOT/"scripts/analyze.py"))


class CancellationTests(unittest.TestCase):
    def test_ratio(self):
        # Verify exact cancellation and reject a mismatched third contribution.
        self.assertAlmostEqual(M["cancellation"]([[1,2,-1,-1.5]]),.5/5.5)
        with self.assertRaises(ValueError):
            M["cancellation"]([[1,2,-.9,-1.5]])

    def test_replay(self):
        # Both the pressure-test residual and output errors are reproduced.
        with tempfile.TemporaryDirectory() as d:
            dest=Path(d)
            M["analyze"](ROOT/"data",dest)
            for name in ("comparison.csv","runs.csv","residual.csv"):
                self.assertEqual((dest/name).read_bytes(),(ROOT/"reports"/name).read_bytes())
            ET.parse(ROOT/"reports/cancellation.svg")
