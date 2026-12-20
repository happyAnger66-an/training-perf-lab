"""Verify exact replay, resource controls and comparisons."""
import csv
import tempfile
import unittest
from pathlib import Path
from runpy import run_path

ROOT = Path(__file__).resolve().parents[1] / "experiments/02.11-ppu-residency"


class ResidencyTests(unittest.TestCase):
    def test_replay(self):
        with tempfile.TemporaryDirectory() as d:
            out = Path(d) / "summary.csv"
            run_path(str(ROOT / "scripts/analyze.py"))["analyze"](ROOT / "data", out)
            self.assertEqual(out.read_bytes(), (ROOT / "reports/summary.csv").read_bytes())

    def test_controls(self):
        with (ROOT / "reports/summary.csv").open() as f:
            rows = {r["case"]: r for r in csv.DictReader(f)}
        for a, b in [("s3eq", "s4"), ("s5eq", "s7"), ("s6eq", "s7"), ("s5mid", "s6")]:
            self.assertEqual(rows[a]["total_B"], rows[b]["total_B"])
        for key, row in rows.items():
            base = rows[key[:2]]
            self.assertEqual(row["static_B"], base["static_B"])
            self.assertAlmostEqual(float(row["tflops"]), 137.438953472 / float(row["ms"]), places=3)
            self.assertAlmostEqual(float(row["ratio"]), float(base["ms"])/float(row["ms"]), places=5)
