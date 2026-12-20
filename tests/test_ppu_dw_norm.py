"""Check the gradient statistic error and delivery speedups."""
import csv
from pathlib import Path
from runpy import run_path
import tempfile
import unittest

ROOT=Path(__file__).resolve().parents[1]/"experiments/02.45-ppu-dw-norm"
M=run_path(str(ROOT/"scripts/analyze.py"))


class NormTests(unittest.TestCase):
    def test_replay(self):
        # Reproduce medians at seed, build and aggregate level.
        with tempfile.TemporaryDirectory() as d:
            dest=Path(d)
            M["analyze"](ROOT/"data",dest)
            for name in ("comparison.csv","runs.csv"):
                self.assertEqual((dest/name).read_bytes(),(ROOT/"reports"/name).read_bytes())
            with (dest/"comparison.csv").open() as f:
                rows=list(csv.DictReader(f))
            self.assertEqual(len(rows),18)
            for r in rows:
                self.assertLess(float(r["worst_norm_error"]),1e-5)
                self.assertAlmostEqual(float(r["torch_speed"]),float(r["torch_us"])/float(r["fused_us"]))
                self.assertEqual(r["torch_gate"],"faster")
                self.assertEqual(r["split_gate"],"faster")
