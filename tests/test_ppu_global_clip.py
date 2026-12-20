"""Check the gradient statistic error and delivery speedups."""
import csv
from pathlib import Path
from runpy import run_path
import tempfile
import unittest

ROOT=Path(__file__).resolve().parents[1]/"experiments/02.51-ppu-dw-global-clip"
M=run_path(str(ROOT/"scripts/analyze.py"))


class GlobalClipTests(unittest.TestCase):
    def test_replay(self):
        # Reproduce medians at seed, build and aggregate level.
        with tempfile.TemporaryDirectory() as d:
            dest=Path(d)
            M["analyze"](ROOT/"data",dest)
            for name in ("comparison.csv","runs.csv"):
                self.assertEqual((dest/name).read_bytes(),(ROOT/"reports"/name).read_bytes())
            with (dest/"comparison.csv").open() as f:
                rows=list(csv.DictReader(f))
            self.assertEqual(len(rows),8)
            for r in rows:
                self.assertEqual(int(r["p"])*int(r["width"]),8192)
                self.assertLess(float(r["worst_error"]),1e-5)
                self.assertEqual(r["changed"],"0")
                self.assertEqual(r["flat_gate"],"slower")
                self.assertAlmostEqual(float(r["loop_speed"]),float(r["loop_us"])/float(r["table_us"]))
                if r["p"]=="64":
                    self.assertGreater(float(r["local_norm"]),4*8192)
                    self.assertEqual(r["loop_gate"],"faster")
