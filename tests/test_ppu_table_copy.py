"""Check the gradient statistic error and delivery speedups."""
import csv
from pathlib import Path
from runpy import run_path
import tempfile
import unittest

ROOT=Path(__file__).resolve().parents[1]/"experiments/02.53-ppu-dw-table-copy"
M=run_path(str(ROOT/"scripts/analyze.py"))


class TableCopyTests(unittest.TestCase):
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
                self.assertLess(float(r["worst_error"]),1e-5)
                self.assertEqual(r["changed"],"0")
                self.assertEqual(r["u1_gate"],"inconclusive")
                for m in ("args","u2","u4"):
                    self.assertEqual(r[m+"_gate"],"faster")
                    self.assertAlmostEqual(float(r[m+"_speed"]),float(r["table_us"])/float(r[m+"_us"]))
