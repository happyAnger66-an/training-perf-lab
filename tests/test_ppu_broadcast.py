"""Check the gradient statistic error and delivery speedups."""
import csv
from pathlib import Path
from runpy import run_path
import tempfile
import unittest

ROOT=Path(__file__).resolve().parents[1]/"experiments/02.49-ppu-dw-broadcast"
M=run_path(str(ROOT/"scripts/analyze.py"))


class BroadcastTests(unittest.TestCase):
    def test_replay(self):
        # Reproduce medians at seed, build and aggregate level.
        with tempfile.TemporaryDirectory() as d:
            dest=Path(d)
            M["analyze"](ROOT/"data",dest)
            for name in ("comparison.csv","runs.csv","parts.csv"):
                self.assertEqual((dest/name).read_bytes(),(ROOT/"reports"/name).read_bytes())
            with (dest/"comparison.csv").open() as f:
                rows=list(csv.DictReader(f))
            self.assertEqual(len(rows),18)
            for r in rows:
                self.assertLess(float(r["worst_error"]),1e-5)
                self.assertAlmostEqual(float(r["vec_speed"]),float(r["torch_us"])/float(r["vec_us"]))
                self.assertEqual(r["vec_gate"],"faster")
                self.assertEqual(r["stage_gate"],"faster")
            with (dest/"parts.csv").open() as f:
                for r in csv.DictReader(f):
                    self.assertEqual(int(r["temp_mib"])*2**20,int(r["o"])*4096*4)
