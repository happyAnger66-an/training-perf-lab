"""Check the fourth-update ablations, ratio orientation and offline reconstruction."""
import csv
from pathlib import Path
from runpy import run_path
import tempfile
import unittest

ROOT=Path(__file__).resolve().parents[1]/"experiments/02.37-ppu-dw-merge"
M=run_path(str(ROOT/"scripts/analyze.py"))


class MergeTests(unittest.TestCase):
    def test_replay(self):
        # Reproduce medians at seed, build and aggregate level.
        with tempfile.TemporaryDirectory() as d:
            dest=Path(d)
            M["analyze"](ROOT/"data",dest)
            for name in ("comparison.csv","runs.csv"):
                self.assertEqual((dest/name).read_bytes(),(ROOT/"reports"/name).read_bytes())
            with (dest/"comparison.csv").open() as f:
                rows=list(csv.DictReader(f))
            self.assertEqual(len(rows),3)
            for x in rows:
                self.assertAlmostEqual(float(x["direct_over_fused"]),
                                       float(x["direct_over_split"])*float(x["split_over_fused"]))
                self.assertEqual(x["direct_over_fused_gate"],"faster")
                self.assertEqual(x["direct_over_split_gate"],"inconclusive")
