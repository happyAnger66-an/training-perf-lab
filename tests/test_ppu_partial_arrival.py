"""Check the producer release, partial-update completion and paired speedups."""
import csv
from pathlib import Path
from runpy import run_path
import tempfile
import unittest

ROOT=Path(__file__).resolve().parents[1]/"experiments/02.42-ppu-partial-arrival"
M=run_path(str(ROOT/"scripts/analyze.py"))


class PartialArrivalTests(unittest.TestCase):
    def test_replay(self):
        # Reproduce medians at seed, build and aggregate level.
        with tempfile.TemporaryDirectory() as d:
            dest=Path(d)
            M["analyze"](ROOT/"data",dest)
            for name in ("comparison.csv","events.csv"):
                self.assertEqual((dest/name).read_bytes(),(ROOT/"reports"/name).read_bytes())
            with (dest/"comparison.csv").open() as f:
                rows=list(csv.DictReader(f))
            self.assertEqual(len(rows),6)
            for r in rows:
                self.assertGreater(float(r["p4_saved_g4"]),0)
                self.assertLess(float(r["p4_saved_tail"]),0)
                self.assertEqual(r["arrival_speed_gate"],"faster")
                self.assertEqual(r["early_speed_gate"],"faster")
                self.assertAlmostEqual(float(r["arrival_speed"]),float(r["p1_us"])/float(r["p4_us"]))
