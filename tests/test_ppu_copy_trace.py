"""Replay both direct-layout profiles and validate byte counts and overlap."""
from pathlib import Path
from runpy import run_path
import tempfile
import unittest

ROOT=Path(__file__).resolve().parents[1]/"experiments/02.25-ppu-copy-trace"
M=run_path(str(ROOT/"scripts/analyze.py"))


class CopyTraceTests(unittest.TestCase):
    def test_payload(self):
        # Saved X is ready before the producer starts, while g waits for all G.
        for path,seed in (("measure",42),("replicate",142)):
            data=M["parse"](ROOT/"data"/path,seed)
            for t,l in M["SHAPES"]:
                for row in data[t,l,"stage_x"]:
                    self.assertEqual(row["nbytes"],8*t*4096)
                    self.assertLessEqual(row["overlap_pct"],100.0001)
                    self.assertEqual(row["exposed_copy_us"],0)
                for row in data[t,l,"g"]:
                    self.assertAlmostEqual(row["copy_us"],row["exposed_copy_us"])

    def test_replay(self):
        # Reconstruct all aggregate tables from the archived snapshots.
        with tempfile.TemporaryDirectory() as d:
            dest=Path(d)
            M["analyze"](ROOT/"data",dest)
            for name in ("calls.csv","comparison.csv","summary.csv"):
                self.assertEqual((dest/name).read_bytes(),(ROOT/"reports"/name).read_bytes())
