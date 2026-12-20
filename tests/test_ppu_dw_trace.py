"""Verify cast profile composition and attribution on both builds."""
import csv
from pathlib import Path
from runpy import run_path
import tempfile
import unittest

ROOT=Path(__file__).resolve().parents[1]/"experiments/02.35-ppu-dw-trace"
M=run_path(str(ROOT/"scripts/analyze.py"))


class DWTraceTests(unittest.TestCase):
    def test_replay(self):
        # Each measured span contains every kernel and all intervening gaps.
        with tempfile.TemporaryDirectory() as d:
            dest=Path(d)
            M["analyze"](ROOT/"data",dest)
            for name in ("calls.csv","summary.csv","attribution.csv"):
                self.assertEqual((dest/name).read_bytes(),(ROOT/"reports"/name).read_bytes())
            with (dest/"calls.csv").open() as f:
                rows=list(csv.DictReader(f))
            self.assertEqual(len(rows),288)
            for x in rows:
                self.assertAlmostEqual(float(x["sum_us"]),float(x["gemm_us"])+float(x["cast_us"]))
                self.assertGreaterEqual(float(x["span_us"])+1e-5,float(x["sum_us"]))
