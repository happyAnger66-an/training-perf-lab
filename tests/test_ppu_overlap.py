"""Validate disjoint intervals, join dependencies and producer reductions."""
from pathlib import Path
from runpy import run_path
import tempfile
import unittest
import xml.etree.ElementTree as ET

ROOT=Path(__file__).resolve().parents[1]/"experiments/02.23-ppu-overlap"
M=run_path(str(ROOT/"scripts/analyze.py"))


class OverlapTests(unittest.TestCase):
    def test_intersections(self):
        # The same consumer kernel can span two separate producer intervals.
        self.assertEqual(M["overlap"]([dict(start=0,us=3),dict(start=5,us=4)],
                                     [dict(start=1,us=6)]),4)

    def test_decomposition(self):
        # Reduction paths must account for both types of gaps.
        runs=M["parse"](ROOT/"data/measure",42)
        for (t,l,mode),calls in runs.items():
            for a,b,n in calls:
                v=M["decompose"](a,b,n)
                self.assertAlmostEqual(v["prod_us"],v["between_us"]+v["within_us"]+v["active_us"])
                self.assertEqual(n,2 if (t,l)==(128,8192) else 1)
                if mode in ("serial","pack"):
                    self.assertEqual(v["dw_overlap"]+v["copy_overlap"],0)

    def test_replay(self):
        # Regenerate all CSV files from the sanitized device traces.
        with tempfile.TemporaryDirectory() as d:
            dest=Path(d)
            M["analyze"](ROOT/"data",dest)
            for name in ("calls.csv","summary.csv","delta.csv"):
                self.assertEqual((dest/name).read_bytes(),(ROOT/"reports"/name).read_bytes())
            ET.parse(ROOT/"reports/trace.svg")
