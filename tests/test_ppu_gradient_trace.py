"""Check dependency-aware tracing of the last gradient kernels."""
import csv
from pathlib import Path
from runpy import run_path
import tempfile
import unittest
import xml.etree.ElementTree as ET

ROOT=Path(__file__).resolve().parents[1]/"experiments/02.28-ppu-gradient-trace"
M=run_path(str(ROOT/"scripts/analyze.py"))


class TraceTests(unittest.TestCase):
    def test_replay(self):
        # Every raw call must decompose into a union of intervals plus gaps.
        with tempfile.TemporaryDirectory() as d:
            dest=Path(d)
            M["analyze"](ROOT/"data",dest)
            for n in ("calls.csv","summary.csv","paired.csv"):
                self.assertEqual((dest/n).read_bytes(),(ROOT/"reports"/n).read_bytes())
            with (dest/"calls.csv").open() as f:
                rows=list(csv.DictReader(f))
            self.assertEqual(len(rows),288)
            for x in rows:
                self.assertAlmostEqual(float(x["tail_us"]),
                    float(x["dx_us"])+float(x["dw_us"])-float(x["overlap_us"])+float(x["neither_us"]),places=5)
                if not x["mode"].endswith("fork"):
                    self.assertEqual(float(x["overlap_us"]),0)
            ET.parse(ROOT/"reports/tail.svg")
