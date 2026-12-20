"""Test conditional latency tails, preserved ordering and archive replay."""
import csv
from pathlib import Path
from runpy import run_path
import tempfile
import unittest
import xml.etree.ElementTree as ET

ROOT=Path(__file__).resolve().parents[1]/"experiments/02.31-ppu-submit"
M=run_path(str(ROOT/"scripts/analyze.py"))


class SubmitTests(unittest.TestCase):
    def test_nearest_rank(self):
        # p95 of 32 samples is the 31st sorted sample.
        self.assertEqual(M["p95"](list(range(32,0,-1))),31)

    def test_replay(self):
        # Explicitly ordered variants must never run G2 before ReLU ends.
        with tempfile.TemporaryDirectory() as d:
            dest=Path(d)
            M["analyze"](ROOT/"data",dest)
            for name in ("comparison.csv","groups.csv","order.csv","calls.csv"):
                self.assertEqual((dest/name).read_bytes(),(ROOT/"reports"/name).read_bytes())
            with (dest/"groups.csv").open() as f:
                rows=list(csv.DictReader(f))
            self.assertEqual(len(rows),32)
            for x in rows:
                self.assertEqual(sum(int(x[k]) for k in ("g2","relu","ties")),32)
                if x["mode"] in ("same","fence"):
                    self.assertEqual(int(x["relu"]),32)
            ET.parse(ROOT/"reports/order.svg")
