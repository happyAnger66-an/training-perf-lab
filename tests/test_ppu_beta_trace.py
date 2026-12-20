import csv
from pathlib import Path
from runpy import run_path
import tempfile
import unittest

ROOT=Path(__file__).resolve().parents[1]/"experiments/02.19-ppu-beta-trace"


class BetaTraceTests(unittest.TestCase):
    def test_replay(self):
        with tempfile.TemporaryDirectory() as d:
            dest=Path(d)
            run_path(str(ROOT/"scripts/analyze.py"))["analyze"](ROOT/"data",dest)
            for name in ("paths.csv","events.csv","cost.csv"):
                self.assertEqual((dest/name).read_bytes(),(ROOT/"reports"/name).read_bytes())
            with (dest/"paths.csv").open() as f:
                rows=list(csv.DictReader(f))
            self.assertEqual(len(rows),36)
            for row in rows:
                self.assertGreater(int(row["kernels"]),0)
                self.assertGreater(float(row["device_us"]),0)

    def test_plot(self):
        from xml.etree import ElementTree
        with tempfile.TemporaryDirectory() as d:
            dest=Path(d)/"trace.svg"
            run_path(str(ROOT/"scripts/plot.py"))["plot"](ROOT/"reports/events.csv",dest)
            ElementTree.parse(dest)
            self.assertEqual(dest.read_bytes(),(ROOT/"figures/trace.svg").read_bytes())
