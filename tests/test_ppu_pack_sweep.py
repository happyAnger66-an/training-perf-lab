"""Check the gradient statistic error and delivery speedups."""
import csv
from pathlib import Path
from runpy import run_path
import tempfile
import unittest

ROOT=Path(__file__).resolve().parents[1]/"experiments/02.57-ppu-dw-pack-sweep"
M=run_path(str(ROOT/"scripts/analyze.py"))


class SharedSweepTests(unittest.TestCase):
    def test_replay(self):
        # Reproduce medians at seed, build and aggregate level.
        with tempfile.TemporaryDirectory() as d:
            dest=Path(d)
            M["analyze"](ROOT/"data",dest)
            for name in ("comparison.csv","runs.csv"):
                self.assertEqual((dest/name).read_bytes(),(ROOT/"reports"/name).read_bytes())
            with (dest/"comparison.csv").open() as f:
                rows=list(csv.DictReader(f))
            self.assertEqual(len(rows),40)
            for r in rows:
                self.assertEqual(int(r["p"])*int(r["width"]),8192)
                self.assertLess(float(r["worst_error"]),1e-5)
                self.assertEqual(r["changed"],"0")
                self.assertAlmostEqual(float(r["split_speed"]),float(r["split_us"])/float(r["pack_us"]))

    def test_plot(self):
        # Both the projection-only and complete-path grids must show all sampled shapes.
        from xml.etree import ElementTree
        plot=run_path(str(ROOT/"scripts/plot.py"))
        svg=plot["render"](ROOT/"reports/comparison.csv")
        ElementTree.fromstring(svg)
        self.assertEqual(svg.count("×"),40)
        self.assertEqual(svg,(ROOT/"reports/sweep.svg").read_text())
