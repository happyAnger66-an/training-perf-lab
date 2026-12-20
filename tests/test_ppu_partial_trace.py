"""Check the trace attribution, per-call counts and event comparisons."""
import csv
from pathlib import Path
from runpy import run_path
import tempfile
import unittest

ROOT=Path(__file__).resolve().parents[1]/"experiments/02.41-ppu-partial-trace"
M=run_path(str(ROOT/"scripts/analyze.py"))


class PartialTraceTests(unittest.TestCase):
    def test_replay(self):
        # Verify real kernel counts, A/B attribution and timing agreement.
        with tempfile.TemporaryDirectory() as d:
            dest=Path(d)
            M["analyze"](ROOT/"data",dest)
            for name in ("summary.csv","calls.csv","attribution.csv"):
                self.assertEqual((dest/name).read_bytes(),(ROOT/"reports"/name).read_bytes())
            with (dest/"calls.csv").open() as f:
                self.assertEqual(len(list(csv.DictReader(f))),576)
            with (dest/"attribution.csv").open() as f:
                self.assertTrue(all(r["passes"]=="True" for r in csv.DictReader(f)))
            with (dest/"summary.csv").open() as f:
                self.assertLess(max(abs(float(r["span_error"])) for r in csv.DictReader(f)
                                    if r["tag"]=="both"),.05)

    def test_plot(self):
        # Check the generated chart and the number of relative throughput labels.
        from xml.etree import ElementTree
        svg=run_path(str(ROOT/"scripts/plot.py"))["render"](ROOT/"reports/summary.csv")
        ElementTree.fromstring(svg)
        self.assertEqual(svg.count("×"),8)
        self.assertEqual(svg,(ROOT/"reports/stages.svg").read_text())
