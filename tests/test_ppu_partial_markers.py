"""Check the trace attribution, per-call counts and event comparisons."""
import csv
from pathlib import Path
from runpy import run_path
import tempfile
import unittest

ROOT=Path(__file__).resolve().parents[1]/"experiments/02.44-ppu-partial-markers"
M=run_path(str(ROOT/"scripts/analyze.py"))


class MarkerPairTests(unittest.TestCase):
    def test_replay(self):
        # Verify real kernel counts, A/B attribution and timing agreement.
        with tempfile.TemporaryDirectory() as d:
            dest=Path(d)
            M["analyze"](ROOT/"data",dest)
            for name in ("summary.csv","calls.csv","attribution.csv","sensitivity.csv"):
                self.assertEqual((dest/name).read_bytes(),(ROOT/"reports"/name).read_bytes())
            with (dest/"calls.csv").open() as f:
                self.assertEqual(len(list(csv.DictReader(f))),576)
            with (dest/"attribution.csv").open() as f:
                rows=list(csv.DictReader(f))
                self.assertEqual(sum(r["strong"]=="True" for r in rows),15)
            with (dest/"calls.csv").open() as f:
                for r in csv.DictReader(f):
                    self.assertAlmostEqual(float(r["k_tail"])-float(r["tail"]),float(r["paired"]),places=5)
            with (dest/"summary.csv").open() as f:
                self.assertEqual(sum(r["flagged"]=="True" for r in csv.DictReader(f)),1)

    def test_figure(self):
        # Ensure the generated plot is well-formed and uses the archived timing data.
        from xml.etree import ElementTree
        plot=run_path(str(ROOT/"scripts/plot.py"))
        svg=plot["render"](ROOT/"reports/calls.csv")
        ElementTree.fromstring(svg)
        self.assertEqual(svg,(ROOT/"reports/paired.svg").read_text())

    def test_boundary_sensitivity(self):
        # A small median shift can coexist with two long first-call boundaries.
        with (ROOT/"reports/sensitivity.csv").open() as f:
            rows=list(csv.DictReader(f))
        self.assertEqual(len(rows),2)
        for r in rows:
            self.assertEqual(r["call"],"1")
            self.assertGreater(float(r["envelope"]),6000)
            self.assertLess(abs(float(r["paired_all"])-float(r["paired_trimmed"])),.21)
