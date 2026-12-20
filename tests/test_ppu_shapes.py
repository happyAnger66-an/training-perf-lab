"""Validate shape coverage, throughput units and exact archive replay."""
import csv
from pathlib import Path
from runpy import run_path
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1] / "experiments/02.14-ppu-shapes"


class ShapeTests(unittest.TestCase):
    def test_coverage(self):
        with (ROOT/"reports/comparison.csv").open() as f:
            rows = list(csv.DictReader(f))
        values = {128,256,512,1024,2048,4096,8192}
        self.assertEqual(len(rows),13)
        self.assertEqual({(int(r["m"]),int(r["k"])) for r in rows},
                         {(4096,v) for v in values} | {(v,4096) for v in values})
        for r in rows:
            self.assertEqual(int(r["n"]),4096)
            flop = 2*int(r["m"])*int(r["n"])*int(r["k"])
            for label in ("s5","p5","blas"):
                self.assertAlmostEqual(float(r[label]),flop/float(r[label+"_us"])/1e6,places=3)
            self.assertAlmostEqual(float(r["ratio"]),float(r["p5"])/float(r["s5"]),places=5)

    def test_replay(self):
        with tempfile.TemporaryDirectory() as d:
            dest = Path(d)
            run_path(str(ROOT/"scripts/analyze.py"))["analyze"](ROOT/"data", dest)
            for name in ("comparison.csv","seeds.csv"):
                self.assertEqual((dest/name).read_bytes(), (ROOT/"reports"/name).read_bytes())

    def test_gate(self):
        gate = run_path(str(ROOT/"scripts/analyze.py"))["classify"]
        self.assertEqual(gate(1.03,1.05,[1.01,1.05,1.03,1.07]),"faster")
        self.assertEqual(gate(1.03,1.05,[0.99,1.07,1.03,1.07]),"inconclusive")
        self.assertEqual(gate(1.02,1.05,[1.01,1.03,1.03,1.07]),"inconclusive")
        self.assertEqual(gate(0.93,0.96,[0.93]*4),"slower")

    def test_plot(self):
        from xml.etree import ElementTree
        with tempfile.TemporaryDirectory() as d:
            out = Path(d)/"shapes.svg"
            run_path(str(ROOT/"scripts/plot.py"))["plot"](ROOT/"reports/comparison.csv",out)
            ElementTree.parse(out)
            self.assertEqual(out.read_bytes(), (ROOT/"figures/shapes.svg").read_bytes())
