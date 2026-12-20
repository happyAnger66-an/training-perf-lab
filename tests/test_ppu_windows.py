import csv
import tempfile
import unittest
from pathlib import Path
from runpy import run_path

ROOT = Path(__file__).resolve().parents[1]/"experiments/02.16-ppu-windows"


class WindowTests(unittest.TestCase):
    def test_replay(self):
        with tempfile.TemporaryDirectory() as d:
            dest = Path(d)
            run_path(str(ROOT/"scripts/analyze.py"))["analyze"](ROOT/"data",dest)
            for name in ("windows.csv","pairs.csv"):
                self.assertEqual((dest/name).read_bytes(), (ROOT/"reports"/name).read_bytes())

    def test_pairing(self):
        with (ROOT/"reports/windows.csv").open() as f:
            rows = list(csv.DictReader(f))
        self.assertEqual([int(r["blocks"]) for r in rows],[8,16,*range(24,49),56,64])
        for r in rows:
            for b in (1,16):
                ratio=float(r[f"s5_{b}"])/float(r[f"p5_{b}"])
                self.assertAlmostEqual(ratio, float(r[f"ratio_{b}"]),places=5)

    def test_plot(self):
        from xml.etree import ElementTree
        with tempfile.TemporaryDirectory() as d:
            out = Path(d)/"windows.svg"
            run_path(str(ROOT/"scripts/plot.py"))["plot"](ROOT/"reports/windows.csv",out)
            ElementTree.parse(out)
            self.assertEqual(out.read_bytes(), (ROOT/"figures/windows.svg").read_bytes())
