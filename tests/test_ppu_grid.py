import csv
import tempfile
import unittest
from pathlib import Path
from runpy import run_path

ROOT = Path(__file__).resolve().parents[1]/"experiments/02.15-ppu-grid"


class GridTests(unittest.TestCase):
    def test_replay(self):
        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp)
            run_path(str(ROOT/"scripts/analyze.py"))["analyze"](ROOT/"data", dest)
            for name in ("grid.csv","seeds.csv","spread.csv"):
                self.assertEqual((dest/name).read_bytes(), (ROOT/"reports"/name).read_bytes())

    def test_matched_shapes(self):
        with (ROOT/"reports/grid.csv").open() as f:
            rows = list(csv.DictReader(f))
        dims = {(int(r["m"]), int(r["n"])) for r in rows}
        self.assertEqual(len(rows), len(dims))
        self.assertEqual(dims,{(n,m) for m,n in dims})
        self.assertEqual(len([r for r in rows if int(r["blocks"])==32]),6)
        for r in rows:
            m,n = int(r["m"]), int(r["n"])
            self.assertEqual(m*n, int(r["blocks"])*128*128)
            self.assertAlmostEqual(float(r["ratio"]),float(r["s5_us"])/float(r["p5_us"]),places=5)
