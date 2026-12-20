"""Check the gradient statistic error and delivery speedups."""
import csv
from pathlib import Path
from runpy import run_path
import tempfile
import unittest

ROOT=Path(__file__).resolve().parents[1]/"experiments/02.59-ppu-dw-strided-g"
M=run_path(str(ROOT/"scripts/analyze.py"))


class StridedGradientTests(unittest.TestCase):
    def test_replay(self):
        # Reproduce medians at seed, build and aggregate level.
        with tempfile.TemporaryDirectory() as d:
            dest=Path(d)
            M["analyze"](ROOT/"data",dest)
            for name in ("comparison.csv","runs.csv"):
                self.assertEqual((dest/name).read_bytes(),(ROOT/"reports"/name).read_bytes())
            with (dest/"comparison.csv").open() as f:
                rows=list(csv.DictReader(f))
            self.assertEqual(len(rows),24)
            for r in rows:
                self.assertEqual(int(r["p"])*int(r["width"]),8192)
                self.assertLess(float(r["worst_error"]),1e-5)
                self.assertEqual(r["changed"],"0")
                self.assertAlmostEqual(float(r["split_speed"]),float(r["split_us"])/float(r["direct_us"]))

    def test_stride(self):
        # A contiguous output must not masquerade as a direct column view.
        import json
        path=ROOT/"data/measure/run-42.jsonl"
        x=next(x for x in map(json.loads,path.read_text().splitlines())
               if x["mode"]=="direct" and x["round"]==1)
        M["check"](x)
        with self.assertRaises(AssertionError):
            M["check"](dict(x,ld=8192//x["p"]))
        with self.assertRaises(AssertionError):
            M["check"](dict(x,g_checked=0))
