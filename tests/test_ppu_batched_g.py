"""Check the gradient statistic error and delivery speedups."""
import csv
from pathlib import Path
from runpy import run_path
import tempfile
import unittest

ROOT=Path(__file__).resolve().parents[1]/"experiments/02.63-ppu-dw-batched-g"
M=run_path(str(ROOT/"scripts/analyze.py"))


class BatchedGTests(unittest.TestCase):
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
                self.assertIn(int(r["changed"]),(0,18))
                self.assertAlmostEqual(float(r["direct_speed"]),float(r["direct_us"])/float(r["interleave_us"]))

    def test_scale_rounding(self):
        # All six paths for the same input must have identical scale and rounding statistics.
        import json
        samples={}
        for path in (ROOT/"data").glob("*/run-*.jsonl"):
            for row in map(json.loads,path.read_text().splitlines()):
                if row["round"]==1:
                    key=row["t"],row["l"],row["p"],row["seed"]
                    result=row["norm"],row["scale"],row["changed"]
                    self.assertEqual(samples.setdefault(key,result),result)
        self.assertEqual(len(samples),48)
        self.assertEqual({k:z for k,(_,_,z) in samples.items() if z},{(1024,1024,4,142):6})

    def test_column_layout(self):
        # Reject an incorrect output stride or a missing sentinel.
        import json
        path=ROOT/"data/measure/run-42.jsonl"
        x=next(x for x in map(json.loads,path.read_text().splitlines())
               if x["mode"]=="interleave" and x["round"]==1)
        M["check"](x)
        with self.assertRaises(AssertionError):
            M["check"](dict(x,stride=x["stride"]*x["t"]))
        with self.assertRaises(AssertionError):
            M["check"](dict(x,guard=0))
