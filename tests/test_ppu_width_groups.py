"""Check the gradient statistic error and delivery speedups."""
import csv
from pathlib import Path
from runpy import run_path
import tempfile
import unittest

ROOT=Path(__file__).resolve().parents[1]/"experiments/02.67-ppu-dw-width-groups"
M=run_path(str(ROOT/"scripts/analyze.py"))


class MixedWidthGTests(unittest.TestCase):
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
                self.assertEqual(int(r["groups"]),len(set(M["WIDTHS"][int(r["p"])])))
                self.assertLess(float(r["worst_error"]),1e-5)
                self.assertGreaterEqual(int(r["changed"]),0)
                self.assertAlmostEqual(float(r["direct_speed"]),float(r["direct_us"])/float(r["hybrid_us"]))

    def test_group_order(self):
        # A matching total width cannot compensate for a wrong column order or launch count.
        import json
        path=ROOT/"data/measure/run-42.jsonl"
        x=next(x for x in map(json.loads,path.read_text().splitlines())
               if x["mode"]=="hybrid" and x["round"]==1 and x["p"]==7)
        M["check"](x)
        with self.assertRaises(AssertionError):
            M["check"](dict(x,widths=sorted(x["widths"])))
        with self.assertRaises(AssertionError):
            M["check"](dict(x,launches=7))

    def test_precision_counts(self):
        # Deduplicate five timing rounds and six measurements per distinct input.
        import json
        counts={}
        for path in (ROOT/"data").glob("*/run-*.jsonl"):
            for x in map(json.loads,path.read_text().splitlines()):
                if x.get("changed"):
                    key=x["t"],x["l"],x["p"],x["seed"]
                    counts.setdefault(key,[]).append(x["changed"])
        self.assertEqual(counts,{(1024,256,33,42):[6797]*6})
        with (ROOT/"reports/rounding.csv").open() as f:
            rows=list(csv.DictReader(f))
        self.assertEqual({int(r["abs_dw"]):int(r["count"]) for r in rows},{1050:6760,2100:37})
        for r in rows:
            self.assertEqual(int(r["scale_bits"],16)-int(r["ideal_scale_bits"],16),1)
