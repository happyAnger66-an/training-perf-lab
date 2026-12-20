"""Check the gradient statistic error and delivery speedups."""
import csv
from pathlib import Path
from runpy import run_path
import tempfile
import unittest

ROOT=Path(__file__).resolve().parents[1]/"experiments/02.83-ppu-clip-hybrid"
M=run_path(str(ROOT/"scripts/analyze.py"))


class HybridClipTests(unittest.TestCase):
    def test_replay(self):
        # Reproduce medians at seed, build and aggregate level.
        with tempfile.TemporaryDirectory() as d:
            dest=Path(d)
            M["analyze"](ROOT/"data",dest)
            for name in ("comparison.csv","runs.csv","precision.csv"):
                self.assertEqual((dest/name).read_bytes(),(ROOT/"reports"/name).read_bytes())
            with (dest/"comparison.csv").open() as f:
                rows=list(csv.DictReader(f))
            self.assertEqual(len(rows),8)
            for r in rows:
                self.assertAlmostEqual(float(r["custom_speed"]),float(r["native_us"])/float(r["custom_us"]))
                self.assertAlmostEqual(float(r["manual_over_hybrid"]),float(r["manual_us"])/float(r["hybrid_us"]))
            with (dest/"precision.csv").open() as f:
                accuracy=list(csv.DictReader(f))
            self.assertEqual(len(accuracy),80)
            self.assertTrue(all(x["passed"]=="1" for x in accuracy))

    def test_output_contract(self):
        # Reject unwanted BF16 writes and invalid row counts.
        import json
        rows=map(json.loads,(ROOT/"data/measure/run-42.jsonl").read_text().splitlines())
        x=next(x for x in rows if x["case"]=="o512" and x["round"]==1)
        M["check"](x)
        for k,v in (("unused_copy",0),("checked",4096**2),("scale",2.)):
            with self.assertRaises(AssertionError):
                M["check"](dict(x,**{k:v}))
