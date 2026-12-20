"""Check the gradient statistic error and delivery speedups."""
import csv
from pathlib import Path
from runpy import run_path
import tempfile
import unittest

ROOT=Path(__file__).resolve().parents[1]/"experiments/02.81-ppu-clip-views"
M=run_path(str(ROOT/"scripts/analyze.py"))


class ViewsClipTests(unittest.TestCase):
    def test_replay(self):
        # Reproduce medians at seed, build and aggregate level.
        with tempfile.TemporaryDirectory() as d:
            dest=Path(d)
            M["analyze"](ROOT/"data",dest)
            for name in ("comparison.csv","runs.csv","precision.csv"):
                self.assertEqual((dest/name).read_bytes(),(ROOT/"reports"/name).read_bytes())
            with (dest/"comparison.csv").open() as f:
                rows=list(csv.DictReader(f))
            self.assertEqual(len(rows),10)
            for r in rows:
                self.assertAlmostEqual(float(r["flat_speed"]),float(r["native_us"])/float(r["flat_us"]))
                self.assertAlmostEqual(float(r["single_over_flat"]),float(r["single_us"])/float(r["flat_us"]))
            with (dest/"precision.csv").open() as f:
                accuracy=list(csv.DictReader(f))
            self.assertEqual(len(accuracy),80)
            self.assertTrue(all(x["passed"]=="1" for x in accuracy))

    def test_output_contract(self):
        # Reject unwanted BF16 writes and incorrect partition counts.
        import json
        rows=map(json.loads,(ROOT/"data/measure/run-42.jsonl").read_text().splitlines())
        x=next(x for x in rows if x["case"]=="p256" and x["round"]==1)
        M["check"](x)
        for k,v in (("unused_copy",0),("parts",64),("checked",1)):
            with self.assertRaises(AssertionError):
                M["check"](dict(x,**{k:v}))
