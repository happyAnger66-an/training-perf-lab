"""Check the gradient statistic error and delivery speedups."""
import csv
from pathlib import Path
from runpy import run_path
import tempfile
import unittest

ROOT=Path(__file__).resolve().parents[1]/"experiments/02.91-ppu-adamw-weight-copy"
M=run_path(str(ROOT/"scripts/analyze.py"))


class PublishAdamWTests(unittest.TestCase):
    def test_replay(self):
        # Reproduce medians at seed, build and aggregate level.
        with tempfile.TemporaryDirectory() as d:
            dest=Path(d)
            M["analyze"](ROOT/"data",dest)
            for name in ("comparison.csv","runs.csv","precision.csv"):
                self.assertEqual((dest/name).read_bytes(),(ROOT/"reports"/name).read_bytes())
            with (dest/"comparison.csv").open() as f:
                rows=list(csv.DictReader(f))
            self.assertEqual(len(rows),6)
            for r in rows:
                self.assertAlmostEqual(float(r["produce_speed"]),float(r["native_us"])/float(r["produce_us"]))
                self.assertAlmostEqual(float(r["separate_over_produce"]),float(r["separate_us"])/float(r["produce_us"]))
            with (dest/"precision.csv").open() as f:
                accuracy=list(csv.DictReader(f))
            self.assertEqual(len(accuracy),36)
            self.assertTrue(all(x["passed"]=="1" for x in accuracy))

    def test_output_contract(self):
        # Reject unwanted BF16 writes and incorrect optimizer states.
        import json
        rows=map(json.loads,(ROOT/"data/measure/run-42.jsonl").read_text().splitlines())
        x=next(x for x in rows if x["case"]=="small" and x["round"]==1)
        M["check"](x)
        for k,v in (("unused_copy",0),("step",127),("low_self",1),("v_rel",-1.)):
            with self.assertRaises(AssertionError):
                M["check"](dict(x,**{k:v}))
