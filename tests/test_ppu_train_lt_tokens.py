"""Replay AdamW trajectory errors, timing and closed-loop step contracts."""
import csv
import json
from pathlib import Path
from runpy import run_path
import tempfile
import unittest

ROOT=Path(__file__).resolve().parents[1]/"experiments/02.111-ppu-train-lt-tokens"
M=run_path(str(ROOT/"scripts/analyze.py"))


class TrainTokensTests(unittest.TestCase):
    def test_replay(self):
        # All four paths, five checkpoints and every seed must survive replay.
        with tempfile.TemporaryDirectory() as d:
            M["analyze"](ROOT/"data",Path(d))
            for name in ("matched","precision","runs","comparison","trajectory"):
                f=Path(d)/(name+".csv")
                self.assertEqual(f.read_bytes(),(ROOT/"reports"/f.name).read_bytes())
            with (Path(d)/"precision.csv").open() as f:
                rows=list(csv.DictReader(f))
            self.assertEqual(len(rows),320)
            self.assertTrue(all(x["passed"]=="1" for x in rows))
            with (Path(d)/"comparison.csv").open() as f:
                timing=list(csv.DictReader(f))
            self.assertEqual(len(timing),8)
            for row in timing:
                for key in ("addmm","lt"):
                    self.assertAlmostEqual(float(row[key+"_speed"]),
                                           float(row[key+"_us"])/float(row[key+"_graph_us"]))
                    self.assertGreater(float(row[key+"_graph_setup_us"]),0)
                self.assertAlmostEqual(float(row["graph_speed"]),
                                       float(row["addmm_graph_us"])/float(row["lt_graph_us"]))

    def test_history(self):
        # Reject corrupted step offsets, BF16 outputs or skipped coordinates.
        x=json.loads((ROOT/"data/measure/run-42.jsonl").read_text().splitlines()[0])
        v=x["checks"][-1]
        M["check"](x["case"],256,v)
        for field,bad in (("step",0),("residual_rel",.05),("byte_diff",1),("low_self",1),("checked",0)):
            with self.assertRaises(AssertionError):
                M["check"](x["case"],256,dict(v,**{field:bad}))
