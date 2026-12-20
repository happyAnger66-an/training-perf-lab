"""Replay AdamW trajectory errors, timing and closed-loop step contracts."""
import csv
import json
from pathlib import Path
from runpy import run_path
import tempfile
import unittest

ROOT=Path(__file__).resolve().parents[1]/"experiments/02.123-ppu-train-lr-drop"
M=run_path(str(ROOT/"scripts/analyze.py"))


class LrDropTests(unittest.TestCase):
    def test_replay(self):
        # Both paths, ten checkpoints and every seed must survive replay.
        with tempfile.TemporaryDirectory() as d:
            M["analyze"](ROOT/"data",Path(d))
            for name in ("matched","precision","runs","comparison","trajectory","tail"):
                f=Path(d)/(name+".csv")
                self.assertEqual(f.read_bytes(),(ROOT/"reports"/f.name).read_bytes())
            with (Path(d)/"precision.csv").open() as f:
                rows=list(csv.DictReader(f))
            self.assertEqual(len(rows),240)
            with (Path(d)/"comparison.csv").open() as f:
                timing=list(csv.DictReader(f))
            self.assertEqual(len(timing),6)
            for row in timing:
                self.assertAlmostEqual(float(row["speed"]),
                                       float(row["separate_us"])/float(row["lt_us"]))
                self.assertLessEqual(float(row["min_ratio"]),float(row["test_ratio"]))
                self.assertGreaterEqual(float(row["max_ratio"]),float(row["test_ratio"]))

    def test_history(self):
        # Corrupting a mode-specific error or a state check must fail.
        x=json.loads((ROOT/"data/measure/run-42.jsonl").read_text().splitlines()[0])
        v=x["checks"][-1]
        M["check"](x["case"],M["LAST"],v)
        for field,bad in (("step",0),("cross",1.),("byte_diff",1),("checked",0)):
            with self.assertRaises(AssertionError):
                M["check"](x["case"],M["LAST"],dict(v,**{field:bad}))
        v[M["MODES"][0]]["zero"]=1.1
        with self.assertRaises(AssertionError):
            M["check"](x["case"],M["LAST"],v)

    def test_schedule(self):
        # Early identical states and reports are required for the paired ratios.
        rows=list(run_path(str(ROOT/"scripts/schedule.py"))["paired"]())
        self.assertEqual(len(rows),6)
        with (ROOT/"reports/schedule.csv").open() as f:
            self.assertEqual(list(csv.DictReader(f)),[{k:str(v) for k,v in row.items()} for row in rows])
