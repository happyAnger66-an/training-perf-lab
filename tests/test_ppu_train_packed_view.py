"""Replay AdamW trajectory errors, timing and closed-loop step contracts."""
import csv
import json
from pathlib import Path
from runpy import run_path
import tempfile
import unittest

ROOT=Path(__file__).resolve().parents[1]/"experiments/02.137-ppu-train-packed-view"
M=run_path(str(ROOT/"scripts/analyze.py"))


class Stage137Tests(unittest.TestCase):
    def test_replay(self):
        # All configurations, ten checkpoints and every seed must survive replay.
        with tempfile.TemporaryDirectory() as d:
            M["analyze"](ROOT/"data",Path(d))
            for name in ("precision","runs","comparison","tail"):
                f=Path(d)/(name+".csv")
                self.assertEqual(f.read_bytes(),(ROOT/"reports"/f.name).read_bytes())
            with (Path(d)/"precision.csv").open() as f:
                rows=list(csv.DictReader(f))
            self.assertEqual(len(rows),200)
            with (Path(d)/"comparison.csv").open() as f:
                timing=list(csv.DictReader(f))
            self.assertEqual(len(timing),10)
            for row in timing:
                self.assertAlmostEqual(float(row["speed"]),
                                       float(row["rows_s"])*float(timing[0 if row["clock"]=="event" else 5]["us"])/512e6)
                self.assertEqual(int(row["close"]),int(.95<=float(row["min_ratio"])<=float(row["max_ratio"])<=1.05))

    def test_history(self):
        # Corrupting a mode-specific error or a state check must fail.
        x=json.loads((ROOT/"data/measure/run-42.jsonl").read_text().splitlines()[0])
        v=x["checks"][-1]
        M["check"](x["case"],M["LAST"],v)
        for field,bad in (("step",0),("cross",1.),("byte_diff",1),("checked",0)):
            with self.assertRaises(AssertionError):
                M["check"](x["case"],M["LAST"],dict(v,**{field:bad}))
        v["lt"]["zero"]=1.1
        with self.assertRaises(AssertionError):
            M["check"](x["case"],M["LAST"],v)

    def test_neighbor_bounds(self):
        # Verify the entire eight-batch range, including first and last prefixes.
        for t in (513,544,576):
            used=[]
            for j in range(8):
                start=min(512*j,4096-t)
                shift=512*j-start
                window=range(start,start+t)
                self.assertGreaterEqual(window.start,0)
                self.assertLessEqual(window.stop,4096)
                self.assertEqual(shift,t-512 if j==7 else 0)
                used.extend(window[shift:shift+512])
            self.assertEqual(used,list(range(4096)))
