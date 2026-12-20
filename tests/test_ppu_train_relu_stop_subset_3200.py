"""Replay AdamW trajectory errors, timing and closed-loop step contracts."""
import csv
import json
from pathlib import Path
from runpy import run_path
import tempfile
import unittest

ROOT=Path(__file__).resolve().parents[1]/"experiments/02.265-ppu-train-relu-stop-subset-3200"
M=run_path(str(ROOT/"scripts/analyze.py"))


class Sweep265Tests(unittest.TestCase):
    def test_replay(self):
        # All configurations, ten checkpoints and every seed must survive replay.
        with tempfile.TemporaryDirectory() as d:
            M["analyze"](ROOT/"data",Path(d))
            for name in ("online","windows","stopping","scratch","resources","precision","runs","comparison","tail"):
                f=Path(d)/(name+".csv")
                self.assertEqual(f.read_bytes(),(ROOT/"reports"/f.name).read_bytes())
            with (Path(d)/"precision.csv").open() as f:
                rows=list(csv.DictReader(f))
            self.assertEqual(len(rows),80)
            with (Path(d)/"comparison.csv").open() as f:
                timing=list(csv.DictReader(f))
            self.assertEqual(len(timing),4)
            for row in timing:
                t=int(row["case"][1:].split("_")[0])
                ref=next(v for v in timing if v["case"]==f"t{t}_0" and v["clock"]==row["clock"])
                self.assertAlmostEqual(float(row["speed"]),float(row["rows_s"])*float(ref["us"])/(t*1e6))
                self.assertEqual(int(row["close"]),int(.95<=float(row["min_ratio"])<=float(row["max_ratio"])<=1.05))

    def test_history(self):
        # Corrupting a mode-specific error or a state check must fail.
        x=json.loads((ROOT/"data/measure/run-42.jsonl").read_text().splitlines()[0])
        v=x["checks"][-1]
        M["check"](x["case"],M["LAST"],v)
        for field,bad in (("step",0),("cross",1.),("byte_diff",1),("checked",0),("dx_checked",0),("dx_rel",.02),("dx_diff",1),("delivery",0),("clip_rel",.1),("blocked",0),("masked_nonzero",1)):
            with self.assertRaises(AssertionError):
                M["check"](x["case"],M["LAST"],dict(v,**{field:bad}))
        v["lt"]["zero"]=1.1
        with self.assertRaises(AssertionError):
            M["check"](x["case"],M["LAST"],v)
