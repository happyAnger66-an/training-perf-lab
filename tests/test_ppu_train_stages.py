"""Replay AdamW trajectory errors, timing and open-loop step contracts."""
import csv
import json
from pathlib import Path
from runpy import run_path
import tempfile
import unittest

ROOT=Path(__file__).resolve().parents[1]/"experiments/02.103-ppu-train-stages"
M=run_path(str(ROOT/"scripts/analyze.py"))


class FrozenGradientTests(unittest.TestCase):
    def test_replay(self):
        # All nine paths, six checkpoints and every seed must survive replay.
        with tempfile.TemporaryDirectory() as d:
            M["analyze"](ROOT/"data",Path(d))
            for name in ("precision","runs","comparison","trajectory"):
                f=Path(d)/(name+".csv")
                self.assertEqual(f.read_bytes(),(ROOT/"reports"/f.name).read_bytes())
            with (Path(d)/"precision.csv").open() as f:
                rows=list(csv.DictReader(f))
            self.assertEqual(len(rows),216)
            self.assertTrue(all(x["passed"]=="1" for x in rows))
            with (Path(d)/"comparison.csv").open() as f:
                event,wall=csv.DictReader(f)
            self.assertEqual(event["winner"],wall["winner"])
            for row in (event,wall):
                self.assertAlmostEqual(float(row["best_over_combo_speed"]),
                                       float(row[row["winner"]+"_us"])/float(row["combo_us"]))

    def test_history(self):
        # Reject corrupted step offsets, BF16 outputs or skipped coordinates.
        x=json.loads((ROOT/"data/measure/run-42.jsonl").read_text().splitlines()[0])
        v=x["checks"][-1]
        M["check"](x["case"],256,v)
        for field,bad in (("step",0),("low_self",1),("checked",0)):
            with self.assertRaises(AssertionError):
                M["check"](x["case"],256,dict(v,**{field:bad}))
