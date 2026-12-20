"""Replay AdamW trajectory errors, timing and cold/warm step contracts."""
import csv
import json
from pathlib import Path
from runpy import run_path
import tempfile
import unittest

ROOT=Path(__file__).resolve().parents[1]/"experiments/02.93-ppu-adamw-drift"
M=run_path(str(ROOT/"scripts/analyze.py"))


class DriftTests(unittest.TestCase):
    def test_replay(self):
        # Both initial states, five checkpoints and every seed must survive replay.
        with tempfile.TemporaryDirectory() as d:
            M["analyze"](ROOT/"data",Path(d))
            for name in ("precision","runs","comparison","trajectory"):
                f=Path(d)/(name+".csv")
                self.assertEqual(f.read_bytes(),(ROOT/"reports"/f.name).read_bytes())
            with (Path(d)/"precision.csv").open() as f:
                rows=list(csv.DictReader(f))
            self.assertEqual(len(rows),200)
            self.assertTrue(all(x["passed"]=="1" for x in rows))

    def test_history(self):
        # Reject corrupted step offsets, BF16 outputs or skipped coordinates.
        x=json.loads((ROOT/"data/measure/run-42.jsonl").read_text().splitlines()[0])
        v=x["checks"][-1]
        M["check"](x["case"],128,v)
        for field,bad in (("step",0),("low_self",1),("checked",0)):
            with self.assertRaises(AssertionError):
                M["check"](x["case"],128,dict(v,**{field:bad}))
