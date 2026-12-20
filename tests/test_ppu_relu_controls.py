"""Cross-check ReLU masks, fusion, workspace ownership and learning rate changes."""
import csv
import json
from pathlib import Path
import unittest

ROOT=Path(__file__).resolve().parents[1]/"experiments"


def lesson(n):
    d,=ROOT.glob(f"02.{n}-*")
    return d


def history(n,policy):
    rows={}
    for f in (lesson(n)/"data").glob("*/run-*.jsonl"):
        for row in map(json.loads,f.read_text().splitlines()):
            if row["case"].endswith("_"+str(policy)) and row["round"]==1:
                for v in row["checks"]:
                    rows[row["seed"],v["i"]]=v
    assert len(rows)==40
    return rows


class ReluControls(unittest.TestCase):
    def test_fixed_trajectory(self):
        # Compare checkpoints for the same dW split across independent builds.
        for n,modes in ((235,[1]),(237,range(3)),(239,range(3)),(241,range(2)),
                        (243,[2,3]),(245,[0,1]),(247,range(3)),(249,[0])):
            for mode in modes:
                self.assertEqual(history(235,1),history(n,mode))
        for mode in (0,1):
            self.assertEqual(history(235,0),history(243,mode))

    def test_schedule(self):
        # The first differing step must follow the earlier cutoff.
        for n in (249,251):
            base=history(n,0)
            for idx,limit in ((1,128),(2,64)):
                candidate=history(n,idx)
                for key,ref in base.items():
                    self.assertEqual(ref==candidate[key],key[1]<=limit)
        self.assertNotEqual(history(249,0)[42,8]["start"],history(251,0)[42,8]["start"])

    def test_scratch(self):
        # All selected algorithms report zero workspace in these builds.
        for n in (245,247,249,251):
            with (lesson(n)/"reports/scratch.csv").open() as f:
                for r in csv.DictReader(f):
                    self.assertEqual(int(r["declared_sum"]),0)
                    self.assertEqual(int(r["reserved"]),int(r["buffers"])*32*1024**2)
                    if n==245:
                        self.assertEqual(int(r["released"]),512*1024**2-int(r["reserved"]))

    def test_dispatch(self):
        # Check each step, including the mapping from 12 to 9 events.
        for n in range(236,253,2):
            with (lesson(n)/"reports/grids.csv").open() as f:
                for r in csv.DictReader(f):
                    joint=int(r["k"])==511
                    self.assertEqual(int(r["dw_reduce"]),int(not joint))
                    self.assertEqual(int(r["dw1_reduce"]),int(not joint))
                    if n>=246:
                        self.assertEqual(int(r["lt_relu"]),1)
            if n==244:
                with (lesson(n)/"reports/calls.csv").open() as f:
                    for r in csv.DictReader(f):
                        self.assertEqual(int(r["events"]),12-int(r["case"][-1]))

    def test_paired_summaries(self):
        # Recreate both reports from per-seed data and in-window controls.
        import io
        from runpy import run_path
        m=run_path(str(ROOT.parent/"scripts/relu_20261220.py"))
        for key,count in (("factorial",6),("schedules",24)):
            out=io.StringIO()
            m["write"](out,m[key])
            self.assertEqual(out.getvalue(),(ROOT.parent/"reports"/f"relu-{key}-20261220.csv").read_text())
            self.assertEqual(len(list(csv.DictReader(io.StringIO(out.getvalue())))),count)
