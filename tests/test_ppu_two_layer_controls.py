"""Cross-check two-layer controls, optimization schedules and dW dispatch."""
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


class TwoLayers(unittest.TestCase):
    def test_replay_and_lookup(self):
        for n,policy in ((217,1),(219,0),(221,0)):
            self.assertEqual(history(217,0),history(n,policy))
        self.assertEqual(history(221,1),history(221,2))

    def test_schedule_prefix(self):
        for policy in (0,1):
            fixed=history(227,policy)
            old=history(221,policy*2)
            early=history(223,policy)
            late=history(225,policy)
            fresh=history(229,policy)
            for key,v in fixed.items():
                self.assertEqual({k:x for k,x in v.items() if k!="delivery"},old[key])
                self.assertEqual(early[key]==v,key[1]<=256)
                self.assertEqual(late[key]==v,key[1]<=512)
                self.assertNotEqual(fresh[key]["start"],v["start"])

    def test_dispatch(self):
        for n in range(218,234+1,2):
            with (lesson(n)/"reports/grids.csv").open() as f:
                for r in csv.DictReader(f):
                    tail=int(r["k"])<int(r["t"])
                    self.assertEqual(int(r["dw_reduce"]),int(not tail))
                    self.assertEqual(int(r["dw1_reduce"]),int(not tail or n==220))
                    self.assertEqual(r["update_grid"],"384x1x1")
                    self.assertEqual(r["finish_grid"],"1x1x1")

    def test_schedule_table(self):
        import io
        from runpy import run_path
        output=io.StringIO()
        run_path(str(ROOT.parent/"scripts/two_layer_20261220.py"))["write"](output)
        self.assertEqual(output.getvalue(),(ROOT.parent/"reports/two-layer-20261220.csv").read_text())
        data=list(csv.DictReader(io.StringIO(output.getvalue())))
        self.assertTrue(all(float(r["speed"])>1 for r in data if r["lesson"] in ("223","225")))
        self.assertEqual(sum(int(r["both_close"]) for r in data if r["lesson"] in ("223","225")),8)
        self.assertLess(sum(int(r["both_close"]) for r in data if r["lesson"]=="227"),4)

    def test_plot(self):
        import xml.etree.ElementTree as ET
        from runpy import run_path
        svg=run_path(str(ROOT.parent/"scripts/plot_two_layer_20261220.py"))["plot"]()
        self.assertEqual(svg,(ROOT.parent/"reports/two-layer-20261220.svg").read_text())
        self.assertEqual(len(ET.fromstring(svg).findall("{*}circle")),74)
