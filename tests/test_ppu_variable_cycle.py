"""Check fixed-shape control groups, permutation and variable-cycle training states."""
import csv
import json
from runpy import run_path
from pathlib import Path
import unittest

ROOT=Path(__file__).resolve().parents[1]/"experiments"


def read(n):
    home,=ROOT.glob(f"02.{n}-*")
    return [x for path in (home/"data").glob("*/run-*.jsonl")
            for x in map(json.loads,path.read_text().splitlines()) if x["round"]==1]


def by_case(n):
    result={}
    for x in read(n):
        result.setdefault(x["case"],{})[x["seed"]]=x["checks"]
    for values in result.values():
        assert set(values)=={42,43,142,143} and all(len(v)==10 for v in values.values())
    return result


class CycleTests(unittest.TestCase):
    def test_permutation(self):
        # Reversing the candidate list preserves all ten checks, including dX.
        a,b,c=map(by_case,(175,179,181))
        self.assertEqual(len(b),12)
        self.assertEqual(b,c)
        for k,v in b.items():
            self.assertEqual(v,a["_".join(k.split("_")[:2])],k)
        for seed in (42,43,142,143):
            p,q=([v["case"] for v in read(n) if v["seed"]==seed] for n in (179,181))
            self.assertTrue(all(i!=j for i,j in zip(p,q,strict=True)))

    def test_same_order(self):
        # The six and seven tail policies change the cut, graph width must not.
        ref=by_case(183)
        self.assertEqual(ref["t540_1"],ref["t540_2"])
        for n in (185,187):
            folder,=ROOT.glob(f"02.{n}-*")
            m=run_path(str(folder/"scripts/analyze.py"))
            data=by_case(n)
            for c,(policy,width) in zip(m["CASES"],m["STRATEGIES"],strict=True):
                self.assertEqual(data[c],ref[f"t540_{policy}"])
                self.assertEqual(8%width,0)
                self.assertEqual(sum(m["TIMES"]),4320)

    def test_graph_cuts(self):
        # Check equal precision records and full device traces, across both builds.
        for n in (189,191,193,195):
            data=by_case(n)
            for c,v in data.items():
                self.assertEqual(v,data["t540_0"],(n,c))
                if n in (189,195):
                    self.assertEqual(v,by_case(183)["t540_0"])
            home,=ROOT.glob(f"02.{n+1}-*")
            for name in ("measure","replicate"):
                sig=None
                f=home/"data"/name/"events.jsonl"
                for row in map(json.loads,f.read_text().splitlines()):
                    size=56 if n in (189,195) else 55
                    self.assertEqual(len(row["events"]),size*96)
                    first=[row["labels"][i] for i,_,_ in row["events"][:size]]
                    if sig is None:
                        sig=first
                    self.assertEqual(sig,first)

    def test_boundaries(self):
        # For each of two traces exclude the last step, which has no successor.
        m=run_path(str(ROOT.parent/"scripts/variable_cycle_20261220.py"))
        from io import StringIO
        rows=[row for n in (185,187,189,191,193,195) for row in m["compare"](n)]
        for r in rows:
            self.assertEqual(r["boundary_n"],2*(96*len(r["partition"].split("+"))-1))
        out=StringIO()
        m["write"](rows,out)
        self.assertEqual(out.getvalue(),(ROOT.parent/"reports/variable-cycle-20261220.csv").read_text())
