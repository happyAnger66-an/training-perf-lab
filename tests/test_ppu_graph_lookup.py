"""Verify graph rotation against reference trajectories and per-slot device kernels."""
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


class ReplayTests(unittest.TestCase):
    def test_graph_copies(self):
        # Match all three copy counts to the original single graph and all four seeds.
        ref=by_case(183)
        for n,p in ((197,0),(199,2),(201,4)):
            histories=by_case(n)
            self.assertEqual(len(histories),3)
            for c,v in histories.items():
                self.assertEqual(v,ref[f"t540_{p}"],(n,c))
            folder,=ROOT.glob(f"02.{n+1}-*")
            for group in ("measure","replicate"):
                f=folder/"data"/group/"events.jsonl"
                rows=list(map(json.loads,f.read_text().splitlines()))
                for x in rows:
                    expected={0:56,2:48,4:49}[p]
                    seq=[x["labels"][i] for i,_,_ in x["events"]]
                    self.assertEqual(len(seq),96*expected)
                    self.assertEqual(seq,seq[:expected]*96)
                    if x is rows[0]:
                        first=seq[:expected]
                    else:
                        self.assertEqual(first,seq[:expected])

    def test_graph_summary(self):
        # Check 95 boundaries per build and the raw PyTorch memory deltas.
        from io import StringIO
        m=run_path(str(ROOT.parent/"scripts/graph_instances_20261220.py"))
        rows=[row for n in (197,199,201) for row in m["compare"](n)]
        self.assertEqual(len(rows),9)
        for row in rows:
            self.assertEqual(row["boundary_n"],190)
            self.assertGreaterEqual(row["max_peak_delta"],0)
        out=StringIO()
        m["write"](rows,out)
        self.assertEqual(out.getvalue(),(ROOT.parent/"reports/graph-instances-20261220.csv").read_text())

    def test_short_replay(self):
        # Match every short endpoint and compare the two steady-state histories.
        ref=by_case(183)
        for n,p in ((203,0),(205,2),(207,2)):
            d=by_case(n)
            self.assertEqual(d["t540_0"],d["t540_1"])
            self.assertEqual(d["t540_1"],ref[f"t540_{p}"])
            home,=ROOT.glob(f"02.{n}-*")
            with (home/"reports/windows.csv").open() as f:
                raw=list(csv.DictReader(f))
            self.assertEqual(len(raw),7*7*4*(4 if n==207 else 3))
            self.assertTrue(all(int(x["byte_diff"])==0 for x in raw))

    def test_trajectory_equivalence(self):
        # Confirm the shape strategy, not the table extent, determines the trajectory.
        ref=by_case(183)
        for n in (209,211,213,215):
            home,=ROOT.glob(f"02.{n}-*")
            m=run_path(str(home/"scripts/analyze.py"))
            d=by_case(n)
            for c,v in d.items():
                policy=m["STRATEGIES"][int(c.split("_")[1])][0]
                self.assertEqual(v,ref[f"t540_{policy}"],(n,c))
        for seed in (42,43,142,143):
            orders=[[x["case"] for x in read(n) if x["seed"]==seed] for n in (213,215)]
            self.assertTrue(all(i!=j for i,j in zip(*orders,strict=True)))

    def test_lookup_reports(self):
        # Exclude high-bias samples and reconstruct both tables independently.
        from io import StringIO
        m=run_path(str(ROOT.parent/"scripts/adam_lookup_20261220.py"))
        rows=[x for n in (209,211,213,215) for x in m["summarize"](n)]
        for r in rows:
            if r["lesson"] in (213,215):
                self.assertEqual(r["limit"],[256,1024,256,1024][int(r["case"].split("_")[1])])
            self.assertEqual(r["fallback_steps"],768-min(768,r["limit"]-1))
            self.assertEqual(bool(r["valid_builds"]),r["finish_all"]!="")
        facts=[x for n in (213,215) for x in m["factorial"](n)]
        for name,data in (("lookup",rows),("factorial",facts)):
            out=StringIO()
            m["write"](data,out)
            self.assertEqual(out.getvalue(),(ROOT.parent/f"reports/adam-{name}-20261220.csv").read_text())

    def test_chart(self):
        # Render only from validated summary tables.
        m=run_path(str(ROOT.parent/"scripts/plot_adam_lookup_20261220.py"))
        self.assertEqual(m["render"](),(ROOT.parent/"reports/adam-factorial-20261220.svg").read_text())
