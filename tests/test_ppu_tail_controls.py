"""Check whether each tail implementation replays the same training checkpoints."""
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


class TailTests(unittest.TestCase):
    def test_matched_variants(self):
        data={}
        for n in (155,163,165,167,169,171,173,175,177):
            for x in read(n):
                data.setdefault((n,x["case"]),{})[x["seed"]]=x["checks"]
        for records in data.values():
            self.assertEqual(set(records),{42,43,142,143})
            self.assertTrue(all(len(c)==10 for c in records.values()))
        self.assertEqual(data[155,"t_full"],data[163,"t512_0"])
        self.assertEqual(data[155,"t_norm"],data[163,"t512_1"])
        seen={}
        for (n,c),checks in sorted(data.items()):
            if n==155:
                continue
            t,r,*opts=map(int,c[1:].split("_"))
            self.assertEqual(seen.setdefault((t,r),checks),checks,(n,c))
            if opts:
                self.assertIn((t,r),[(int(x[1:].split("_")[0]),int(x.split("_")[1]))
                                      for m,x in data if m<n and m>=163])

    def test_row_pair_order(self):
        # Two sets of four physical warp sums feed the original eight slots.
        original=[(i//128,4*(i%128),i//32) for i in range(256)]
        paired=[(j,4*i,i//32+4*j) for j in range(2) for i in range(128)]
        self.assertEqual(original,paired)
        self.assertEqual(128*len(paired)*4,256*512)

    def test_prediction(self):
        m=run_path(str(ROOT.parent/"scripts/dw_tail_prediction_20261220.py"))
        self.assertAlmostEqual(m["model"]()[-1],44.8605872,places=6)
        rows=list(m["predict"]())
        self.assertEqual([x["r"] for x in rows if x["split"]=="heldout"],[40,44,45,46])
        self.assertEqual([x["pred_pass"] for x in rows[-4:]],[1,1,0,0])
        with (ROOT.parent/"reports/dw-tail-prediction-20261220.csv").open() as f:
            archived=list(csv.DictReader(f))
        self.assertEqual(len(archived),len(rows))
        for got,want in zip(archived,rows):
            self.assertEqual(got,{k:f"{v:.8f}" if isinstance(v,float) else str(v) for k,v in want.items()})

    def test_unroll_static_order(self):
        lesson,=ROOT.glob("02.171-*")
        fn=run_path(str(lesson/"scripts/isa.py"))["analyze"]
        text=(lesson/"data/unroll-isa.txt").read_text()
        rows=fn(text)
        with (lesson/"reports/unroll-isa.csv").open() as f:
            self.assertEqual(list(csv.DictReader(f)),[{k:str(v) for k,v in r.items()} for r in rows])
        self.assertEqual([r["loads_before_first_fma"] for r in rows],[2,8,16,2,19])
        with self.assertRaises(ValueError):
            fn(text.replace("vmem.ld.b16","wrong",1))

    def test_grouped_static_order(self):
        lesson,=ROOT.glob("02.177-*")
        fn=run_path(str(lesson/"scripts/isa.py"))["analyze"]
        rows=fn((lesson/"data/unroll-isa.txt").read_text())
        with (lesson/"reports/unroll-isa.csv").open() as f:
            self.assertEqual(list(csv.DictReader(f)),[{k:str(v) for k,v in r.items()} for r in rows])
        self.assertEqual([r["loads_before_first_fma"] for r in rows],[2,5,10,17])
