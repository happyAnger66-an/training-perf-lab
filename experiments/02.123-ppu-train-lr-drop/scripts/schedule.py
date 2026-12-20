"""Compare matched fixed and dropped learning-rate runs using the same teacher."""
import csv
import json
from pathlib import Path
from statistics import median

ROOT=Path(__file__).resolve().parents[3]


def lesson(n):
    path,=(ROOT/"experiments").glob(f"02.{n}-*")
    return path


def early(n):
    result={}
    for path in (lesson(n)/"data").glob("*/run-*.jsonl"):
        for row in map(json.loads,path.read_text().splitlines()):
            for p in row.get("checks",[]):
                if p["i"]<=256:
                    result[row["case"],row["seed"],row["mode"],p["i"]]={k:v for k,v in p.items()
                        if k not in ("update_error_max","step257_error")}
    return result


def paired():
    ref=early(121)
    assert len(ref)==96 and ref==early(123)
    tables=[]
    for n in (121,123):
        with (lesson(n)/"reports/tail.csv").open() as f:
            tables.append({(r["case"],r["seed"]):r for r in csv.DictReader(f)})
    assert tables[0].keys()==tables[1].keys() and len(tables[0])==12
    for c in ("t128","t512","t1024"):
        for m in ("separate","lt"):
            row=dict(case=c,mode=m)
            for k in ("test","oracle","delta","master","teacher_gap","zero"):
                groups=[[float(t[c,s][m+"_"+k]) for s in ("42","43","142","143")] for t in tables]
                a,b=groups
                row[k+"_fixed"]=median(a)
                row[k+"_drop"]=median(b)
                if k!="zero":
                    ratios=[x/y for x,y in zip(a,b)]
                    row[k+"_ratio"]=median(ratios)
                    row[k+"_min"]=min(ratios)
                    row[k+"_max"]=max(ratios)
            yield row


if __name__=="__main__":
    rows=list(paired())
    with (lesson(123)/"reports/schedule.csv").open("w") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
