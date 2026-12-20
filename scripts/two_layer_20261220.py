"""Rebuild the overnight two-layer training comparison from paired raw checkpoints."""
import csv
import json
from pathlib import Path
from statistics import median

ROOT=Path(__file__).resolve().parents[1]


def rows():
    for n,cutoff,seed_offset in [(223,256,0),(225,512,0),(227,768,0),
                                (229,256,400),(231,256,400),(233,256,400)]:
        d,=(ROOT/"experiments").glob(f"02.{n}-*")
        with (d/"reports/runs.csv").open() as f:
            times={(int(v["tag"]),v["case"]):float(v["us"]) for v in csv.DictReader(f)
                   if v["clock"]=="event" and v["tag"].isdigit()}
        for f in sorted((d/"data").glob("*/run-*.jsonl")):
            baseline,candidate=sorted((v for v in map(json.loads,f.read_text().splitlines())
                                       if v["round"]==1),key=lambda v:v["case"])
            seed=baseline["seed"]
            assert seed==candidate["seed"]
            a,b=(times[seed,v["case"]] for v in (baseline,candidate))
            t=int(baseline["case"][1:].split("_")[0])
            row=dict(lesson=n,constant_steps=cutoff,t=t,init=seed+seed_offset,baseline_us=a,
                     joint_us=b,speed=a/b,rows_per_second=t*1.e6/b)
            for key in ["test","delivery","master"]:
                val=[]
                for v in [baseline,candidate]:
                    tail=v["checks"][-5:]
                    assert [r["step"] for r in tail]==[640,672,704,736,768]
                    val.append(median(r[key] for r in tail))
                row[key+"_full"],row[key+"_joint"]=val
                row[key+"_ratio"]=val[0]/val[1]
            row["both_close"]=int(all(.95<=row[k+"_ratio"]<=1.05 for k in ("test","delivery")))
            yield row


def write(f):
    data=list(rows())
    assert len(data)==24
    writer=csv.DictWriter(f,fieldnames=data[0],lineterminator="\n")
    writer.writeheader()
    writer.writerows(data)


if __name__=="__main__":
    with (ROOT/"reports/two-layer-20261220.csv").open("w") as f:
        write(f)
