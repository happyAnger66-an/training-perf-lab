"""Measure enforced first-dX precedence and a parallel last pair."""
import json
from pathlib import Path
from runpy import run_path

ROOT=Path(__file__).resolve().parents[1]
M=run_path(str(ROOT.parent/"02.26-ppu-backward/scripts/analyze.py"))
MODES=("head","front","front_fork","full","full_fork","defer")
FIRST={mode:4 if mode.startswith("full") else 1 for mode in MODES}
PAIRS=(("head","front"),("front","front_fork"),("full","full_fork"),("defer","front"))


def check(us,mode):
    values=M["timing"](us,mode,FIRST)
    if mode.startswith("front"):
        assert values[4]<values[1]
    if not mode.endswith("fork"):
        assert values[5]<values[6]
    return values


def analyze(data,dest):
    runs=M["load"](data,MODES,check)
    M["tables"](runs,dest,MODES,"head")
    result=[]
    for sh in M["SHAPES"]:
        for layout in M["LAYOUTS"]:
            for ref,mode in PAIRS:
                row=dict(zip(("t","h","o","l"),sh),layout=layout,baseline=ref,candidate=mode)
                for metric in ("first","total","dw","all_x"):
                    i=M["METRICS"].index(metric)
                    ratio,gate=M["assess"](runs,sh,layout,ref,mode,i)
                    row[metric+"_ratio"]=ratio
                    row[metric+"_gate"]=gate
                    row[metric+"_delta_us"]=runs["both",sh,layout,mode][i]-runs["both",sh,layout,ref][i]
                result.append(row)
    M["BASE"]["write"](dest/"paired.csv",result)
    order=[]
    for d in ("measure","replicate"):
        for s in M["BUILDS"]["a" if d=="measure" else "b"]:
            for line in (data/d/f"run-{s}.jsonl").read_text().splitlines():
                x=json.loads(line)
                if x["mode"].endswith("fork"):
                    order.append(dict(t=x["t"],l=x["l"],layout=x["layout"],mode=x["mode"],
                                      seed=s,iteration=x["round"],count=len(x["us"]),
                                      x_last=sum(v[5]>v[6] for v in x["us"]),
                                      w_last=sum(v[6]>v[5] for v in x["us"])))
    M["BASE"]["write"](dest/"order.csv",order)


if __name__=="__main__":
    analyze(ROOT/"data",ROOT/"reports")
