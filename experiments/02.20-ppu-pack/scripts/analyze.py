"""Replay and compare fully charged device-side packing strategies."""
from pathlib import Path
from runpy import run_path
from statistics import median

ROOT=Path(__file__).resolve().parents[1]
DW=run_path(str(ROOT.parent/"02.18-ppu-dw/scripts/analyze.py"))
SEEDS=DW["SEEDS"]
MODES=("beta","joined","pack2","pack4")


def metrics(sh,times):
    t,h,o=sh
    row=dict(t=t,h=h,o=o,pack2_bytes=4*t*(h+o),pack4_bytes=8*t*(h+o))
    for v in MODES:
        row[v+"_us"]=times[v]
        if v!="beta":
            row[v+"_ratio"]=times["beta"]/times[v]
    row["pack4_minus_joined_us"]=times["pack4"]-times["joined"]
    return row


def analyze(data,dest):
    if not __debug__:
        raise RuntimeError("Use default assertions")
    a,b=data/"measure",data/"replicate"
    runs=DW["parse"](a,SEEDS[:2],MODES) | DW["parse"](b,SEEDS[2:],MODES)
    for name in ("sdk.txt","resources.csv","compiler.txt"):
        assert (a/name).read_bytes()==(b/name).read_bytes()
    summary,builds,seeds=[],[],[]
    for sh in DW["SHAPES"]:
        raw=[dict(seed=s,**metrics(sh,{v:runs[s,sh,v] for v in MODES})) for s in SEEDS]
        seeds.extend(raw)
        pair=[dict(build=tag,**metrics(sh,{v:median(runs[s,sh,v] for s in ss) for v in MODES}))
              for tag,ss in (("a",SEEDS[:2]),("b",SEEDS[2:]))]
        builds.extend(pair)
        result=metrics(sh,{v:median(p[v+"_us"] for p in pair) for v in MODES})
        for k in MODES[1:]:
            col=k+"_ratio"
            result[k+"_gate"]=DW["BASE"]["gate"]([r[col] for r in pair],[r[col] for r in raw])
        summary.append(result)
    for name,rows in [("pack",summary),("builds",builds),("seeds",seeds)]:
        DW["BASE"]["write"](dest/(name+".csv"),rows)


if __name__=="__main__":
    analyze(ROOT/"data",ROOT/"reports")
