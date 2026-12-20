"""Check paired standalone conversions and four-GEMM workloads."""
import json
from math import isfinite
from pathlib import Path
from runpy import run_path
from statistics import median

ROOT=Path(__file__).resolve().parents[1]
M=run_path(str(ROOT.parent/"02.32-ppu-dw-rounding/scripts/analyze.py"))
BASE,BUILDS,SEEDS,SHAPES=(M[k] for k in ("BASE","BUILDS","SEEDS","SHAPES"))
WIDTHS=(1,4,8)
MODES=("cast","full")


def parse(path,seeds):
    BASE["verify_device"](path,seeds)
    times={}
    for seed in seeds:
        for line in (path/f"run-{seed}.jsonl").read_text().splitlines():
            row=json.loads(line)
            sh=tuple(row[k] for k in ("t","h","o"))
            key=seed,sh,row["mode"],row["width"],row["round"]
            assert key not in times and row["seed"]==seed and sh in SHAPES
            assert row["checked"]==(sh[1]*sh[2] if row["round"]==1 else 0)
            assert row["batch"]==2 and len(row["us"])==7 and all(isfinite(v) and v>0 for v in row["us"])
            times[key]=median(row["us"])
    keys={(s,sh,m,w) for s in seeds for sh in SHAPES for m in MODES for w in WIDTHS}
    assert set(times)=={(*k,i) for k in keys for i in range(1,6)}
    return {k:median(times[(*k,i)] for i in range(1,6)) for k in keys}


def analyze(data,dest):
    if not __debug__:
        raise RuntimeError("assertions required")
    runs={}
    for name,ss in zip(("measure","replicate"),BUILDS.values()):
        runs.update(parse(data/name,ss))
    for f in ("sdk.txt","compiler.txt","resources.csv"):
        assert (data/"measure"/f).read_bytes()==(data/"replicate"/f).read_bytes()
    rows,summary=[],[]
    for sh in SHAPES:
        for tag,members in [*BUILDS.items(),("both",BUILDS)]:
            for m in MODES:
                for width in WIDTHS:
                    runs[tag,sh,m,width]=median(runs[s,sh,m,width] for s in members)
        for width in WIDTHS:
            dims=dict(zip(("t","h","o"),sh),width=width)
            for s in (*SEEDS,*BUILDS,"both"):
                cast=runs[s,sh,"cast",width]
                full=runs[s,sh,"full",width]
                row=dict(**dims,tag=s,cast_us=cast,full_us=full,logical_gbs=6*sh[1]*sh[2]/cast/1000)
                for m in MODES:
                    def ratio(tag):
                        return runs[tag,sh,m,1]/runs[tag,sh,m,width]
                    row[m+"_speed"]=ratio(s)
                    if s=="both":
                        row[m+"_gate"]=BASE["gate"]([ratio(tag) for tag in BUILDS],[ratio(tag) for tag in SEEDS])
                row["cast_saved_us"]=runs[s,sh,"cast",1]-cast
                row["full_saved_us"]=runs[s,sh,"full",1]-full
                (summary if s=="both" else rows).append(row)
    M["write"](dest/"runs.csv",rows)
    M["write"](dest/"comparison.csv",summary)


if __name__=="__main__":
    analyze(ROOT/"data",ROOT/"reports")
