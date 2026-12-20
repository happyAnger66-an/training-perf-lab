"""Check three paths for merging the final microbatch."""
import json
from math import isfinite
from pathlib import Path
from runpy import run_path
from statistics import median

ROOT=Path(__file__).resolve().parents[1]
M=run_path(str(ROOT.parent/"02.32-ppu-dw-rounding/scripts/analyze.py"))
BASE,BUILDS,SEEDS,SHAPES=(M[k] for k in ("BASE","BUILDS","SEEDS","SHAPES"))
MODES=("direct","split","fused")


def parse(path,seeds):
    BASE["verify_device"](path,seeds)
    times={}
    for seed in seeds:
        for line in (path/f"run-{seed}.jsonl").read_text().splitlines():
            row=json.loads(line)
            sh=tuple(row[k] for k in ("t","h","o"))
            key=seed,sh,row["mode"],row["round"]
            assert key not in times and row["seed"]==seed and sh in SHAPES
            assert row["checked"]==(sh[1]*sh[2] if row["round"]==1 else 0)
            assert row["cpu"]==257 and row["batch"]==2 and len(row["us"])==7 and all(isfinite(v) and v>0 for v in row["us"])
            times[key]=median(row["us"])
    keys={(s,sh,m) for s in seeds for sh in SHAPES for m in MODES}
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
                runs[tag,sh,m]=median(runs[s,sh,m] for s in members)
        for s in (*SEEDS,*BUILDS,"both"):
            row=dict(zip(("t","h","o"),sh),tag=s)
            row.update({m+"_us":runs[s,sh,m] for m in MODES})
            for base,test in (("direct","split"),("direct","fused"),("split","fused")):
                def ratio(tag):
                    return runs[tag,sh,base]/runs[tag,sh,test]
                key=base+"_over_"+test
                row[key]=ratio(s)
                if s=="both":
                    row[key+"_gate"]=BASE["gate"]([ratio(tag) for tag in BUILDS],[ratio(tag) for tag in SEEDS])
            (summary if s=="both" else rows).append(row)
    M["write"](dest/"runs.csv",rows)
    M["write"](dest/"comparison.csv",summary)


if __name__=="__main__":
    analyze(ROOT/"data",ROOT/"reports")
