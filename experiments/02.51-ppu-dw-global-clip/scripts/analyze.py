"""Audit multi-projection clipping against a shared FP64 norm."""
import itertools
import json
from math import isfinite
from pathlib import Path
from runpy import run_path
from statistics import median

ROOT=Path(__file__).resolve().parents[1]
CLIP=run_path(str(ROOT.parent/"02.47-ppu-dw-clip/scripts/analyze.py"))
M=CLIP["M"]
BASE,BUILDS,SEEDS,write=(M[k] for k in ("BASE","BUILDS","SEEDS","write"))
PARTS=(1,4,16,64)
MODES=("torch","loop","flat","table")


def check(x):
    assert x["t"]==256 and x["h"]==4096 and x["o"]==8192 and x["dist"]=="standard"
    assert x["checked"]==8192*4096 and x["cpu"]==257 and x["version"]==130000
    assert 8192<x["ref"]<float("inf") and 8191.9<x["local_norm"]<=x["ref"]+1e-6
    err=max(abs(x["norm"]/x["ref"]-1),CLIP["validate"](x)["scale_error"])
    assert err<=1e-5
    return err


def parse(path,seeds,modes=MODES,parts=PARTS,batch=2):
    M["device"](path,seeds)
    times,stats,refs={},{},{}
    for seed in seeds:
        for line in (path/f"run-{seed}.jsonl").read_text().splitlines():
            x=json.loads(line)
            key=seed,x["p"],x["mode"],x["full"]
            i=x["round"]
            assert (*key,i) not in times and x["seed"]==seed and type(x["full"]) is bool
            assert x["batch"]==batch and len(x["us"])==7 and all(isfinite(v) and v>0 for v in x["us"])
            times[(*key,i)]=median(x["us"])
            if i==1:
                assert refs.setdefault(seed,x["ref"])==x["ref"]
                stats[key]=check(x),x["local_norm"],x["changed"]
    keys=set(itertools.product(seeds,parts,modes,(False,True)))
    assert set(stats)==keys and set(times)=={(*k,i) for k in keys for i in range(1,6)}
    return {k:(median(times[(*k,i)] for i in range(1,6)),*stats[k]) for k in keys}


def analyze(data,dest,modes=MODES,parts=PARTS,batch=2,stages=("post","full")):
    if not __debug__:
        raise RuntimeError("assertions required")
    runs={}
    for folder,seeds in zip(("measure","replicate"),BUILDS.values()):
        runs.update(parse(data/folder,seeds,modes,parts,batch))
    for f in ("sdk.txt","compiler.txt"):
        assert (data/"measure"/f).read_bytes()==(data/"replicate"/f).read_bytes()
    raw,summary=[],[]
    for p,full in itertools.product(parts,(False,True)):
        def get(tag,m):
            return runs[tag,p,m,full]
        for tag,members in [*BUILDS.items(),("both",BUILDS)]:
            for m in modes:
                values=[get(s,m) for s in members]
                runs[tag,p,m,full]=tuple(fn(v[i] for v in values) for i,fn in enumerate((median,max,median,sum)))
        for tag in (*SEEDS,*BUILDS,"both"):
            row=dict(p=p,width=8192//p,stage=stages[int(full)],tag=tag)
            row.update({m+"_us":get(tag,m)[0] for m in modes})
            row["worst_error"]=max(get(tag,m)[1] for m in modes)
            row["local_norm"]=get(tag,modes[0])[2]
            row["changed"]=sum(get(tag,m)[3] for m in modes)
            for m in modes[:-1]:
                def ratio(s):
                    return get(s,m)[0]/get(s,modes[-1])[0]
                row[m+"_speed"]=ratio(tag)
                if tag=="both":
                    row[m+"_gate"]=BASE["gate"]([ratio(s) for s in BUILDS],[ratio(s) for s in SEEDS])
            (summary if tag=="both" else raw).append(row)
    write(dest/"runs.csv",raw)
    write(dest/"comparison.csv",summary)


if __name__=="__main__":
    analyze(ROOT/"data",ROOT/"reports")
