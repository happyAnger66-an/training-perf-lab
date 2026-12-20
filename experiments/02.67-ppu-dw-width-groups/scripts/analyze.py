"""Check stride contracts and compare upstream generation and full-chain timings."""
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
TS=(256,1024)
LS=(256,1024)
WIDTHS={
    3:(2048,4096,2048),
    7:(128,4096,1024,256,2048,512,128),
    33:(128,)*16+(4096,)+(128,)*16,
}
PARTS=tuple(WIDTHS)
MODES=("direct","groups","hybrid")


def check(x):
    assert x["t"] in TS and x["h"]==4096 and x["o"]==8192 and x["dist"]=="independent"
    assert x["l"] in LS and x["p"] in PARTS and x["g_checked"]==8192*x["t"]
    widths=WIDTHS[x["p"]]
    assert tuple(x["widths"])==widths and sum(widths)==8192
    assert x["mode"] in MODES and x["guard"]==256 and x["ld"]==8192
    assert x["launches"]==(len(widths) if x["mode"]=="direct" else len(set(widths)))
    assert x["checked"]==8192*4096 and x["cpu"]==257 and x["version"]==130000
    assert 8192<x["ref"]<float("inf")
    err=max(abs(x["norm"]/x["ref"]-1),CLIP["validate"](x)["scale_error"])
    assert err<=1e-5
    return err


def parse(path,seeds,modes=MODES,parts=PARTS,batch=2):
    M["device"](path,seeds)
    times,stats,refs={},{},{}
    for seed in seeds:
        for line in (path/f"run-{seed}.jsonl").read_text().splitlines():
            x=json.loads(line)
            key=seed,x["t"],x["l"],x["p"],x["mode"],x["full"]
            i=x["round"]
            assert (*key,i) not in times and x["seed"]==seed and type(x["full"]) is bool
            assert x["batch"]==batch and len(x["us"])==7 and all(isfinite(v) and v>0 for v in x["us"])
            times[(*key,i)]=median(x["us"])
            if i==1:
                assert refs.setdefault((seed,x["t"],x["l"],x["p"]),x["ref"])==x["ref"]
                stats[key]=check(x),x["changed"]
    keys=set(itertools.product(seeds,TS,LS,parts,modes,(False,True)))
    assert set(stats)==keys and set(times)=={(*k,i) for k in keys for i in range(1,6)}
    return {k:(median(times[(*k,i)] for i in range(1,6)),*stats[k]) for k in keys}


def analyze(data,dest,modes=MODES,parts=PARTS,batch=2,stages=("producer","full")):
    if not __debug__:
        raise RuntimeError("assertions required")
    runs={}
    for folder,seeds in zip(("measure","replicate"),BUILDS.values()):
        runs.update(parse(data/folder,seeds,modes,parts,batch))
    for f in ("sdk.txt","compiler.txt"):
        assert (data/"measure"/f).read_bytes()==(data/"replicate"/f).read_bytes()
    raw,summary=[],[]
    for t,l,p,full in itertools.product(TS,LS,parts,(False,True)):
        def get(tag,m):
            return runs[tag,t,l,p,m,full]
        for tag,members in [*BUILDS.items(),("both",BUILDS)]:
            for m in modes:
                values=[get(s,m) for s in members]
                runs[tag,t,l,p,m,full]=tuple(fn(v[i] for v in values) for i,fn in enumerate((median,max,sum)))
        for tag in (*SEEDS,*BUILDS,"both"):
            row=dict(t=t,l=l,p=p,groups=len(set(WIDTHS[p])),stage=stages[int(full)],tag=tag)
            row.update({m+"_us":get(tag,m)[0] for m in modes})
            row["worst_error"]=max(get(tag,m)[1] for m in modes)
            row["changed"]=sum(get(tag,m)[2] for m in modes)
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
