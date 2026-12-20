"""Replay dense gradient checks and separate postprocessing from full-chain timing."""
import itertools
import json
from math import isfinite
from pathlib import Path
from runpy import run_path
from statistics import median

ROOT=Path(__file__).resolve().parents[1]
M=run_path(str(ROOT.parent/"02.32-ppu-dw-rounding/scripts/analyze.py"))
BASE,BUILDS,SEEDS,write=(M[k] for k in ("BASE","BUILDS","SEEDS","write"))
MODES=("torch","split","fused")
DISTS=("standard","tiny","wide")
SIZES=(1024,4096,8192)


def device(path,seeds):
    snaps=["before","pre-trace","after",*(f"pre-{s}" for s in seeds)]
    files={"sdk.txt","compiler.txt",*(f"run-{s}.jsonl" for s in seeds),*(f"{s}.csv" for s in snaps)}
    BASE["VERIFY"](path,"SHA256SUMS",files)
    assert (path/"sdk.txt").read_text().splitlines()==["version: 2.2.1-184ee6","2.13.0"]
    for snap in snaps:
        row=[v.strip() for v in (path/(snap+".csv")).read_text().splitlines()[7].split(",")]
        assert row[:2]==["7","ZW-M890P"] and int(row[2])<1024 and float(row[4])==950
        if snap!="after":
            assert float(row[3])==0


def parse(path,seeds,modes=MODES,dists=DISTS,check=None):
    device(path,seeds)
    times,errors,refs={},{},{}
    for seed in seeds:
        for line in (path/f"run-{seed}.jsonl").read_text().splitlines():
            x=json.loads(line)
            key=seed,x["o"],x["dist"],x["full"],x["mode"]
            i=x["round"]
            assert (*key,i) not in times and x["seed"]==seed and x["version"]==130000
            assert x["h"]==4096 and x["t"]==256 and type(x["full"]) is bool
            assert x["batch"]==4 and len(x["us"])==7 and all(isfinite(v) and v>0 for v in x["us"])
            times[(*key,i)]=median(x["us"])
            if i==1:
                assert x["checked"]==x["o"]*x["h"] and x["cpu"]==257
                assert isfinite(x["ref"]) and x["ref"]>0 and refs.setdefault(key[:3],x["ref"])==x["ref"]
                errors[key]=abs(x["norm"]/x["ref"]-1)
                assert errors[key]<=1e-5
                if check:
                    check(x)
    keys=set(itertools.product(seeds,SIZES,dists,(False,True),modes))
    assert set(errors)==keys and set(times)=={(*k,i) for k in keys for i in range(1,6)}
    return {k:(median(times[(*k,i)] for i in range(1,6)),errors[k]) for k in keys}


def analyze(data,dest,modes=MODES,dists=DISTS,check=None):
    if not __debug__:
        raise RuntimeError("assertions required")
    runs={}
    for folder,seeds in zip(("measure","replicate"),BUILDS.values()):
        runs.update(parse(data/folder,seeds,modes,dists,check))
    for f in ("sdk.txt","compiler.txt"):
        assert (data/"measure"/f).read_bytes()==(data/"replicate"/f).read_bytes()
    raw,summary=[],[]
    for o,dist,full in itertools.product(SIZES,dists,(False,True)):
        def get(tag,m):
            return runs[tag,o,dist,full,m]
        for tag,members in [*BUILDS.items(),("both",BUILDS)]:
            for m in modes:
                runs[tag,o,dist,full,m]=(median(get(s,m)[0] for s in members),max(get(s,m)[1] for s in members))
        for tag in (*SEEDS,*BUILDS,"both"):
            row=dict(o=o,dist=dist,stage="full" if full else "post",tag=tag)
            row.update({m+"_us":get(tag,m)[0] for m in modes})
            row["worst_norm_error"]=max(get(tag,m)[1] for m in modes)
            for base in modes[:-1]:
                def ratio(s):
                    return get(s,base)[0]/get(s,modes[-1])[0]
                row[base+"_speed"]=ratio(tag)
                if tag=="both":
                    row[base+"_gate"]=BASE["gate"]([ratio(s) for s in BUILDS],[ratio(s) for s in SEEDS])
            (summary if tag=="both" else raw).append(row)
    write(dest/"runs.csv",raw)
    write(dest/"comparison.csv",summary)


if __name__=="__main__":
    analyze(ROOT/"data",ROOT/"reports")
