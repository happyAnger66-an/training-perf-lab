"""Audit reduction order, output dtype and pointwise reference errors."""
import csv
import json
from math import frexp, fsum, isfinite, ldexp, sqrt
from pathlib import Path
from runpy import run_path
from statistics import median
from struct import pack,unpack

ROOT=Path(__file__).resolve().parents[1]
M=run_path(str(ROOT.parent/"02.22-ppu-producer/scripts/analyze.py"))
BASE,BUILDS,SEEDS=(M[k] for k in ("BASE","BUILDS","SEEDS"))
MODES=("beta32","join32","beta16","pair16","join16","final16")
SHAPES=((128,4096,8192),(256,4096,8192),(1024,4096,8192))
FIELDS=("us","full_rel","abs_max","sample_rel","reg4_rel","round_rel","mismatches")


def bf(value):
    """Nearest BF16 with ties to even for finite values in this experiment."""
    if not isfinite(value) or abs(value)>=2**127:
        raise ValueError("outside the tested exponent range")
    _,e=frexp(value)
    step=max(e-8,-133)
    return ldexp(round(ldexp(value,-step)),step)


def f32(v):
    return unpack("<f",pack("<f",v))[0]


def simulated(dots,mode):
    # Counterfactual: exact partial dot products; only round on BF16 stores.
    if mode=="reorder16":
        dots=[dots[j] for j in (0,2,1,3)]
    group={"reorder16":1,"beta16":1,"pair16":2,"join16":4,"final16":4}[mode]
    acc=0.
    for i in range(0,4,group):
        acc=bf(fsum([acc,*dots[i:i+group]]))
    return acc


def rel(values,ref):
    assert len(values)==len(ref)
    return sqrt(fsum((a-b)**2 for a,b in zip(values,ref))/fsum(x*x for x in ref))


def parse(path,seeds,modes=MODES,stress=False):
    BASE["verify_device"](path,seeds)
    records={}
    for seed in seeds:
        for line in (path/f"run-{seed}.jsonl").read_text().splitlines():
            x=json.loads(line)
            sh=x["t"],x["h"],x["o"]
            t,h,o=sh
            assert x["seed"]==seed and sh in SHAPES and 0<x["ref2"]<float("inf")
            ids=[row[0] for row in x["dots"]]
            assert len(ids)==513 and ids==sorted(set(ids)) and ids[0]==0 and ids[-1]==h*o-1
            assert all(len(v)==6 and all(map(isfinite,v)) for v in x["dots"])
            dots=[v[2:] for v in x["dots"]]
            ref=[fsum(v) for v in dots]
            reg4=[f32(v[1]) for v in x["dots"]]
            reg4_rel=rel(reg4,ref)
            assert reg4_rel<(0.002 if stress else 1e-4)
            trials={(r["mode"],r["round"]):r for r in x["trials"]}
            assert len(trials)==len(x["trials"]) and set(trials)=={(m,i) for m in modes for i in range(1,6)}
            for mode in modes:
                key=seed,sh,mode
                assert key not in records
                rows=[trials[mode,i] for i in range(1,6)]
                assert all(r["batch"]==2 and len(r["us"])==7 and
                           all(isfinite(v) and v>0 for v in r["us"]) for r in rows)
                v=rows[0]
                assert v["checked"]==h*o and len(v["values"])==513
                assert all(isfinite(v[k]) and v[k]>=0 for k in ("diff2","linf"))
                values=list(map(f32,v["values"]))
                assert all(map(isfinite,values))
                assert max(abs(a-b) for a,b in zip(values,reg4))<=v["linf"]+1e-9
                full=sqrt(v["diff2"]/x["ref2"])
                sampled=rel(values,ref)
                if mode.endswith("16"):
                    assert values==list(map(bf,values))
                    rounded=[simulated(d,mode) for d in dots]
                    round_rel=rel(rounded,ref)
                    mismatch=sum(a!=b for a,b in zip(rounded,values))
                    if not stress:
                        assert max(full,sampled)<0.02
                else:
                    round_rel=mismatch=None
                    assert max(full,sampled)<(0.002 if stress else 1e-4)
                records[key]=dict(us=median(median(row["us"]) for row in rows),
                                  full_rel=full,abs_max=v["linf"],sample_rel=sampled,reg4_rel=reg4_rel,
                                  round_rel=round_rel,mismatches=mismatch)
    assert len(records)==len(seeds)*len(SHAPES)*len(modes)
    return records


def combine(rows):
    return {k:median(x[k] for x in rows) if rows[0][k] is not None else None for k in FIELDS}


def write(path,rows):
    # Preserve small rounding errors without rounding to a fixed number of decimals.
    with path.open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({k:format(v,".12g") if isinstance(v,float) else v for k,v in row.items()})


def analyze(data,dest,modes=MODES,stress=False):
    if not __debug__:
        raise RuntimeError("assertions required")
    runs={}
    for name,ss in zip(("measure","replicate"),BUILDS.values()):
        runs.update(parse(data/name,ss,modes,stress))
    for f in ("sdk.txt","compiler.txt","resources.csv"):
        assert (data/"measure"/f).read_bytes()==(data/"replicate"/f).read_bytes()
    raw,summary=[],[]
    for sh in SHAPES:
        for tag,members in [*BUILDS.items(),("both",BUILDS)]:
            for m in modes:
                runs[tag,sh,m]=combine([runs[s,sh,m] for s in members])
        for m in modes:
            dims=dict(zip(("t","h","o"),sh),mode=m)
            for s in (*SEEDS,*BUILDS):
                raw.append(dict(**dims,tag=s,**runs[s,sh,m]))
            base="beta16" if m.endswith("16") else "beta32"
            def ratio(s,k):
                return runs[s,sh,base][k]/runs[s,sh,m][k]
            row=dict(**dims,**runs["both",sh,m],base=base,speed=ratio("both","us"),
                     gate=BASE["gate"]([ratio(s,"us") for s in BUILDS],[ratio(s,"us") for s in SEEDS]))
            for k in ("full_rel","sample_rel"):
                row[k+"_lower"]=all(ratio(s,k)>=1/.9 for s in BUILDS) and all(ratio(s,k)>1 for s in SEEDS)
            if m.endswith("16"):
                row["mismatches"]=sum(runs[s,sh,m]["mismatches"] for s in SEEDS)
            summary.append(row)
    for name,rows in (("runs",raw),("comparison",summary)):
        write(dest/(name+".csv"),rows)


if __name__=="__main__":
    analyze(ROOT/"data",ROOT/"reports")
