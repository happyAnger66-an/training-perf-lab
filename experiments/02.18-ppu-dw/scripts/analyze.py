"""Check all microbatch records and compute per-group device times."""
import json
from math import isfinite
from pathlib import Path
from runpy import run_path
from statistics import median

ROOT=Path(__file__).resolve().parents[1]
BASE=run_path(str(ROOT.parent/"02.17-ppu-linear/scripts/analyze.py"))
SHAPES=[(t,4096,o) for o in (4096,8192) for t in (128,256,1024)]
SEEDS=BASE["SEEDS"]
MODES=("separate","beta","joined")


def parse(path,seeds,modes=MODES):
    BASE["verify_device"](path,seeds)
    samples={}
    for seed in seeds:
        for line in (path/f"run-{seed}.jsonl").read_text().splitlines():
            x=json.loads(line)
            shape=tuple(x[d] for d in ("t","h","o"))
            t,h,o=shape
            key=(seed,shape,x["mode"],x["round"])
            assert key not in samples and x["seed"]==seed and shape in SHAPES
            assert x["batch"]==2 and x["micro"]==4 and x["cpu"]==257 and x["checked"]==h*o
            assert len(x["us"])==7 and all(isfinite(y) and y>0 for y in x["us"])
            samples[key]=median(x["us"])
    keys={(s,sh,v) for s in seeds for sh in SHAPES for v in modes}
    assert set(samples)=={(*key,r) for key in keys for r in range(1,6)}
    return {key:median(samples[(*key,r)] for r in range(1,6)) for key in keys}


def metrics(shape,times):
    t,h,o=shape
    work=2*4*t*h*o
    a,b,j=(times[v] for v in MODES)
    return dict(t=t,h=h,o=o,tmp_bytes=h*o*4,
                separate_us=a,beta_us=b,joined_us=j,separate_tf=work/a/1e6,beta_tf=work/b/1e6,
                joined_tf=work/j/1e6,beta_ratio=a/b,joined_ratio=a/j,joined_vs_beta=b/j,
                saved_us=a-b)


def analyze(data,dest):
    if not __debug__:
        raise RuntimeError("Use default assertions")
    a,b=data/"measure",data/"replicate"
    runs=parse(a,SEEDS[:2]) | parse(b,SEEDS[2:])
    for name in ("sdk.txt","resources.csv","compiler.txt"):
        assert (a/name).read_bytes()==(b/name).read_bytes()
    summary,builds,seeds=[],[],[]
    for sh in SHAPES:
        raw=[dict(seed=s,**metrics(sh,{v:runs[s,sh,v] for v in MODES})) for s in SEEDS]
        seeds.extend(raw)
        pair=[dict(build=tag,**metrics(sh,{v:median(runs[s,sh,v] for s in ss) for v in MODES}))
              for tag,ss in (("a",SEEDS[:2]),("b",SEEDS[2:]))]
        builds.extend(pair)
        combined=metrics(sh,{v:median(p[v+"_us"] for p in pair) for v in MODES})
        for col in ("beta_ratio","joined_ratio","joined_vs_beta"):
            combined[col+"_gate"]=BASE["gate"]([r[col] for r in pair],[r[col] for r in raw])
        summary.append(combined)
    BASE["write"](dest/"dw.csv",summary)
    BASE["write"](dest/"builds.csv",builds)
    BASE["write"](dest/"seeds.csv",seeds)


if __name__=="__main__":
    analyze(ROOT/"data",ROOT/"reports")
