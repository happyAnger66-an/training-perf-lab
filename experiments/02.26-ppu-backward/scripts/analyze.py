"""Replay two-gradient workloads. Compare milestones within the same layout."""
import json
from math import isfinite
from pathlib import Path
from runpy import run_path

ROOT = Path(__file__).resolve().parents[1]
M = run_path(str(ROOT.parent/"02.22-ppu-producer/scripts/analyze.py"))
BASE, BUILDS, SEEDS, aggregate, SHAPES = (M[k] for k in ("BASE","BUILDS","SEEDS","aggregate","SHAPES"))
LAYOUTS = ("saved","split")
MODES = ("beta","defer","pairs","head","full","w_first")
METRICS = ("g1","g2","g3","g4","first","all_x","dw","total")
FIRST_AFTER = {"beta":1,"defer":1,"pairs":2,"head":1,"full":4,"w_first":4}


def timing(us,mode,requirements=FIRST_AFTER):
    if len(us)!=7 or not all(isfinite(v) and v>0 for v in us):
        raise ValueError("expected seven positive finite device times")
    g = us[:4]
    first,all_x,dw = us[4:]
    if not (g[0]<g[1]<g[2]<g[3] and first>=g[requirements[mode]-1]
            and first<=all_x and min(all_x,dw)>=g[-1]):
        raise ValueError("a gradient preceded its dependency")
    return (*us,max(all_x,dw))


def check(us,mode):
    result = timing(us,mode)
    if mode=="w_first":
        assert us[6]<us[4]
    else:
        assert us[5]<us[6]
    return result


def parse(path,seeds,modes=MODES,validate=check,layouts=LAYOUTS):
    BASE["verify_device"](path,seeds)
    samples, bounds = {}, {}
    for seed in seeds:
        for line in (path/f"run-{seed}.jsonl").read_text().splitlines():
            x=json.loads(line)
            sh=tuple(x[k] for k in ("t","h","o","l"))
            t,h,o,l=sh
            key=seed,sh,x["layout"],x["mode"],x["round"]
            assert key not in samples and x["seed"]==seed and sh in SHAPES
            assert x["checked_dw"]==o*h and x["checked_dx"]==4*t*h
            assert x["cpu_g"]==x["cpu_dw"]==x["cpu_dx"]==257
            assert bounds.setdefault((seed,sh),x["max_g"])==x["max_g"]
            assert 0<x["max_g"]<=l and x["max_g"]*max(4*t,o)<=2**24
            assert len(x["us"])==7
            samples[key]=aggregate([validate(v,x["mode"]) for v in x["us"]])
    keys={(s,sh,a,m) for s in seeds for sh in SHAPES for a in layouts for m in modes}
    assert set(samples)=={(*key,r) for key in keys for r in range(1,6)}
    return {k:aggregate([samples[(*k,r)] for r in range(1,6)]) for k in keys}


def load(data,modes=MODES,validate=check,layouts=LAYOUTS):
    if not __debug__:
        raise RuntimeError("assertions required")
    runs={}
    for name,seeds in zip(("measure","replicate"),BUILDS.values()):
        runs.update(parse(data/name,seeds,modes,validate,layouts))
    for name in ("sdk.txt","compiler.txt","resources.csv"):
        assert (data/"measure"/name).read_bytes()==(data/"replicate"/name).read_bytes()
    for tag,members in [*BUILDS.items(),("both",BUILDS)]:
        for sh in SHAPES:
            for a in layouts:
                for m in modes:
                    runs[tag,sh,a,m]=aggregate([runs[s,sh,a,m] for s in members])
    return runs


def assess(runs,sh,a,base,candidate,index):
    def ratio(s):
        return runs[s,sh,a,base][index]/runs[s,sh,a,candidate][index]
    return ratio("both"),BASE["gate"]([ratio(s) for s in BUILDS],[ratio(s) for s in SEEDS])


def tables(runs,dest,modes=MODES,baseline="beta",layouts=LAYOUTS,metrics=METRICS):
    events,comparison,choice=[],[],[]
    for sh in SHAPES:
        for a in layouts:
            dims=dict(zip(("t","h","o","l"),sh),layout=a)
            for m in modes:
                for tag in (*SEEDS,*BUILDS,"both"):
                    events.append(dict(**dims,mode=m,tag=tag,
                                       **dict(zip(metrics,runs[tag,sh,a,m],strict=True))))
                row=dict(**dims,mode=m)
                for field in ("first","all_x","dw","total"):
                    i=metrics.index(field)
                    ratio,gate=assess(runs,sh,a,baseline,m,i)
                    row[field+"_us"]=runs["both",sh,a,m][i]
                    row[field+"_ratio"]=ratio
                    row[field+"_gate"]=gate
                comparison.append(row)
            def value(mode,metric):
                return runs["both",sh,a,mode][metrics.index(metric)]
            winner=min(modes,key=lambda m:value(m,"total"))
            choice.append(dict(**dims,baseline_first=value(baseline,"first"),
                               baseline_total=value(baseline,"total"),fastest=winner,
                               first_us=value(winner,"first"),total_us=value(winner,"total"),
                               speedup=value(baseline,"total")/value(winner,"total"),
                               first_delay_us=value(winner,"first")-value(baseline,"first")))
    for name,rows in (("events",events),("comparison",comparison),("choice",choice)):
        BASE["write"](dest/(name+".csv"),rows)


def analyze(data,dest):
    tables(load(data),dest)


if __name__=="__main__":
    analyze(ROOT/"data",ROOT/"reports")
