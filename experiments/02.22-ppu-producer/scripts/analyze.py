"""Measure two-stream makespans. Keep counterfactual predictions separate."""
import json
from math import isfinite
from pathlib import Path
from runpy import run_path
from statistics import median

ROOT = Path(__file__).resolve().parents[1]
PREV = ROOT.parent / "02.21-ppu-arrival"
M = run_path(str(PREV/"scripts/analyze.py"))
BASE, BUILDS, SEEDS, aggregate = (M[k] for k in ("BASE","BUILDS","SEEDS","aggregate"))
SHAPES = [(t,4096,8192,l) for t in (128,256,1024) for l in (2048,8192)]
MODES = ("serial","beta","pairs","pack","early")
GROUP = {"beta":"1111","pairs":"22","pack":"4"}
COMPARE = {"beta_vs_serial":("serial","beta"), "pairs_vs_beta":("beta","pairs"),
           "pack_vs_beta":("beta","pack"), "early_vs_pack":("pack","early")}


def timing(vector):
    if (len(vector) != 5 or not all(isfinite(v) and v > 0 for v in vector) or
            any(x >= y for x,y in zip(vector,vector[1:]))):
        raise ValueError("release or completion missing or out of order")
    return (*vector, vector[4]-vector[3])


def parse(path,seeds,modes=MODES):
    BASE["verify_device"](path,seeds)
    samples, bounds = {}, {}
    for seed in seeds:
        for line in (path/f"run-{seed}.jsonl").read_text().splitlines():
            x = json.loads(line)
            sh = tuple(x[k] for k in ("t","h","o","l"))
            key = seed,sh,x["mode"],x["round"]
            assert key not in samples and x["seed"] == seed and sh in SHAPES
            assert x["checked"] == sh[1]*sh[2] and x["cpu_g"] == x["cpu_dw"] == 257
            assert bounds.setdefault((seed,sh),x["max_g"]) == x["max_g"]
            assert 0 < x["max_g"] <= sh[3] and x["max_g"]*4*sh[0] <= 2**24
            assert len(x["us"]) == 7
            samples[key] = aggregate([timing(v) for v in x["us"]])
    keys = {(s,sh,v) for s in seeds for sh in SHAPES for v in modes}
    assert set(samples) == {(*key,r) for key in keys for r in range(1,6)}
    return {k:aggregate([samples[(*k,r)] for r in range(1,6)]) for k in keys}


def analyze(data,dest):
    if not __debug__:
        raise RuntimeError("assertions required")
    runs = {}
    for name,seeds in zip(("measure","replicate"),BUILDS.values()):
        runs.update(parse(data/name,seeds))
        for f in ("sdk.txt","compiler.txt","resources.csv"):
            assert (data/name/f).read_bytes() == (PREV/"data"/name/f).read_bytes()
    service = M["costs"](PREV/"data")
    observed, predicted, summary = [], [], []
    for sh in SHAPES:
        dims = dict(zip(("t","h","o","l"),sh))
        for tag, members in [*BUILDS.items(), ("both",BUILDS)]:
            for mode in MODES:
                runs[tag,sh,mode] = aggregate([runs[s,sh,mode] for s in members])
        def ratio(tag,baseline,candidate):
            return runs[tag,sh,baseline][4]/runs[tag,sh,candidate][4]
        for tag in (*SEEDS,*BUILDS,"both"):
            for mode in MODES:
                start = dict(**dims,tag=tag,mode=mode)
                a = runs[tag,sh,mode]
                observed.append(dict(**start, g1=a[0],g2=a[1],g3=a[2],g4=a[3],done=a[4],tail=a[5]))
                if mode in GROUP:
                    p = GROUP[mode]
                    arrivals = runs[tag,sh,"serial"][:4]
                    cost = service[tag,sh[:3],p][1:]
                    fit = M["finish"](p,cost,arrivals)
                    predicted.append(dict(**start, predicted_us=fit,observed_us=a[4],
                                          error_pct=100*(fit/a[4]-1),outside_5pct=abs(fit/a[4]-1)>.05,
                                          g4_change_us=a[3]-arrivals[3]))
        row = dict(**dims)
        for mode in MODES:
            row[mode+"_us"] = runs["both",sh,mode][4]
        for key,pair in COMPARE.items():
            row[key] = ratio("both",*pair)
            row[key+"_gate"] = BASE["gate"]([ratio(s,*pair) for s in BUILDS],
                                             [ratio(s,*pair) for s in SEEDS])
        choices = [x for x in predicted if x["tag"]=="both" and x["t"]==sh[0] and x["l"]==sh[3]]
        row["model_choice"] = min(choices,key=lambda x:x["predicted_us"])["mode"]
        row["observed_choice"] = min(choices,key=lambda x:x["observed_us"])["mode"]
        summary.append(row)
    for name,rows in (("events",observed),("prediction",predicted),("comparison",summary)):
        BASE["write"](dest/(name+".csv"),rows)


if __name__ == "__main__":
    analyze(ROOT/"data",ROOT/"reports")
