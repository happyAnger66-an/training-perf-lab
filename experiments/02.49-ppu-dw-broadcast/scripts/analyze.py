"""Reconstruct paired delivery speedups with the same framework coefficient."""
import itertools
import json
from math import isfinite
from pathlib import Path
from runpy import run_path
from statistics import median

ROOT=Path(__file__).resolve().parents[1]
CLIP=run_path(str(ROOT.parent/"02.47-ppu-dw-clip/scripts/analyze.py"))
M=CLIP["M"]
BASE,BUILDS,SEEDS,DISTS,SIZES,write=(M[k] for k in ("BASE","BUILDS","SEEDS","DISTS","SIZES","write"))
MODES=("torch","stage","vec")
ALL=(*itertools.product(MODES,(True,False)),("mul",False),("copy",False))


def parse(path,seeds):
    M["device"](path,seeds)
    times,err,refs={},{},{}
    for seed in seeds:
        for line in (path/f"run-{seed}.jsonl").read_text().splitlines():
            x=json.loads(line)
            key=seed,x["o"],x["dist"],x["mode"],x["full"]
            i=x["round"]
            assert (*key,i) not in times and x["seed"]==seed and x["version"]==130000
            assert x["h"]==4096 and x["t"]==256 and type(x["full"]) is bool
            assert x["batch"]==4 and len(x["us"])==7 and all(isfinite(v) and v>0 for v in x["us"])
            times[(*key,i)]=median(x["us"])
            if i==1:
                assert x["checked"]==x["o"]*x["h"] and x["cpu"]==257
                assert x.get("temp_checked",0)==(x["checked"] if x["mode"] in ("mul","copy","stage") else 0)
                assert isfinite(x["ref"]) and x["ref"]>0
                reference=(x["ref"],x["norm"],x["scale"])
                assert refs.setdefault(key[:3],reference)==reference
                err[key]=max(abs(x["norm"]/x["ref"]-1),CLIP["validate"](x)["scale_error"])
                assert err[key]<=1e-5
    keys={(s,o,d,m,b) for s,o,d in itertools.product(seeds,SIZES,DISTS) for m,b in ALL}
    assert set(err)==keys and set(times)=={(*k,i) for k in keys for i in range(1,6)}
    return {k:(median(times[(*k,i)] for i in range(1,6)),err[k]) for k in keys}


def analyze(data,dest):
    if not __debug__:
        raise RuntimeError("assertions required")
    runs={}
    for folder,seeds in zip(("measure","replicate"),BUILDS.values()):
        runs.update(parse(data/folder,seeds))
    for f in ("sdk.txt","compiler.txt"):
        assert (data/"measure"/f).read_bytes()==(data/"replicate"/f).read_bytes()
    raw,summary,parts=[],[],[]
    for o,dist in itertools.product(SIZES,DISTS):
        def get(tag,m,b):
            return runs[tag,o,dist,m,b]
        for tag,members in [*BUILDS.items(),("both",BUILDS)]:
            for m,b in ALL:
                runs[tag,o,dist,m,b]=(median(get(s,m,b)[0] for s in members),max(get(s,m,b)[1] for s in members))
        for tag in (*SEEDS,*BUILDS,"both"):
            for full in (False,True):
                row=dict(o=o,dist=dist,stage="full" if full else "output",tag=tag)
                row.update({m+"_us":get(tag,m,full)[0] for m in MODES})
                row["worst_error"]=max(get(tag,m,full)[1] for m in MODES)
                for m in MODES[1:]:
                    def ratio(s):
                        return get(s,"torch",full)[0]/get(s,m,full)[0]
                    row[m+"_speed"]=ratio(tag)
                    if tag=="both":
                        row[m+"_gate"]=BASE["gate"]([ratio(s) for s in BUILDS],[ratio(s) for s in SEEDS])
                (summary if tag=="both" else raw).append(row)
            parts.append(dict(o=o,dist=dist,tag=tag,temp_mib=o//64,mul_us=get(tag,"mul",False)[0],
                              copy_us=get(tag,"copy",False)[0],stage_us=get(tag,"stage",False)[0]))
    for name,rows in (("runs",raw),("comparison",summary),("parts",parts)):
        write(dest/(name+".csv"),rows)


if __name__=="__main__":
    analyze(ROOT/"data",ROOT/"reports")
