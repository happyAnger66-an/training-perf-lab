"""Validate fractional and cancellation trials against FP64 samples and a dense FP32 reference."""
import json
from math import fsum,isfinite,sqrt
from pathlib import Path
from runpy import run_path
from statistics import median

ROOT=Path(__file__).resolve().parents[1]
M=run_path(str(ROOT.parent/"02.32-ppu-dw-rounding/scripts/analyze.py"))
BASE,BUILDS,SEEDS,SHAPES=(M[k] for k in ("BASE","BUILDS","SEEDS","SHAPES"))
MODES=("p1","p2","p3","p4","step","join")
DIST=("uniform","cancel")
FIELDS=("us","full_rel","sample_rel","reg4_rel","p1_delta_rel","abs_max")


def parse(path,seeds,shapes=SHAPES,modes=MODES,low=True):
    BASE["verify_device"](path,seeds)
    records={}
    for seed in seeds:
        for line in (path/f"run-{seed}.jsonl").read_text().splitlines():
            x=json.loads(line)
            sh=x["t"],x["h"],x["o"]
            t,h,o=sh
            assert x["seed"]==seed and sh in shapes and 0<x["ref2"]<float("inf")
            assert x["stress"] in (0,1)
            dist=DIST[x["stress"]]
            ids=[r[0] for r in x["dots"]]
            assert len(ids)==513 and ids==sorted(set(ids)) and ids[0]==0 and ids[-1]==h*o-1
            assert all(len(v)==6 and all(map(isfinite,v)) for v in x["dots"])
            if dist=="cancel":
                assert all(a==-c for _,_,a,b,c,d in x["dots"])
            ref=[fsum(v[2:]) for v in x["dots"]]
            reg=[M["f32"](v[1]) for v in x["dots"]]
            reg_rel=M["rel"](reg,ref)
            assert reg_rel<(.002 if dist=="cancel" else 1e-4)
            trials={(r["mode"],r["round"]):r for r in x["trials"]}
            assert len(trials)==len(x["trials"]) and set(trials)=={(m,i) for m in modes for i in range(1,6)}
            base=trials["p1",1]["values"]
            for mode in modes:
                key=seed,sh,dist,mode
                assert key not in records
                rows=[trials[mode,i] for i in range(1,6)]
                assert all(r["batch"]==2 and len(r["us"])==7 and
                           all(isfinite(v) and v>0 for v in r["us"]) for r in rows)
                v=rows[0]
                assert v["checked"]==h*o and len(v["values"])==513 and 0<=v["changed"]<=h*o
                assert all(isfinite(v[k]) and v[k]>=0 for k in ("diff2","linf","base2"))
                assert v["changed"]>=sum(a!=b for a,b in zip(v["values"],base))
                if mode=="p1":
                    assert v["changed"]==0
                if v["changed"]==0:
                    assert v["base2"]==0 and v["diff2"]==trials["p1",1]["diff2"]
                values=list(map(M["f32"],v["values"]))
                assert all(map(isfinite,values))
                if low:
                    assert values==list(map(M["bf"],values))
                assert max(abs(a-b) for a,b in zip(values,reg))<=v["linf"]+1e-9
                records[key]=dict(us=median(median(row["us"]) for row in rows),
                                  full_rel=sqrt(v["diff2"]/x["ref2"]),abs_max=v["linf"],
                                  sample_rel=M["rel"](values,ref),reg4_rel=reg_rel,
                                  p1_delta_rel=sqrt(v["base2"]/x["ref2"]),changed=v["changed"])
    assert len(records)==len(seeds)*len(shapes)*len(DIST)*len(modes)
    return records


def analyze(data,dest,shapes=SHAPES,modes=MODES,low=True):
    if not __debug__:
        raise RuntimeError("assertions required")
    runs={}
    for name,ss in zip(("measure","replicate"),BUILDS.values()):
        runs.update(parse(data/name,ss,shapes,modes,low))
    for f in ("sdk.txt","compiler.txt","resources.csv"):
        assert (data/"measure"/f).read_bytes()==(data/"replicate"/f).read_bytes()
    raw,summary=[],[]
    for sh in shapes:
        for dist in DIST:
            for tag,members in [*BUILDS.items(),("both",BUILDS)]:
                for m in modes:
                    values=[runs[s,sh,dist,m] for s in members]
                    runs[tag,sh,dist,m]=dict({k:median(v[k] for v in values) for k in FIELDS},
                                             changed=sum(v["changed"] for v in values))
            for m in modes:
                dims=dict(zip(("t","h","o"),sh),dist=dist,mode=m)
                for tag in (*SEEDS,*BUILDS):
                    raw.append(dict(**dims,tag=tag,**runs[tag,sh,dist,m]))
                def r(tag,mode):
                    return runs[tag,sh,dist,mode]
                row=dict(**dims,**r("both",m))
                staged=m in ("p1","p2","p3","p4")
                row["extra_mib"]=(int(m[1])-1)*sh[1]*sh[2]*4//2**20 if staged else None
                if m=="pack":
                    row["extra_mib"]=8*sh[0]*(sh[1]+sh[2])//2**20
                if low:
                    row["accuracy_ok"]=all(r(s,m)[k]<.0025 and r(s,m)[k]<=1.1*r(s,"p1")[k]
                                           for s in SEEDS for k in ("full_rel","sample_rel")) if staged else None
                else:
                    limit=.002 if dist=="cancel" else .0001
                    row["accuracy_ok"]=all(r(s,m)[k]<limit for s in SEEDS for k in ("full_rel","sample_rel"))
                prev="p"+str(int(m[1])-1) if staged and m!="p1" else "p1"
                for base,label in (("p1","speed"),(prev,"increment")):
                    def ratio(tag):
                        return r(tag,base)["us"]/r(tag,m)["us"]
                    row[label]=ratio("both")
                    row[label+"_gate"]=BASE["gate"]([ratio(s) for s in BUILDS],[ratio(s) for s in SEEDS])
                summary.append(row)
    for name,rows in (("runs",raw),("comparison",summary)):
        M["write"](dest/(name+".csv"),rows)


if __name__=="__main__":
    analyze(ROOT/"data",ROOT/"reports")
