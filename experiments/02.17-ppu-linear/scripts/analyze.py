"""Validate training layout archives and distinguish paid vs amortized transposes."""
import csv
import json
from math import floor, isfinite
from pathlib import Path
from runpy import run_path
from statistics import median

ROOT=Path(__file__).resolve().parents[1]
VERIFY=run_path(str(ROOT.parent/"02.7-ppu-tiling/scripts/analyze.py"))["verify"]
SHAPES=[(512,2048,4096)]+[(t,4096,o) for o in (4096,8192) for t in (128,1024,4096)]
SEEDS=(42,43,142,143)
OPS=("fwd","dx","dw")


def modes(op):
    return ("direct",) if op=="dx" else ("direct","packed","online","transpose")


def sizes(shape, op):
    t,h,o=shape
    return {"fwd": (t,o,h,o*h), "dx": (t,h,o,0), "dw": (o,h,t,t*o)}[op]


def uses(direct, packed, transpose):
    """Strict win assuming a single preparation amortized over identical reuses."""
    return floor(transpose/(direct-packed))+1 if direct>packed else None


def gate(builds, seeds):
    if min(builds)>1.03 and min(seeds)>1:
        return "faster"
    if max(builds)<0.97 and max(seeds)<1:
        return "slower"
    return "inconclusive"


def verify_device(path,seeds):
    snaps=["before","after","pre-resource",*(f"pre-{s}" for s in seeds)]
    VERIFY(path,"SHA256SUMS",{
        *(s+".csv" for s in snaps),"sdk.txt","compiler.txt","resources.csv",
        *(f"run-{s}.jsonl" for s in seeds)
    })
    for name in snaps:
        with (path/(name+".csv")).open() as f:
            cards=list(csv.reader(f,skipinitialspace=True))
        assert len(cards)==8 and cards[7][:2]==["7","ZW-M890P"]
        assert int(cards[7][2])<1024 and float(cards[7][4])==950
    with (path/"resources.csv").open() as f:
        res,=csv.DictReader(f)
    assert int(res["blas_version"])>0 and int(res["sm_count"])==39 and int(res["warp"])==32


def parse(path,seeds):
    verify_device(path,seeds)
    samples={}
    for seed in seeds:
        for line in (path/f"run-{seed}.jsonl").read_text().splitlines():
            x=json.loads(line)
            shape=tuple(x[dim] for dim in ("t","h","o"))
            op,mode=x["op"],x["mode"]
            key=(seed,shape,op,mode,x["round"])
            assert key not in samples and seed==x["seed"] and shape in SHAPES
            assert op in OPS and mode in modes(op) and x["cpu"]==257
            m,n,k,elems=sizes(shape,op)
            assert x["checked"]==(elems if mode=="transpose" else m*n)
            assert x["batch"]==min(16,max(2,2*4096**3//(m*n*k)))
            assert len(x["us"])==7 and all(isfinite(t) and t>0 for t in x["us"])
            samples[key]=median(x["us"])
    expected={(s,sh,op,mode) for s in seeds for sh in SHAPES for op in OPS for mode in modes(op)}
    assert set(samples)=={(*key,r) for key in expected for r in range(1,6)}
    return {key:median(samples[(*key,r)] for r in range(1,6)) for key in expected}


def metrics(shape,op,times):
    t,h,o=shape
    m,n,k,elems=sizes(shape,op)
    direct=times["direct"]
    row=dict(t=t,h=h,o=o,op=op,m=m,n=n,k=k,direct_us=direct,direct_tf=2*m*n*k/(direct*1e6),
             extra_bytes=2*elems)
    if op!="dx":
        pack,online,tr=(times[name] for name in ("packed","online","transpose"))
        row.update(packed_us=pack,online_us=online,transpose_us=tr,
                   packed_ratio=direct/pack,online_ratio=direct/online,
                   tr_effective_gbs=4*elems/(tr*1e3))
    return row


def write(path,rows):
    fields=list(dict.fromkeys(k for row in rows for k in row))
    with path.open("w",newline="") as f:
        w=csv.DictWriter(f,fields,lineterminator="\n")
        w.writeheader()
        for row in rows:
            w.writerow({k:round(v,8) if isinstance(v,float) else v for k,v in row.items()})


def analyze(data,dest):
    if not __debug__:
        raise RuntimeError("Run without -O")
    a,b=data/"measure",data/"replicate"
    runs=parse(a,SEEDS[:2]) | parse(b,SEEDS[2:])
    for name in ("sdk.txt","compiler.txt","resources.csv"):
        assert (a/name).read_bytes()==(b/name).read_bytes()
    summary,builds,seeds=[],[],[]
    for shape in SHAPES:
        for op in OPS:
            labels=modes(op)
            raw=[dict(seed=s,**metrics(shape,op,{v:runs[s,shape,op,v] for v in labels})) for s in SEEDS]
            seeds.extend(raw)
            pair=[]
            for build,ss in [("a",SEEDS[:2]),("b",SEEDS[2:])]:
                times={v:median(runs[s,shape,op,v] for s in ss) for v in labels}
                row=dict(build=build,**metrics(shape,op,times))
                if op!="dx":
                    row["uses_estimate"]=uses(times["direct"],times["packed"],times["transpose"])
                pair.append(row)
            builds.extend(pair)
            result=metrics(shape,op,{v:median(r[v+"_us"] for r in pair) for v in labels})
            if op!="dx":
                for mode in ("packed","online"):
                    col=mode+"_ratio"
                    result[mode+"_gate"]=gate([r[col] for r in pair],[r[col] for r in raw])
                result["uses_estimate"]=None
                if result["packed_gate"]=="faster":
                    result["uses_estimate"]=max(r["uses_estimate"] for r in pair)
            summary.append(result)
    write(dest/"linear.csv",summary)
    write(dest/"builds.csv",builds)
    write(dest/"seeds.csv",seeds)


if __name__=="__main__":
    analyze(ROOT/"data",ROOT/"reports")
