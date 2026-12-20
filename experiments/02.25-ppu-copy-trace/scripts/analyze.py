"""Validate D2D payload, dependency order and overlap with upstream kernels."""
import json
from math import isfinite
from pathlib import Path
from runpy import run_path
from statistics import median

ROOT = Path(__file__).resolve().parents[1]
TRACE = run_path(str(ROOT.parent/"02.23-ppu-overlap/scripts/analyze.py"))
DIRECT = run_path(str(ROOT.parent/"02.24-ppu-direct/scripts/analyze.py"))
MODES = DIRECT["MODES"]
BASE,SHAPES,kind,end,overlap,center = (TRACE[k] for k in ("BASE","SHAPES","kind","end","overlap","center"))


def split(row):
    t,l,mode = row["t"],row["l"],row["mode"]
    pattern = "GR" if (t,l)==(128,8192) else "G"
    n = len(pattern)
    count,size_bytes = DIRECT["traffic"]((t,4096,8192,l),mode)
    size = 4*n+count+1
    events = row["events"]
    assert row["calls"]==4 and len(events)==4*size and events[0]["start"]==0
    assert all(isfinite(e["us"]) and e["us"]>0 and isfinite(e["start"]) for e in events)
    assert all(x["start"]<=y["start"] for x,y in zip(events,events[1:]))
    for i in range(4):
        group = events[i*size:(i+1)*size]
        a = [e for e in group if e["lane"]==group[-1]["lane"]]
        p = [e for e in group if e["lane"]!=group[-1]["lane"]]
        assert len(set(e["lane"] for e in group))==2
        assert "".join(map(kind,p))==pattern*4 and "".join(map(kind,a))=="C"*count+"G"
        for lane in (a,p):
            assert all(end(x)<=y["start"] for x,y in zip(lane,lane[1:]))
        if i:
            assert end(events[i*size-1])<=group[0]["start"]
        copies=a[:-1]
        assert sum(e["nbytes"] for e in copies)==size_bytes
        expect = {"pack":[8192,4096],"early":[8192,4096],"x":[8192],"gx":[],
                  "stage_x":[4096],"g":[4096]}[mode]
        assert [e["nbytes"] for e in copies]==[2*t*d for d in expect]*4
        last=end(p[-1])
        assert a[-1]["start"]>=last
        if mode=="early":
            assert all(copies[2*j]["start"]>=end(p[(j+1)*n-1]) for j in range(4))
        elif mode!="stage_x":
            assert a[0]["start"]>=last
        duration=sum(e["us"] for e in copies)
        common=overlap(p,copies)
        yield dict(copies=count,nbytes=size_bytes,copy_us=duration,overlap_us=common,
                   overlap_pct=100*common/duration if duration else 0,
                   exposed_copy_us=sum(max(0,end(e)-max(last,e["start"])) for e in copies),
                   tail_us=end(a[-1])-last,span_us=end(a[-1])-group[0]["start"])


def parse(path,seed):
    names=("before","pre-trace","after")
    BASE["VERIFY"](path,"SHA256SUMS",
                   {"events.jsonl","sdk.txt","compiler.txt",*(n+".csv" for n in names)})
    for snap in names:
        row=(path/(snap+".csv")).read_text().splitlines()[7].split(",")
        assert [v.strip() for v in row[:2]]==["7","ZW-M890P"]
        assert int(row[2])<1024 and float(row[4])==950
    paths={}
    for line in (path/"events.jsonl").read_text().splitlines():
        r=json.loads(line)
        t,l,mode=r["t"],r["l"],r["mode"]
        key=(t,l,mode)
        assert key not in paths and (t,l) in SHAPES and mode in MODES
        assert r["checked"]==4096*8192 and r["h"]==4096 and r["o"]==8192
        assert r["seed"]==seed and r["version"]==130000
        paths[key]=list(split(r))
    assert len(paths)==len(SHAPES)*len(MODES)
    return paths



def analyze(data,dest):
    if not __debug__:
        raise RuntimeError("assertions required")
    runs = {"a":parse(data/"measure",42),"b":parse(data/"replicate",142)}
    for name in ("sdk.txt","compiler.txt"):
        assert (data/"measure"/name).read_bytes()==(data/"replicate"/name).read_bytes()
    calls,summary,comparison=[],[],[]
    for t,l in SHAPES:
        med={}
        for mode in MODES:
            dims=dict(t=t,l=l,mode=mode)
            for tag,run in runs.items():
                rows=run[t,l,mode]
                calls.extend(dict(**dims,tag=tag,call=i,**v) for i,v in enumerate(rows,1))
                med[tag,mode]=center(rows)
            med["both",mode]=center([med[tag,mode] for tag in runs])
            for tag in (*runs,"both"):
                summary.append(dict(**dims,tag=tag,**med[tag,mode]))
        stage=med["both","stage_x"]
        comparison.append(dict(t=t,l=l,copy_us=stage["copy_us"],overlap_us=stage["overlap_us"],
                               overlap_a=med["a","stage_x"]["overlap_pct"],
                               overlap_b=med["b","stage_x"]["overlap_pct"],
                               max_exposed_us=max(row["exposed_copy_us"] for r in runs.values()
                                                  for row in r[t,l,"stage_x"]),
                               **{m+"_tail":med["both",m]["tail_us"] for m in MODES}))
    for name,rows in (("calls",calls),("summary",summary),("comparison",comparison)):
        BASE["write"](dest/(name+".csv"),rows)


if __name__=="__main__":
    analyze(ROOT/"data",ROOT/"reports")
