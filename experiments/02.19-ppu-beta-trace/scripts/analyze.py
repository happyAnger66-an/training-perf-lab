"""Check the event sequence per call, including all warm-state beta=1 paths."""
import json
from math import isfinite
from pathlib import Path
from runpy import run_path
from statistics import median

ROOT=Path(__file__).resolve().parents[1]
BASE=run_path(str(ROOT.parent/"02.18-ppu-dw/scripts/analyze.py"))
SHAPES=BASE["SHAPES"]
EXPECTED={"zero":"G","one":"G","add":"A","separate":"GGAGAGA","beta":"GGGG","joined":"G"}


def parse(path,seed):
    names=("before","pre-trace","after")
    BASE["BASE"]["VERIFY"](path,"SHA256SUMS",
        {"events.jsonl","sdk.txt","compiler.txt",*(n+".csv" for n in names)})
    for snap in names:
        row=(path/(snap+".csv")).read_text().splitlines()[7].split(",")
        assert [v.strip() for v in row[:2]]==["7","ZW-M890P"]
        assert int(row[2])<1024 and float(row[4])==950
    paths={}
    for line in (path/"events.jsonl").read_text().splitlines():
        r=json.loads(line)
        sh=tuple(r[k] for k in ("t","h","o"))
        mode=r["mode"]
        assert sh in SHAPES and mode in EXPECTED and (sh,mode) not in paths
        assert r["checked"]==sh[1]*sh[2] and r["seed"]==seed and r["version"]==130000
        events=r["events"]
        size=len(EXPECTED[mode])
        assert r["calls"]==4 and len(events)==4*size
        assert events[0]["start"]==0
        for i,e in enumerate(events):
            assert isfinite(e["us"]) and e["us"]>0 and isfinite(e["start"])
            if i:
                prev=events[i-1]
                assert e["start"]+0.01>=prev["start"]+prev["us"]
            tag=EXPECTED[mode][i%size]
            assert e["name"].startswith("gemm_" if tag=="G" else "sum4(")
            for key in ("name","grid","block"):
                assert e[key]==events[i%size][key]
        paths[sh,mode]=[events[i:i+size] for i in range(0,len(events),size)]
    assert set(paths)=={(s,v) for s in SHAPES for v in EXPECTED}
    for sh in SHAPES:
        for key in ("name","grid","block"):
            g=paths[sh,"zero"][0][0][key]
            a=paths[sh,"add"][0][0][key]
            for mode in ("separate","beta","one"):
                for e,tag in zip(paths[sh,mode][0],EXPECTED[mode]):
                    assert e[key]==(g if tag=="G" else a)
    return paths


def analyze(data,dest):
    if not __debug__:
        raise RuntimeError("Use default assertions")
    captures=[parse(data/"measure",42),parse(data/"replicate",142)]
    paths,positions=[],[]
    for s in SHAPES:
        t,h,o=s
        for mode,tags in EXPECTED.items():
            groups=[c[s,mode] for c in captures]
            def duration(calls):
                return median(sum(e["us"] for e in call) for call in calls)
            def span(calls):
                return median(call[-1]["start"]+call[-1]["us"]-call[0]["start"] for call in calls)
            paths.append(dict(t=t,h=h,o=o,mode=mode,kernels=len(tags),sequence=tags,
                              first_us=duration(groups[0]),repeat_us=duration(groups[1]),
                              device_us=median(map(duration,groups)),span_us=median(map(span,groups))))
            for idx,tag in enumerate(tags):
                a,b=[calls[0][idx] for calls in groups]
                assert all(a[k]==b[k] for k in ("name","grid","block"))
                med=[median(call[idx]["us"] for call in calls) for calls in groups]
                positions.append(dict(t=t,h=h,o=o,mode=mode,position=idx+1,kind=tag,
                                      first_us=med[0],repeat_us=med[1],device_us=median(med),
                                      kernel=a["name"],grid="x".join(map(str,a["grid"])),
                                      block="x".join(map(str,a["block"]))))
    BASE["BASE"]["write"](dest/"paths.csv",paths)
    BASE["BASE"]["write"](dest/"events.csv",positions)
    # Compare the three post-first GEMM calls, always inside the full four-batch sequence.
    costs=[]
    for t,h,o in SHAPES:
        def subset(mode,tag):
            return [r["device_us"] for r in positions if r["t"]==t and r["o"]==o
                    and r["mode"]==mode and r["kind"]==tag and r["position"]>1]
        zero=median(subset("separate","G"))
        add=median(subset("separate","A"))
        one=median(subset("beta","G"))
        costs.append(dict(t=t,h=h,o=o,zero_us=zero,add_us=add,one_us=one,
                          delta_us=one-zero,delta_over_add=(one-zero)/add))
    BASE["BASE"]["write"](dest/"cost.csv",costs)


if __name__=="__main__":
    analyze(ROOT/"data",ROOT/"reports")
