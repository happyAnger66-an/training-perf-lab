"""Compare common controls across 02.59–02.62 without pooling experimental arms."""
import csv
import itertools
import json
from pathlib import Path
from runpy import run_path
from tempfile import TemporaryDirectory

ROOT=Path(__file__).resolve().parents[1]
MODULES={n:run_path(str(next(ROOT.parent.glob(f"02.{n}-*"))/"scripts/analyze.py"))
         for n in range(59,63)}
MODES=("direct","wide")
M=MODULES[61]


def read_rows(path):
    with path.open() as f:
        yield from csv.DictReader(f)


def replay(n):
    # Reproduce regular and traced statistics from verified raw inputs.
    records,spans,checks,labels={},{},{},{}
    for lesson in (n,n+1):
        data=MODULES[lesson]["ROOT"]/"data"
        with TemporaryDirectory() as d:
            dest=Path(d)
            MODULES[lesson]["analyze"](data,dest)
            for path in dest.glob("*.csv"):
                assert path.read_bytes()==(data.parent/"reports"/path.name).read_bytes()
            if lesson==n:
                for r in read_rows(dest/"runs.csv"):
                    if r["stage"]=="full":
                        for mode in MODULES[n]["MODES"]:
                            key=int(r["t"]),int(r["l"]),int(r["p"]),mode,r["tag"]
                            records[key]=float(r[mode+"_us"])
            else:
                for r in read_rows(dest/"summary.csv"):
                    key=int(r["t"]),int(r["l"]),int(r["p"]),r["mode"],r["tag"]
                    spans[key]=float(r["span_us"])
        for path in data.glob("*/*.jsonl"):
            for x in map(json.loads,path.read_text().splitlines()):
                if x["mode"] not in MODES:
                    continue
                key=x["t"],x["l"],x["p"],x["mode"],str(x["seed"])
                if lesson==n:
                    if not x["full"] or x["round"]!=1:
                        continue
                else:
                    labels[key]=[x["labels"][idx] for idx,_,_ in x["events"]]
                values=tuple(x[k] for k in ("ref","norm","scale","changed","checked","g_checked","ld"))
                assert checks.setdefault(key,values)==values
    assert len(checks)==96 and len(labels)==48
    return records,spans,checks,labels


def analyze(dest):
    if not __debug__:
        raise RuntimeError("assertions required")
    a,u,x,g=replay(59)
    b,v,y,h=replay(61)
    assert x==y and g==h
    rows=[]
    for t,l,p in itertools.product(M["TS"],M["LS"],M["PARTS"]):
        def gate(source):
            def ratio(tag):
                return source[t,l,p,"direct",str(tag)]/b[t,l,p,"repack",str(tag)]
            return M["BASE"]["gate"]([ratio(s) for s in M["BUILDS"]],[ratio(s) for s in M["SEEDS"]])
        for mode,tag in itertools.product(MODES,M["BUILDS"]):
            key=t,l,p,mode,tag
            change=b[key]/a[key]-1
            delta=v[key]/u[key]-1
            rows.append(dict(t=t,l=l,p=p,mode=mode,build=tag,us59=a[key],us61=b[key],
                             event_delta=change,span_delta=delta,flag=int(abs(change)>.03 or abs(delta)>.05),
                             paired=gate(b) if mode=="direct" else "",
                             sensitivity=gate(a) if mode=="direct" else ""))
    M["write"](dest/"controls.csv",rows)


if __name__=="__main__":
    analyze(ROOT/"reports")
