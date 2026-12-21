"""Recompute capture-to-first-window results from raw host clocks."""
import csv
import json
from pathlib import Path
from runpy import run_path
from statistics import median

ROOT=Path(__file__).resolve().parents[1]
LESSONS=range(299,310,2)
WRITE=run_path(str(ROOT/"scripts/banks_20261220.py"))["write"]


def collect(n):
    path,=(ROOT/"experiments").glob(f"02.{n}-*")
    cfg=run_path(str(path/"scripts/analyze.py"))
    with (path/"reports"/"comparison.csv").open() as f:
        timing={(r["case"],r["clock"]):r for r in csv.DictReader(f)}
    with (path/"reports"/"runs.csv").open() as f:
        run={(r["case"],r["tag"]):float(r["us"]) for r in csv.DictReader(f) if r["clock"]=="event"}
    trace,=(ROOT/"experiments").glob(f"02.{n+1}-*")
    with (trace/"reports"/"summary.csv").open() as f:
        phases={(r["case"],r["tag"]):r for r in csv.DictReader(f)}
    data={}
    order={}
    for f in path.glob("data/*/run-*.jsonl"):
        for row in map(json.loads,f.read_text().splitlines()):
            if row["round"]!=1:
                continue
            k=row["case"],row["seed"]
            assert k not in data
            p=row["probe"]
            r=p["first"]
            assert r["byte_diff"]==0 and r["steps"]==768
            assert r["total_ns"]==r["setup_ns"]+r["window_ns"]
            assert min(r["setup_ns"],r["window_ns"])>0
            data[k]=r
            order[k]=1+sum(seed==k[1] for _,seed in order)
    for j,c in enumerate(cfg["CASES"]):
        samples=[]
        e,w=timing[c,"event"],timing[c,"wall"]
        for s in cfg["SEEDS"]:
            r=data[c,s]
            assert order[c,s] in range(1,len(cfg["CASES"])+1)
            ref=data[cfg["CASES"][0],s]["total_ns"]
            samples.append(dict(lesson=n,case=c,seed=cfg["SEED_OFFSET"]+s,
                                position=order[c,s],setup_ms=r["setup_ns"]/1e6,window_ms=r["window_ns"]/1e6,
                                total_ms=r["total_ns"]/1e6,paired_drop=1-r["total_ns"]/ref))
        drop=[x["paired_drop"] for x in samples]
        merged=dict(lesson=n,case=c,banks=cfg["BANKS"][j],graphs=cfg["STRATEGIES"][j][1],
                    transfers=cfg["TRANSFERS"][j],seed_offset=cfg["SEED_OFFSET"],
                    steady_event_us=float(e["us"]),steady_wall_ms=.768*float(w["us"]),
                    steady_gate=e["gate"],first_pass=int(min(drop)>.03),
                    drop_low=min(drop),drop_high=max(drop))
        for field in ("setup_ms","window_ms","total_ms"):
            merged[field]=median(x[field] for x in samples)
        if j==0:
            direct=merged
        merged["first_speed"]=direct["total_ms"]/merged["total_ms"]
        # Further complete windows are a model, not a timer observation.
        for additional in (9,99):
            a=direct["total_ms"]+additional*direct["steady_wall_ms"]
            b=merged["total_ms"]+additional*merged["steady_wall_ms"]
            merged[f"modeled_speed_{additional+1}"]=a/b
        depth=cfg["DEPTH"][j]
        aux=cfg["AUX"][j]
        source="resident" if not depth else ("D2D" if "HOST_PINNED" not in cfg else
                                             "H2D-pinned" if cfg["HOST_PINNED"] else "H2D-pageable")
        merged.update(depth=depth,aux=aux,stage_bytes=depth*6635520,source=source,
                      bytes_per_window=637009920 if depth else 0)
        bias=max(abs(float(phases[c,t]["bias"])) for t in ("a","b"))
        merged["max_bias"]=bias
        merged["copy_stream"]=float(phases[c,"both"]["copy_stream"])
        for k in ("copy_us","overlap_us","exposed_us","gap_us","span_us","fwd_us","dw_us"):
            merged[k]=float(phases[c,"both"][k]) if bias<=.05 else ""
        if bias<=.05 and depth:
            merged["overlap_fraction"]=merged["overlap_us"]/merged["copy_us"]
        else:
            merged["overlap_fraction"]=""
        # Compare equal buffer counts and include the sequential single-slot control.
        for what,ref in (("single",1),("dual",next(k for k,d in enumerate(cfg["DEPTH"]) if d==2 and cfg["AUX"][k])),("serial",next((k for k,d in enumerate(cfg["DEPTH"]) if d==depth and not cfg["AUX"][k]),j))):
            base=timing[cfg["CASES"][ref],"event"]
            merged[what+"_speed"]=float(base["us"])/float(e["us"])
            def ratio(tag):
                return run[cfg["CASES"][ref],str(tag)]/run[c,str(tag)]
            merged[what+"_a"]=ratio("a")
            merged[what+"_b"]=ratio("b")
            merged[what+"_gate"]=cfg["BASE"]["gate"]([ratio(t) for t in ("a","b")],
                                                       [ratio(t) for t in cfg["SEEDS"]])
        yield merged,samples


def generate():
    items=[pair for n in LESSONS for pair in collect(n)]
    yield "summary",[s for s,_ in items]
    yield "pairs",[r for _,pairs in items for r in pairs]


if __name__=="__main__":
    for name,rows in generate():
        with (ROOT/"reports"/f"dual-{name}-20261220.csv").open("w") as f:
            WRITE(f,rows)
