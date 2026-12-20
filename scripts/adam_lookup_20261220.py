"""Summarize AdamW coefficient lookup and fallback phases with paired trace bias."""
import csv
import json
from pathlib import Path
from runpy import run_path
from statistics import mean,median

ROOT=Path(__file__).resolve().parents[1]


def read(home,filename):
    with (home/"reports"/filename).open() as f:
        return list(csv.DictReader(f))


def summarize(n):
    folder,=(ROOT/"experiments").glob(f"02.{n}-*")
    prof,=(ROOT/"experiments").glob(f"02.{n+1}-*")
    spec=run_path(str(folder/"scripts/analyze.py"))
    rows=read(prof,"calls.csv")
    bias={(x["case"],x["tag"]):float(x["bias"]) for x in read(prof,"summary.csv")}
    times={x["case"]:x for x in read(folder,"comparison.csv") if x["clock"]=="event"}
    probes=[x for f in (folder/"data").glob("*/run-*.jsonl")
            for x in map(json.loads,f.read_text().splitlines()) if x["round"]==1]
    for c in spec["CASES"]:
        lim=spec["LIMITS"][int(c.split("_")[1])]
        assert all(x["probe"]["limit"]==lim for x in probes if x["case"]==c)
        init=[x["probe"]["init_ns"]/1000 for x in probes if x["case"]==c]
        assert len(init)==4
        data=[x for x in rows if x["case"]==c]
        valid=[x for x in data if abs(bias[c,x["tag"]])<=.05]
        seq=[float(x["finish_us"]) for x in valid]
        assert len(seq) in (0,768,1536)
        def phase(lo,hi):
            v=[float(x["finish_us"]) for x in valid if lo<=int(x["call"])<=hi]
            return mean(v) if v else ""
        yield dict(lesson=n,case=c,limit=lim,bytes=8*lim,fallback_steps=max(0,769-lim),
                   init_us=median(init),step_us=times[c]["us"],speed=times[c]["speed"],
                   valid_builds=len(seq)//768,max_bias=max(abs(bias[c,k]) for k in ("a","b")),
                   finish_1_255=phase(1,255),finish_256_511=phase(256,511),
                   finish_512_767=phase(512,767),finish_768=phase(768,768),
                   finish_all=phase(1,768))


def factorial(n):
    base,=(ROOT/"experiments").glob(f"02.{n}-*")
    data=read(base,"comparison.csv")+read(base,"runs.csv")
    for clock in ("event","wall"):
        for tag in ("42","43","142","143","a","b","both"):
            d={r["case"]:float(r["us"]) for r in data if r["clock"]==clock and r["tag"]==tag}
            full,table,pair,both=[d[f"t540_{i}"] for i in range(4)]
            delta=(full-both)-(full-table)-(full-pair)
            yield dict(lesson=n,clock=clock,tag=tag,baseline_us=full,table_us=table,pair_us=pair,
                       joint_us=both,saved_us=full-both,interaction_us=delta,
                       fraction=delta/full,additive=int(abs(delta/full)<.01),speed=full/both)


def write(rows,out):
    w=csv.DictWriter(out,fieldnames=rows[0],lineterminator="\n")
    w.writeheader()
    for r in rows:
        w.writerow({k:f"{v:.6f}" if isinstance(v,float) else v for k,v in r.items()})


if __name__=="__main__":
    with (ROOT/"reports/adam-lookup-20261220.csv").open("w") as out:
        write([row for n in (209,211,213,215) for row in summarize(n)],out)
    with (ROOT/"reports/adam-factorial-20261220.csv").open("w") as out:
        write([row for n in (213,215) for row in factorial(n)],out)
