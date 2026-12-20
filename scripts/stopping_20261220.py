"""Rebuild timing and confirmation counts for independent training and online validation."""
import csv
from pathlib import Path
from statistics import median

ROOT=Path(__file__).resolve().parents[1]
LESSONS=range(253,268,2)


def read(n,file):
    d,=(ROOT/"experiments").glob(f"02.{n}-*")
    with (d/"reports"/(file+".csv")).open() as f:
        return list(csv.DictReader(f))


def counts():
    for n in LESSONS:
        fixed=read(n,"windows")
        live=read(n,"online") if n>=257 else []
        steady=60*len(set(x["case"] for x in fixed))
        stopped=5*len(live)
        short=5*len(fixed)
        evaluations=5*sum(int(x["checks"]) for x in live)
        steps=steady*768+5*sum(int(x["steps"]) for x in fixed+live)
        yield dict(lesson=n,steady=steady,short=short,online=stopped,
                   evaluations=evaluations,training_steps=steps,
                   training_gemms=5*steps,validation_gemms=2*evaluations,
                   timed_gemms=5*steps+2*evaluations)


def outcomes():
    for n in LESSONS:
        fixed=read(n,"stopping")
        for x in fixed:
            x.update(mode="offline",grid="-",hit=int(x["steps"])>0)
        rows=fixed+(read(n,"online") if n>=257 else [])
        for case,grid,mode in sorted(set((v["case"],v["grid"],v["mode"]) for v in rows)):
            group=[v for v in rows if (v["case"],v["grid"],v["mode"])==(case,grid,mode)]
            for tag,members in (("A",("42","43")),("B",("142","143")),("all",("42","43","142","143"))):
                sub=[v for v in group if v["seed"] in members]
                assert len(sub)==len(members)
                # Unreached offline targets have no measured first-hit latency.
                times=[float(v["wall_us"]) for v in sub if v["wall_us"]!=""]
                yield dict(lesson=n,case=case,grid=grid,mode=mode,tag=tag,
                           samples=len(sub),hit=sum(int(v["hit"]) for v in sub),
                           confirmed=sum(int(v["confirmed"]) for v in sub),
                           measured=len(times),wall_ms=median(times)/1000 if times else "")


def write(f,fn):
    data=list(fn())
    writer=csv.DictWriter(f,fieldnames=data[0],lineterminator="\n")
    writer.writeheader()
    writer.writerows(data)


if __name__=="__main__":
    for fn in (counts,outcomes):
        with (ROOT/"reports"/f"stop-{fn.__name__}-20261220.csv").open("w") as stream:
            write(stream,fn)
