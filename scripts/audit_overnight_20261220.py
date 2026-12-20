"""Audit Dec 20–21 rounds 1–38. Count groups, not individual output tensors."""
import csv
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
TRACE_ONLY={19,23,25,28,29,30}


def counts(n,x):
    """Return validated groups, transpose checks, windows, GEMMs, trace checks."""
    if n in TRACE_ONLY:
        assert x["events"] and x["calls"]>0
        return 0,0,0,0,1
    windows=len(x["us"])+len(x.get("stages_us",[]))
    assert windows in (7,14)
    batch=x.get("batch",1)
    mode=x.get("mode")
    if n==17 and mode=="transpose":
        return 0,1,windows,0,0
    if n<=17:
        per=1
    elif n==18:
        per={"separate":4,"beta":4,"joined":1}[mode]
    elif n==20:
        per={"beta":4,"joined":1,"pack2":2,"pack4":1}[mode]
    elif n==21:
        per=len(x["plan"])
    elif n==22:
        per={"serial":8,"beta":8,"pairs":6,"pack":5,"early":5}[mode]
    elif n==24:
        per=5
    elif n in (26,27):
        per={"beta":12,"defer":9,"head":7,"front":7,"front_fork":7,"pairs":7,
             "full":6,"full_fork":6,"w_first":6}[mode]
    else:
        raise ValueError(n)
    return 1,0,windows,windows*batch*per,0


def audit():
    if not __debug__:
        raise RuntimeError("assertions required")
    total=[0]*5
    for n in range(12,31):
        root,=(ROOT/"experiments").glob(f"02.{n}-*")
        folders=[root/"data"]
        if n==12:
            folders.append(root/"data-repeat")
        pattern="events.jsonl" if n in TRACE_ONLY else "run-*.jsonl"
        files=sorted(p for folder in folders for p in folder.rglob(pattern))
        assert len(files)==(2 if n in TRACE_ONLY else 8 if n==16 else 4)
        rows=[counts(n,json.loads(line)) for f in files for line in f.read_text().splitlines()]
        sums=[sum(v) for v in zip(*rows,strict=True)]
        assert len(sums)==5
        total=[a+b for a,b in zip(total,sums)]
        yield (f"02.{n}",*sums)
    yield ("total",*total)


def write(out):
    w=csv.writer(out,lineterminator="\n")
    w.writerow(("lesson","regular_checks","transpose_checks","windows","timed_gemms","trace_checks"))
    w.writerows(audit())


if __name__=="__main__":
    write(sys.stdout)
