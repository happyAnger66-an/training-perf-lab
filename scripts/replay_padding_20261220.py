"""Replay all padding lessons and check sensitivity to timing windows, offline."""
import csv
import json
from pathlib import Path
from runpy import run_path
from statistics import median
import sys
from tempfile import TemporaryDirectory

ROOT=Path(__file__).resolve().parents[1]/"experiments"


def rows():
    if not __debug__:
        raise RuntimeError("assertions required")
    for n in range(127,145):
        e,=ROOT.glob(f"02.{n}-*")
        with TemporaryDirectory() as tmp:
            dest=Path(tmp)
            run_path(str(e/"scripts/analyze.py"))["analyze"](e/"data",dest)
            files=sorted(dest.glob("*.csv"))
            assert files and {x.name for x in files}=={x.name for x in (e/"reports").glob("*.csv")}
            for p in files:
                assert p.read_bytes()==(e/"reports"/p.name).read_bytes(),p.name
        if n%2==0:
            continue
        data={}
        for f in sorted((e/"data").glob("*/run-*.jsonl")):
            for x in map(json.loads,f.read_text().splitlines()):
                data.setdefault((x["seed"],x["case"]),[]).append(x)
        for c in sorted({c for s,c in data}-{"t512"}):
            for clock in ("us","wall"):
                ratios=[]
                for s in (42,43,142,143):
                    def stats(case):
                        samples=data[s,case]
                        assert len(samples)==5
                        return [median(x[clock]) for x in samples]
                    a,b=stats("t512"),stats(c)
                    ratios.append((min(a)/max(b),median(a)/median(b),max(a)/min(b)))
                yield n,c,clock,*[f"{v:.6f}" for v in (
                    min(x[0] for x in ratios),min(x[1] for x in ratios),
                    max(x[1] for x in ratios),max(x[2] for x in ratios))]


if __name__=="__main__":
    writer=csv.writer(sys.stdout,lineterminator="\n")
    writer.writerow(("lesson","case","clock","worst","seed_min","seed_max","best"))
    writer.writerows(rows())
