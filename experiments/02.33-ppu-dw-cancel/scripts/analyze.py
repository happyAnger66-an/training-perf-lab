"""Audit cancellation from the actual quantized partial dot products."""
import json
from math import fsum,sqrt
from pathlib import Path
from runpy import run_path

ROOT=Path(__file__).resolve().parents[1]
M=run_path(str(ROOT.parent/"02.32-ppu-dw-rounding/scripts/analyze.py"))
MODES=(*M["MODES"],"reorder16")


def cancellation(dots):
    if not all(row[0]==-row[2] for row in dots):
        raise ValueError("first and third contributions do not cancel")
    residual=sqrt(fsum(fsum(d)**2 for d in dots))
    scale=fsum(sqrt(fsum(x*x for x in v)) for v in zip(*dots,strict=True))
    return residual/scale


def analyze(data,dest):
    M["analyze"](data,dest,MODES,stress=True)
    results=[]
    for name,seeds in zip(("measure","replicate"),M["BUILDS"].values()):
        for seed in seeds:
            for line in (data/name/f"run-{seed}.jsonl").read_text().splitlines():
                x=json.loads(line)
                dots=[v[2:] for v in x["dots"]]
                ratio=cancellation(dots)
                assert 0<ratio<.01
                results.append(dict(t=x["t"],seed=seed,residual_fraction=ratio,
                                    amplification=1/ratio))
    M["write"](dest/"residual.csv",results)


if __name__=="__main__":
    analyze(ROOT/"data",ROOT/"reports")
