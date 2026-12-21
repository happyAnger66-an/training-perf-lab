"""Predict peak memory from first microbatch size under two clearing policies."""
from pathlib import Path
from runpy import run_path
import sys

LIB=run_path(str(Path(__file__).resolve().parents[2]/'02.490-ddp-preserved-views/scripts/bench.py'))
CUTS=(1024,1536,2048,2304,2560,2816,3072)


def split(g):
    if g[0]=='b':
        return [(0,4096)]
    c=int(g[1:-1])
    return [(0,c),(c,4096)]


def run(number=491,cuts=CUTS,policies='NZ',modes=('e001',),steps=12,repeats=7):
    groups={'b25':25,**{f'm{c}{s}':48 for c in cuts for s in policies}}
    LIB['run'](Path(sys.argv[1]),sys.argv[2],number=number,groups=groups,split=split,
               modes=modes,steps=steps,repeats=repeats)


if __name__=='__main__':
    run()
