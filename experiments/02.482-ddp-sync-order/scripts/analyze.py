"""Replay DDP bucket experiment 482."""
from pathlib import Path
from runpy import run_path

ROOT=Path(__file__).resolve().parents[1]
LIB=run_path(str(ROOT.parent/'02.480-ddp-microbatch-order/scripts/analyze.py'))

CAPS=(25,48,64)
GROUPS={k+str(v):v for v in CAPS for k in ('b','s','ab','as')}
PAIRS=[(x+str(c),y+str(c)) for c in CAPS for x,y in (('s','b'),('as','ab'),('ab','b'),('as','s'))]


def check(r):
    g=r['case']
    LIB['check'](dict(r,case=g.lstrip('a')))
    if r['calls']!=len(r['buckets'])*(1+g.startswith('a')):
        raise ValueError('incorrect reduction count')


def main(dest):
    LIB['analyze'](ROOT,dest,482,groups=GROUPS,rows=(4096,8192),pairs=PAIRS,check=check)


if __name__=='__main__':
    main(ROOT/'reports')
