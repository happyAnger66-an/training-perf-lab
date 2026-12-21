"""Replay DDP bucket experiment 481."""
from pathlib import Path
from runpy import run_path

ROOT=Path(__file__).resolve().parents[1]
LIB=run_path(str(ROOT.parent/'02.480-ddp-microbatch-order/scripts/analyze.py'))

GROUPS={'b25':25,**{k+str(v):v for v in (48,52,64) for k in ('vb','vs')}}
PAIRS=[('vs'+str(c),'vb'+str(c)) for c in (48,52,64)]
PAIRS.extend((p+'64',p+str(c)) for c in (48,52) for p in ('vb','vs'))


def main(dest):
    LIB['analyze'](ROOT,dest,481,groups=GROUPS,rows=(4096,8192),pairs=PAIRS,check=LIB['check'],track=True)


if __name__=='__main__':
    main(ROOT/'reports')
