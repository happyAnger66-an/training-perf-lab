"""Replay DDP bucket experiment 480."""
from pathlib import Path
from runpy import run_path

ROOT=Path(__file__).resolve().parents[1]
LIB=run_path(str(ROOT.parent/'02.478-ddp-bucket-rows/scripts/analyze.py'))

CAPS=(25,48,52,64)
GROUPS={k+str(v):v for v in CAPS for k in 'bs'}
PAIRS=[('s'+str(c),'b'+str(c)) for c in CAPS]
PAIRS.extend((p+'64',p+str(c)) for c in (25,48,52) for p in 'bs')
analyze=LIB['analyze']


def check(r):
    m=r['rows']
    expected=[[0,m//4],[m//4,m]]
    if r['case'].lstrip('v').startswith('s'):
        expected.reverse()
    if r['spans']!=expected:
        raise ValueError('microbatch order')


def main(dest):
    LIB['analyze'](ROOT,dest,480,groups=GROUPS,rows=(4096,8192),pairs=PAIRS,check=check)


if __name__=='__main__':
    main(ROOT/'reports')
