"""Replay DDP bucket experiment 488."""
from pathlib import Path
from runpy import run_path

ROOT=Path(__file__).resolve().parents[1]
LIB=run_path(str(ROOT.parent/'02.487-ddp-staged-microbatches/scripts/analyze.py'))

GROUPS={'b25':25,**{k+'48'+s:48 for k in 'bqa' for s in 'NZCD'}}
PAIRS=[(k+'48'+x,k+'48'+y) for k in 'bqa' for x,y in ('NZ','CD','CN','DZ')]
PAIRS.extend(('a48'+s,'q48'+s) for s in 'NZCD')
analyze=LIB['analyze']


def check(r):
    suffix=r['case'].split('_')[0][-1]
    if (r['view'],r['clear'])!=(suffix not in 'CD',suffix not in 'ZD'):
        raise ValueError('bad grad policy')
    return {}


def main(dest):
    LIB['analyze'](ROOT,dest,488,groups=GROUPS,modes=('e001',),pairs=PAIRS,extra=check)


if __name__=='__main__':
    main(ROOT/'reports')
