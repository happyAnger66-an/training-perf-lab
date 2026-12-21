"""Replay DDP bucket experiment 490."""
from pathlib import Path
from runpy import run_path

ROOT=Path(__file__).resolve().parents[1]
LIB=run_path(str(ROOT.parent/'02.488-ddp-gradient-storage/scripts/analyze.py'))

GROUPS={'b25':25,**{k+'48'+s:48 for k in 'bqaur' for s in 'NZ'}}
PAIRS=[(k+'48N',k+'48Z') for k in 'bqaur']
PAIRS.extend((a+'48'+s,b+'48'+s) for s in 'NZ' for a,b in ('aq','ur','bq'))
analyze=LIB['analyze']


def check(r):
    LIB['check'](r)
    if r['storages']!=([] if r['clear'] else [48*2**20,16*2**20]):
        raise ValueError('unexpected starting storage')
    return {}


def main(dest):
    LIB['analyze'](ROOT,dest,490,groups=GROUPS,modes=('e001',),pairs=PAIRS,extra=check)


if __name__=='__main__':
    main(ROOT/'reports')
