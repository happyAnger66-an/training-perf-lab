"""Validate row assignments, event lifetimes and per-window memory counters."""
from pathlib import Path
from runpy import run_path
import sys

ROOT=Path(__file__).resolve().parents[1]
LIB=run_path(str(ROOT.parent/'02.431-ddp-skew-order/scripts/analyze.py'))
PERIOD={'fixed':6,'three':3,'two':2,'alternate':1}
CASES={f'{policy}_{mode}':(policy,mode) for policy in PERIOD
       for mode in ('loader','pin','slot2')}


def layout(scheme,rank,i,cross):
    policy,mode=scheme
    reverse=(rank%8+i//PERIOD[policy])%2
    a=4096*((rank//8)^reverse)
    return [a,a+4096,0,7168,rank^8,'direct']


def main(dest):
    rows=LIB['replay'](dest,ROOT,432,CASES,layout=layout)
    if any((r['worst_rank_MiB'],r['left_MiB'],r['total_MiB'])!=(24,192,144) for r in rows):
        raise ValueError('unequal work')
    return rows


if __name__=='__main__':
    main(Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/'reports')
