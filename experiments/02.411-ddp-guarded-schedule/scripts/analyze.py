"""Replay an independent set of 16-rank training runs."""
from pathlib import Path
from runpy import run_path
import sys

ROOT=Path(__file__).resolve().parents[1]
LIB=run_path(str(ROOT.parent/'02.400-ddp-row-redistribution/scripts/analyze.py'))


SIZES=[4352,4160,6656,4320,5248,4416,4224,4480,4608,4096,4288,4736]
CASES={f'{pattern}_{mode}':(pattern,mode) for pattern in ('aligned','rotating')
       for mode in ('local','direct','logical_budget','guard_budget','early_budget')}
CASES['even_oracle']=('even','oracle')


def layout(scheme,rank,i,cross):
    pattern,mode=scheme
    pair=rank%8
    n=4096 if pattern=='even' else SIZES[(i+(pair if pattern=='rotating' else 0))%len(SIZES)]
    if mode.endswith('_budget'):
        cutoff={'guard_budget':4224,'early_budget':4160,'logical_budget':4448}[mode]
        mode='direct' if n>cutoff else 'local'
    return LIB['plan']((range(8),[n],mode),rank,i,cross)


def main(dest):
    rows=LIB['replay'](ROOT,dest,411,CASES,cross=True,layout=layout)
    LIB['BASE']['write'](dest/'strategy.csv',[r for r in rows if r['case']!='even_oracle'])

if __name__=='__main__':
    main(Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/'reports')
