"""Replay an independent set of 16-rank training runs."""
from pathlib import Path
from runpy import run_path
import sys

ROOT=Path(__file__).resolve().parents[1]
LIB=run_path(str(ROOT.parent/'02.400-ddp-row-redistribution/scripts/analyze.py'))


SIZES=[4096,4224,4352,4480,5120,7168]
CASES={f'{pattern}_{mode}':(pattern,mode) for pattern in ('aligned','rotating')
       for mode in ('local','direct','budget','large')}
CASES['even_oracle']=('even','oracle')


def layout(scheme,rank,i,cross):
    pattern,mode=scheme
    pair=rank%8
    n=4096 if pattern=='even' else SIZES[(i+(pair if pattern=='rotating' else 0))%len(SIZES)]
    if mode=='budget':
        mode='direct' if n>=4480 else 'local'
    if mode=='large':
        mode='direct' if n>=5120 else 'local'
    return LIB['plan']((range(8),[n],mode),rank,i,cross)


def main(dest):
    rows=LIB['replay'](ROOT,dest,407,CASES,cross=True,layout=layout)
    LIB['BASE']['write'](dest/'strategy.csv',[r for r in rows if r['case']!='even_oracle'])

if __name__=='__main__':
    main(Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/'reports')
