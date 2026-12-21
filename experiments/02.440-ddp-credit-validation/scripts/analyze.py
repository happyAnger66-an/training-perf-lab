"""Validate 16 ranks, five credit depths and full-window allocator peaks."""
from pathlib import Path
from runpy import run_path
import sys

ROOT=Path(__file__).resolve().parents[1]
LIB=run_path(str(ROOT.parent/'02.430-ddp-host-policy/scripts/analyze.py'))
MODEL=run_path(str(ROOT.parent/'02.437-ddp-size-class-model/scripts/analyze.py'))
SIZES=(6145,6913,4168,5119,6143,7160,5121,5889,7041,4863,6657,5633)
CASES={f'{policy}_{mode}':(policy,mode) for policy in ('fixed','alternate')
       for mode in ('loader','pin','keep1','cap1','cap2','cap3','cap4','cap6')}


def layout(scheme,rank,i,cross):
    n=SIZES[(rank%8+i)%12]
    side=(rank//8)^((rank+i)%2 if scheme[0]=='alternate' else 0)
    a=side*4096
    return [a,a+4096,0,n,rank^8,'direct']


def metrics(r):
    t=r['trace']
    mode=r['case'].split('_')[1]
    k=int(mode[3:]) if mode.startswith('cap') else 0
    if (t['cap'],t['joins'],t['submitted'])!=(k,12-k if k else 0,12 if k else 0):
        raise ValueError('incorrect reuse count')
    before=t['before']['active_bytes.current']
    return dict(LIB['R']['LIB']['stats'](r),joined_us=t['join_ns']/12000,
                extra=(t['allocator']['active_bytes.peak']-before)/2**20,baseline=before/2**20)


def main(dest):
    dest.mkdir(exist_ok=True,parents=True)
    rows=[r for p in 'hp' for t in 'AB' for r in LIB['process'](ROOT,p,t,440,CASES,12,7,True,layout,metrics=metrics)]
    raw=MODEL['compare'](ROOT,440,'hp',4480)
    write=LIB['BASE']['write']
    write(dest/'timing.csv',rows)
    write(dest/'paired.csv',raw)
    write(dest/'summary.csv',MODEL['summarize'](raw))


if __name__=='__main__':
    main(Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/'reports')
