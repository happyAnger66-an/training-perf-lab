"""Validate 16 ranks, four lookahead depths and full-window allocator peaks."""
from pathlib import Path
from runpy import run_path
import sys

ROOT=Path(__file__).resolve().parents[1]
LIB=run_path(str(ROOT.parent/'02.430-ddp-host-policy/scripts/analyze.py'))
MODEL=run_path(str(ROOT.parent/'02.437-ddp-size-class-model/scripts/analyze.py'))
SIZES=(6145,6913,4168,5119,6143,7160,5121,5889,7041,4863,6657,5633)
CASES={f'{policy}_{mode}':(policy,mode) for policy in ('fixed','alternate')
       for mode in ('loader','pin','keep1','cap6','two','three','five')}


def layout(scheme,rank,i,cross):
    n=SIZES[(rank%8+i)%12]
    side=(rank//8)^((rank+i)%2 if scheme[0]=='alternate' else 0)
    a=side*4096
    return [a,a+4096,0,n,rank^8,'direct']


from statistics import mean,median
import json

DEPTH={'cap6':1,'two':2,'three':3,'five':5}


def metrics(r):
    t=r['trace']
    mode=r['case'].split('_')[1]
    k=6 if mode in DEPTH else 0
    if k and t['depth']!=DEPTH[mode]:
        raise ValueError('depth mismatch')
    if (t['cap'],t['joins'],t['submitted'])!=(k,12-k if k else 0,12 if k else 0):
        raise ValueError('incorrect reuse count')
    before=t['before']['active_bytes.current']
    return dict(LIB['R']['LIB']['stats'](r),joined_us=t['join_ns']/12000,
                extra=(t['allocator']['active_bytes.peak']-before)/2**20,baseline=before/2**20)


def main(dest):
    dest.mkdir(exist_ok=True,parents=True)
    rows=[r for p in 'hp' for t in 'AB' for r in LIB['process'](ROOT,p,t,441,CASES,12,7,True,layout,metrics=metrics)]
    raw=[]
    summary=[]
    for p in 'hp':
      for t in 'AB':
        wall={}
        for f in (ROOT/'data'/p/('28'+t)).glob('rank-*.jsonl'):
            for r in map(json.loads,f.read_text().splitlines()):
                c=r['case']
                name,mode=c.split('_')
                if mode not in DEPTH:
                    continue
                key=c,r['rep']
                wall[key]=max(wall.get(key,0),r['total'])
                lengths=[s[3] if not s[0] else 8192-s[3] for s in r['schedule']]
                _,pred=MODEL['forecast'](lengths,6)
                actual=metrics(r)['extra']
                raw.append(dict(platform=p,trial=t,case=c,rank=r['rank'],rep=r['rep'],
                                pred=pred/2**20,actual=actual,err=pred/2**20-actual))
        for c in CASES:
            name,mode=c.split('_')
            if mode not in DEPTH:
                continue
            d=[r for r in raw if r['platform']==p and r['trial']==t and r['case']==c]
            if len(d)!=112:
                raise ValueError('missing observations')
            speed=[wall[name+'_cap6',i]/wall[c,i] for i in range(7)]
            summary.append(dict(platform=p,trial=t,case=c,depth=DEPTH[mode],exact=sum(r['err']==0 for r in d),
                                mae=mean(abs(r['err']) for r in d),peak=max(r['actual'] for r in d),
                                vs_one=median(speed),wins=sum(s>1 for s in speed)))
    write=LIB['BASE']['write']
    write(dest/'timing.csv',rows)
    write(dest/'paired.csv',raw)
    write(dest/'summary.csv',summary)


if __name__=='__main__':
    main(Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/'reports')
