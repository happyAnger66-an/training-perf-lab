"""Validate shuffled full-rank windows and compare caps at fixed rows per device."""
from pathlib import Path
from runpy import run_path
from statistics import median,mean
import json
import math
import random

ROOT=Path(__file__).resolve().parents[1]
HOOK=run_path(str(ROOT.parent/'02.470-ddp-hook-controls/scripts/analyze.py'))
LIB=HOOK['LIB']
BASE=LIB['BASE']
CAPS=(25,32,44,48,52,60,64)
GROUPS={'b'+str(v):v for v in CAPS}
ROWS=(1024,2048,4096,8192)


def check_time(g,steps):
    seq=[x for pair in zip(g['forward'],g['backward'],strict=True) for x in pair]
    if len(seq)!=2*steps or not all(0<=x<math.inf for x in seq) or seq!=sorted(seq):
        raise ValueError('bad stream marks')
    return mean(b-a for a,b in zip(g['forward'][1:],g['backward'][1:]))


def analyze(root,dest,n,groups=GROUPS,rows=ROWS,steps=12,repeats=7,pairs=None,
            track=False,check=None):
    dest.mkdir(exist_ok=True,parents=True)
    pairs=pairs or [('b25',g) for g in groups if g!='b25']+[('b64','b48')]
    summary,windows,paired,pending=[],[],[],[]
    for p in 'hp':
        for trial in 'AB':
            folder=root/'data'/p/('28'+trial)
            BASE['verify_state'](folder,p,2,8)
            seed=n+1000*(trial=='B')
            rng=random.Random(seed)
            order=[(m,g) for m in rows for g in groups]
            slots={c:[] for c in order}
            lags={c:[] for c in order}
            if trial=='B':
                order.reverse()
            schedule=[]
            for rep in range(repeats):
                rng.shuffle(order)
                schedule.extend((rep,pos,c) for pos,c in enumerate(order))
            ranks=[(folder/f'rank-{j:02}.jsonl').read_text().splitlines() for j in range(16)]
            for (rep,pos,c),lines in zip(schedule,zip(*ranks,strict=True),strict=True):
                m,g=c
                records=list(map(json.loads,lines))
                stats=[]
                for j,r in enumerate(records):
                    if (r['rank'],r['world'],r['seed'],r['trial'],r['steps'],r['width'],
                            r['rep'],r['pos'],r['rows'],r['case'],r['cap'])!=(
                            j,16,seed,trial,steps,1024,rep,pos,m,g,groups[g]):
                        raise ValueError('incorrect window')
                    if not 0<=r['rel']<.0001 or not 0<r['total']<math.inf:
                        raise ValueError('invalid update or duration')
                    if r['buckets']!=[v*2**20 for v in LIB['layout'](groups[g])]:
                        raise ValueError('incorrect DDP layout')
                    if check:
                        check(r)
                    t=r['trace']
                    if bool(t)!=track or ('communication' in t)!=(g[0]=='v'):
                        raise ValueError('wrong instrumentation')
                    s=dict(wall=r['total']/steps)
                    if track:
                        s['backward']=check_time(t['gpu'],steps)
                        s.update(HOOK['timeline'](r))
                        if g[0]=='v' and len(r['buckets'])==2:
                            for a,b in t['communication'][1:]:
                                lags[c].append((a[3]-b[2],b[3]-b[2]))
                    stats.append(s)
                slow=max(range(16),key=lambda j:stats[j]['wall'])
                slots[c].append(stats[slow])
                windows.append(dict(p=p,trial=trial,rows=m,case=g,rep=rep,pos=pos,rank=slow,
                                    rel_ppb=max(r['rel'] for r in records)*1e9,**stats[slow]))
            for m in rows:
                for g in groups:
                    v=slots[m,g]
                    result=LIB['reduce_metrics'](v)
                    summary.append(dict(p=p,trial=trial,rows=m,case=g,**result,
                                        rows_per_s=16*m*1e6/result['wall']))
                    res=lags[m,g]
                    if res:
                        if len(res)!=16*repeats*(steps-1):
                            raise ValueError('lost callback')
                        count=sum(x>0 for x,y in res)
                        pending.append(dict(p=p,trial=trial,rows=m,case=g,n=len(res),pending=count,
                                            pct=100*count/len(res),lag=median(x for x,y in res),
                                            second=median(y for x,y in res)))
                for a,b in pairs:
                    ratios=[x['wall']/y['wall'] for x,y in zip(slots[m,a],slots[m,b],strict=True)]
                    paired.append(dict(p=p,trial=trial,rows=m,ref=a,test=b,speed=median(ratios),
                                       wins=sum(x>1 for x in ratios),blocks=repeats,lo=min(ratios),hi=max(ratios)))
    for k,data in [('summary',summary),('paired',paired),('windows',windows),('pending',pending)]:
        if data:
            BASE['write'](dest/(k+'.csv'),data)


def main(dest):
    analyze(ROOT,dest,478)


if __name__=='__main__':
    main(ROOT/'reports')
