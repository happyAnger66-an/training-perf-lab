"""Find the fastest feasible split under each measured budget."""
from pathlib import Path
from runpy import run_path
import csv

ROOT=Path(__file__).resolve().parents[1]
LIB=run_path(str(ROOT.parent/'02.515-ddp-selective-sync/scripts/analyze.py'))
SHAPES={2:(2048,2048),3:(1408,1344,1344),4:(1024,)*4,5:(832,)*4+(768,),
        6:(704,)*4+(640,)*2,7:(640,)+(576,)*6,8:(512,)*8}


def select(points,budget,allowed):
    options=[x for x in points if x['worst']<=budget and x['k'] in allowed]
    return min(options,key=lambda x:x['wall']) if options else None


def main(dest):
    LIB['analyze'](ROOT,dest,shapes=SHAPES,policies='S',number=517)
    with (dest/'audit.csv').open() as f:
        audits=list(csv.DictReader(f))
    with (dest/'summary.csv').open() as f:
        rows=list(csv.DictReader(f))
    points,decisions=[],[]
    for p in 'hp':
        for k in SHAPES:
            v=[r for r in audits if r['p']==p and int(r['k'])==k]
            times=[float(r['wall']) for r in rows if r['p']==p and r['case']==f'm{k}S_e001']
            if len(times)!=2 or len(v)!=2:
                raise ValueError('missing seed')
            points.append(dict(p=p,k=k,wall=max(times),pred=float(v[0]['predicted']),
                               worst=max(float(r['worst']) for r in v)))
        pool=[x for x in points if x['p']==p]
        for budget in (190,160,150,140,130,120):
            best=select(pool,budget,SHAPES)
            base=select(pool,budget,[2,4,8])
            decisions.append(dict(p=p,budget=budget,choice=best['k'] if best else 0,
                                  baseline=base['k'] if base else 0,
                                  speed=base['wall']/best['wall'] if base and best else '',
                                  false_fit=sum(x['pred']<=budget<x['worst'] for x in pool)))
    for name,records in [('points',points),('decisions',decisions)]:
        LIB['LIB']['WRITE'](dest/(name+'.csv'),records)


if __name__=='__main__':
    main(ROOT/'reports')
