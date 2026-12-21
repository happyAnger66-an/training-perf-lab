"""Evaluate the 260 MiB incremental budget and paired speeds without probe timings."""
from pathlib import Path
from runpy import run_path
from statistics import median
import csv

ROOT=Path(__file__).resolve().parents[1]
WRITE=run_path(str(ROOT.parent/'02.316-multinode/scripts/analyze.py'))['write']


def rows(n,name):
    folder,=ROOT.parent.glob(f'02.{n}-*')
    with (folder/'reports'/f'{name}.csv').open() as f:
        return list(csv.DictReader(f))


def faster(speeds,wins):
    return min(speeds)>1 and min(wins)>=5


def select(v):
    feasible=[r for r in v if r['worst']<=260]
    return min(feasible,key=lambda r:max(r['wall_a'],r['wall_b'])) if feasible else None


def group(v):
    result=[]
    for c,s in sorted(set((r['cut'],r['policy']) for r in v)):
        a,b=sorted((r for r in v if (r['cut'],r['policy'])==(c,s)),key=lambda x:x['trial'])
        if (a['trial'],b['trial'])!=('A','B'):
            raise ValueError('missing seed')
        result.append(dict(cut=c,policy=s,wall_a=float(a['wall']),wall_b=float(b['wall']),
                           worst=max(float(x['worst']) for x in (a,b))))
    return result


def main(dest):
    dest.mkdir(parents=True,exist_ok=True)
    audits,paired,selection=[],[],[]
    for p in 'hp':
        for n in range(504,509):
            v=[r for r in rows(n,'transfer') if r['p']==p]
            for method in ('nominal','kept'):
                audits.append(dict(p=p,stage=n,method=method,n=len(v),
                                   false_fit=sum(float(r[method])<=260<float(r['worst']) for r in v),
                                   false_reject=sum(float(r['worst'])<=260<float(r[method]) for r in v),
                                   possible=sum(float(r['worst'])<=260 for r in v)))
        source=group([r for r in rows(504,'transfer') if r['p']==p and r['policy']=='Z'])
        chosen=select(source)
        targets=group([r for r in rows(509,'budget') if r['p']==p])
        probes=group([r for r in rows(510,'budget') if r['p']==p])
        opt=select(targets)
        data=[r for r in rows(509,'windows') if r['p']==p]
        for x in targets:
            c,s=x['cut'],x['policy']
            other,=[z for z in probes if (z['cut'],z['policy'])==(c,s)]
            own=max(x['wall_a'],x['wall_b'])
            feasible=x['worst']<=260
            regret=100*(own/max(opt['wall_a'],opt['wall_b'])-1) if feasible and opt else None
            selection.append(dict(p=p,**x,feasible=int(feasible),picked=int(c==chosen['cut'] and s=='G'),
                                  best=int(x==opt),slow_pct=regret if regret is not None else '',
                                  probe_delta=other['worst']-x['worst']))
            if s=='G':
                continue
            def times(k,t):
                d={int(r['rep']):float(r['wall']) for r in data if r['trial']==t and r['case']==f'm{c}{k}_e001'}
                return [d[i] for i in range(7)]
            ratios=[[a/b for a,b in zip(times(s,t),times('G',t))] for t in 'AB']
            speeds=list(map(median,ratios))
            wins=[sum(a>1 for a in v) for v in ratios]
            paired.append(dict(p=p,cut=c,ref=s,speed_a=speeds[0],speed_b=speeds[1],
                               wins_a=wins[0],wins_b=wins[1],consistent=int(faster(speeds,wins))))
    for name,records in [('summary',selection),('paired',paired),('audit',audits)]:
        WRITE(dest/(name+'.csv'),records)


if __name__=='__main__':
    main(ROOT/'reports')
