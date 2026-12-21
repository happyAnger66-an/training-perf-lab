"""Compare sum of marginal maxima against the maximum same-rank sum."""
from pathlib import Path
from runpy import run_path
from statistics import mean,median
import sys
import json

ROOT=Path(__file__).resolve().parents[1]
LIB=run_path(str(ROOT.parent/'02.316-multinode/scripts/analyze.py'))


def compare(vectors):
    incoherent=sum(map(max,zip(*vectors,strict=True)))
    whole=max(map(sum,vectors))
    if whole<=0 or incoherent+1e-6<whole:
        raise ValueError('invalid intervals')
    return whole,incoherent,100*(incoherent/whole-1)


def main(dest):
    dest.mkdir(exist_ok=True,parents=True)
    raw=[]
    summary=[]
    for stage,steps,reps in [(460,12,7),(464,36,5)]:
        folder=next(ROOT.parent.glob(f'02.{stage}-*/data'))
        for p in 'hp':
            for t in 'AB':
                d=folder/p/('28'+t)
                LIB['verify_state'](d,p,2,8)
                by={('fixed_'+m+c,j):[] for m in 'ad' for c in ('000','001') for j in range(reps)}
                for rank in range(16):
                    for r in map(json.loads,(d/f'rank-{rank:02}.jsonl').read_text().splitlines()):
                        if r['case'] not in {c for c,j in by}:
                            continue
                        g=r['trace']['gpu']
                        series=[g['end'][:-1]]+[g[k][1:] for k in ('open','start','forward','backward','end')]
                        if any(len(x)!=steps-1 for x in series) or r['rank']!=rank:
                            raise ValueError('rank or shape')
                        v=[mean(y-x for x,y in zip(a,b)) for a,b in zip(series,series[1:])]
                        if min(v)<0:
                            raise ValueError('negative time')
                        by[r['case'],r['rep']].append((rank,v,r['total']))
                for (c,j),a in by.items():
                    if [x[0] for x in a]!=list(range(16)):
                        raise ValueError('missing rank')
                    actual,mixed,pct=compare([x[1] for x in a])
                    raw.append(dict(platform=p,steps=steps,trial=t,case=c,rep=j,whole=actual,mixed=mixed,
                                    over_pct=pct,same=int(max(a,key=lambda x:sum(x[1]))[0]==max(a,key=lambda x:x[2])[0])))
            for m in 'ad':
                a=[r for r in raw if r['platform']==p and r['steps']==steps and r['case'][6]==m]
                summary.append(dict(platform=p,steps=steps,mode=m,n=len(a),median_pct=median(r['over_pct'] for r in a),
                                    max_pct=max(r['over_pct'] for r in a),same=sum(r['same'] for r in a)))
    LIB['write'](dest/'paired.csv',raw)
    LIB['write'](dest/'summary.csv',summary)


if __name__=='__main__':
    main(Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/'reports')
