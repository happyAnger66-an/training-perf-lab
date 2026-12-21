"""Apply fixed startup plus recurring-step predictions to independent windows."""
import csv
import json
from pathlib import Path
from runpy import run_path
from statistics import mean
import sys

ROOT=Path(__file__).resolve().parents[1]
LIB=run_path(str(ROOT.parent/'02.316-multinode/scripts/analyze.py'))


def forecast(wall,span,first,n):
    if not (0<first<span and n>0):
        raise ValueError('invalid calibration')
    rest=(span-first)/11
    return (12*wall-span+first+(n-1)*rest)/n


def main(dest):
    dest.mkdir(exist_ok=True,parents=True)
    calibration=next(ROOT.parent.glob('02.460-*/reports/path.csv'))
    with calibration.open() as f:
        ref={(r['platform'],r['trial'],r['case']):r for r in csv.DictReader(f)}
    raw=[]
    summary=[]
    cases=['fixed_'+m+c for m in ('a','d') for c in ('000','001')]
    for stage,n,reps in ((465,4,11),(463,36,5)):
        folder=next(ROOT.parent.glob(f'02.{stage}-*/data'))
        for p in 'hp':
            for t in 'AB':
                d=folder/p/('28'+t)
                LIB['verify_state'](d,p,2,8)
                groups={(c,i):{} for c in cases for i in range(reps)}
                for rank in range(16):
                    for r in map(json.loads,(d/f'rank-{rank:02}.jsonl').read_text().splitlines()):
                        if r['case'] not in cases:
                            continue
                        group=groups[r['case'],r['rep']]
                        if (rank in group or r['rank']!=rank or r['trial']!=t or r['steps']!=n
                                or r['trace']['tracked'] or not 0<=r['rel']<.0001):
                            raise ValueError('bad observation')
                        group[rank]=r['total']/n
                if any(len(v)!=16 for v in groups.values()):
                    raise ValueError('incomplete observation')
                for case in cases:
                    obs=mean(max(groups[case,i].values()) for i in range(reps))
                    r=ref[p,t,case]
                    flat=float(r['wall'])
                    estimate=forecast(flat,float(r['span']),float(r['first']),n)
                    for model,pred in [('flat',flat),('startup',estimate)]:
                        raw.append(dict(platform=p,trial=t,steps=n,case=case,model=model,
                                        observed=obs,predicted=pred,err=abs(pred-obs),ape=100*abs(pred-obs)/obs))
            for model in ('flat','startup'):
                a=[r for r in raw if (r['steps'],r['platform'],r['model'])==(n,p,model)]
                if len(a)!=8:
                    raise ValueError('missing holdout')
                summary.append(dict(platform=p,steps=n,model=model,n=len(a),
                                    mae=mean(r['err'] for r in a),mape=mean(r['ape'] for r in a),
                                    worst=max(r['ape'] for r in a)))
    LIB['write'](dest/'summary.csv',summary)
    LIB['write'](dest/'paired.csv',raw)


if __name__=='__main__':
    main(Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/'reports')
