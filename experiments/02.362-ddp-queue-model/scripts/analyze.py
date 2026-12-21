"""Retrospective queue simulation. No accelerator needed."""
import csv
from pathlib import Path
from runpy import run_path
from statistics import mean
import sys

ROOT=Path(__file__).resolve().parents[1]
WRITE=run_path(str(ROOT.parent/'02.316-multinode/scripts/analyze.py'))['write']
MODELS=['queue','all_ranks','rank_max','step_max']


def load_rows(stage):
    with (stage/'reports/summary.csv').open() as f:
        return list(csv.DictReader(f))


def fit(pl):
    calibration=load_rows(ROOT.parent/'02.357-ddp-rank-rotation')
    rows={r['case']:r for r in calibration if r['platform']==pl and r['trial']=='A'}
    slow=rows['beforefixed8']
    h=(float(slow['host0'])-float(slow['wait_sum']))/32
    g=(float(rows['clean']['wall'])-h)/32
    if not 0<h<g:
        raise ValueError('calibration requires a device limited clean group')
    return h,g


def duration(h,g,k,pauses):
    hosts=[0.0]*len(pauses[0])
    device=[0.0]
    for i,step in enumerate(pauses,1):
        fence=device[i-k] if k and i>k else 0
        hosts=[max(v,fence)+h+w for v,w in zip(hosts,step)]
        device.append(max(device[-1],max(hosts))+g)
    return device[-1]


def predict(h,g,k,pauses):
    baseline=[[0]*len(row) for row in pauses]
    return dict(queue=duration(h,g,k,pauses)-duration(h,g,k,baseline),
                all_ranks=sum(map(sum,pauses)),rank_max=max(map(sum,zip(*pauses))),
                step_max=sum(map(max,pauses)))


def main(dest):
    dest.mkdir(exist_ok=True,parents=True)
    rows=[]
    for pl in 'hp':
        h,g=fit(pl)
        for n in (358,359,360):
            stage,=ROOT.parent.glob(f'02.{n}-*')
            mod=run_path(str(stage/'scripts/analyze.py'))
            for row in load_rows(stage):
                c=row['case']
                if row['platform']!=pl or c=='clean' or (n==358 and c!='before8'):
                    continue
                k=mod['LIMITS'][row['mode']]
                pauses=[[mod['schedule'](c,i,r) for r in range(16)] for i in range(32)]
                values=predict(h,g,k,pauses)
                actual=float(row['delta'])
                rows.append(dict(platform=pl,source=n,trial=row['trial'],limit=k,case=c,h=h,g=g,
                                 observed=actual,**values,**{m+'_err':abs(values[m]-actual) for m in MODELS}))
    if len(rows)!=136:
        raise ValueError('unexpected validation grid')
    summary=[]
    for pl in 'hp':
        for k in (0,1,2,4,'all'):
            group=[r for r in rows if r['platform']==pl and (k=='all' or r['limit']==k)]
            summary.append(dict(platform=pl,limit=k,n=len(group),h=group[0]['h'],g=group[0]['g'],
                                **{m+'_mae':mean(r[m+'_err'] for r in group) for m in MODELS}))
    WRITE(dest/'summary.csv',rows)
    WRITE(dest/'paired.csv',summary)


if __name__=='__main__':
    main(Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/'reports')
