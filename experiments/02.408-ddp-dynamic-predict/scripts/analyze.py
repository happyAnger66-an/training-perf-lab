"""Evaluate the frozen forecast against paired dynamic runs."""
import csv
from pathlib import Path
from runpy import run_path
from statistics import mean
import sys

ROOT=Path(__file__).resolve().parents[1]
P=run_path(str(ROOT/'scripts/predict.py'))
BASE=run_path(str(ROOT.parent/'02.316-multinode/scripts/analyze.py'))


def main(dest):
    dest.mkdir(exist_ok=True,parents=True)
    with (ROOT.parent/'02.407-ddp-dynamic-redistribution/reports/summary.csv').open() as f:
        rows=list(csv.DictReader(f))
    expected={(pl,t,f'{pattern}_{mode}') for pl in 'hp' for t in 'AB'
              for pattern in ('aligned','rotating') for mode in ('local','direct','budget','large')}
    rows=[r for r in rows if r['case']!='even_oracle']
    if len(rows)!=32 or {(r['platform'],r['trial'],r['case']) for r in rows}!=expected:
        raise ValueError('missing observations')
    pairs=[]
    summary=[]
    for pl in 'hp':
        table=P['calibrate'](pl)
        for pattern in ('aligned','rotating'):
            group=[]
            for r in rows:
                if r['platform']!=pl or not r['case'].startswith(pattern):
                    continue
                avg,slow=P['predict'](table,r['case'])
                if pattern=='aligned' and abs(avg-slow)>1e-6:
                    raise ValueError('identical pairs expected')
                actual=float(r['step_us'])
                group.append(dict(platform=pl,trial=r['trial'],case=r['case'],actual=actual,
                                  average=avg,slowest=slow,avg_err=avg-actual,slow_err=slow-actual))
            pairs.extend(group)
            for method in ('avg','slow'):
                k=method+'_err'
                summary.append(dict(platform=pl,pattern=pattern,method=method,n=len(group),
                                    mae_us=mean(abs(r[k]) for r in group),
                                    mape_pct=100*mean(abs(r[k])/r['actual'] for r in group),
                                    bias_us=mean(r[k] for r in group)))
    BASE['write'](dest/'summary.csv',summary)
    BASE['write'](dest/'paired.csv',pairs)

if __name__=='__main__':
    main(Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/'reports')
