"""Retrospective comparison of scalar update deviations on matched windows."""
from pathlib import Path
from runpy import run_path
from statistics import median
import csv

ROOT=Path(__file__).resolve().parents[1]
WRITE=run_path(str(ROOT.parent/'02.316-multinode/scripts/analyze.py'))['write']


def read(n):
    d,=ROOT.parent.glob(f'02.{n}-*')
    with (d/'reports/windows.csv').open() as f:
        rows=[r for r in csv.DictReader(f) if r['case'].startswith('m')]
    index={(r['p'],r['trial'],r['case'].split('_')[0],int(r['rep'])):r for r in rows}
    if len(index)!=280 or len(rows)!=280:
        raise ValueError('case count')
    return index


def metric(row):
    return float(row['rel_ppb'])/1000


def main(dest):
    dest.mkdir(exist_ok=True,parents=True)
    native,hooked=read(515),read(516)
    paired=[]
    for (p,t,g,i),r in sorted(native.items()):
        other=hooked[p,t,g,i]
        if r['pos']!=other['pos']:
            raise ValueError('order mismatch')
        paired.append(dict(p=p,trial=t,group=g,rep=i,normal=metric(r),probe=metric(other),
                           scalar_diff=abs(metric(r)-metric(other))))
    summary=[]
    for p,t,g in sorted({(r['p'],r['trial'],r['group']) for r in paired}):
        v=[r for r in paired if (r['p'],r['trial'],r['group'])==(p,t,g)]
        summary.append(dict(p=p,trial=t,group=g,median=median(x['normal'] for x in v),
                            maximum=max(x['normal'] for x in v),over_one=sum(x['normal']>1 for x in v),
                            probe_max=max(x['probe'] for x in v),probe_over_one=sum(x['probe']>1 for x in v),
                            max_scalar_diff=max(x['scalar_diff'] for x in v)))
    WRITE(dest/'summary.csv',summary)
    WRITE(dest/'paired.csv',paired)


if __name__=='__main__':
    main(ROOT/'reports')
