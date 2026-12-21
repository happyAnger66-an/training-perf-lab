"""Transfer a fixed diagnostic correction without fitting on the staged runs."""
from pathlib import Path
from runpy import run_path
from statistics import mean
import csv

ROOT=Path(__file__).resolve().parents[1]
BASE=run_path(str(ROOT.parent/'02.316-multinode/scripts/analyze.py'))


def rows(path):
    with (ROOT.parent/path).open() as f:
        return list(csv.DictReader(f))


def key(r):
    return r['p'],r['cut'],r['policy']


def corrected(r,source):
    return 48+mean(float(x['allocated']) for x in source if key(x)==key(r))


def main(dest):
    dest.mkdir(parents=True,exist_ok=True)
    source=rows('02.497-ddp-peak-requests/reports/summary.csv')
    controls=rows('02.499-ddp-cache-control/reports/summary.csv')
    pairs=[]
    for sub in ['02.501-ddp-request-transfer','02.502-ddp-request-sources']:
        for r in rows(sub+'/reports/transfer.csv'):
            o=float(r['observed'])
            pairs.append(dict(p=r['p'],mode=r['mode'],trial=r['trial'],policy=r['policy'],cut=r['cut'],
                              observed=o,worst=float(r['worst']),nominal=float(r['predicted']),
                              kept=corrected(r,source),cleared=corrected(r,controls)))
    summary=[]
    for p in 'hp':
        for mode in ['e001','loader','z001','all']:
            v=[x for x in pairs if x['p']==p and mode in (x['mode'],'all')]
            if len(v)!={'e001':24,'loader':12,'z001':12,'all':48}[mode]:
                raise ValueError('incomplete validation')
            for estimator in ['nominal','kept','cleared']:
                err=[x['observed']-x[estimator] for x in v]
                summary.append(dict(p=p,mode=mode,estimator=estimator,n=len(v),
                                    mae=mean(map(abs,err)),worst_under=max(x['worst']-x[estimator] for x in v),
                                    worst_over=max(0,-min(err)),under_1=sum(x>1 for x in err)))
    for name,data in [('paired',pairs),('summary',summary)]:
        BASE['write'](dest/(name+'.csv'),data)


if __name__=='__main__':
    main(ROOT/'reports')
