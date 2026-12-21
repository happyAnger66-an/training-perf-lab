"""Cross-check nominal bytes against staged training window counters."""
from pathlib import Path
from runpy import run_path
from statistics import median
import csv
import json

ROOT=Path(__file__).resolve().parents[1]
LIB=run_path(str(ROOT.parent/'02.491-ddp-split-sweep/scripts/analyze.py'))
CUTS=(2048,2432,2516,2528,2560,2624)


def request(r):
    if not (0<r['requested']<=r['base'] and r['requested']<=r['reqpeak']<=r['peak']):
        raise ValueError('inconsistent byte counters')
    return (r['reqpeak']-r['requested'])/2**20


def analyze(root,dest,n=501,policies='NZ',modes=('e001',)):
    LIB['analyze'](root,dest,n,CUTS,policies,modes)
    values={}
    for p in 'hp':
        for t in 'AB':
            for rank in range(16):
                path=root/'data'/p/('28'+t)/f'rank-{rank:02}.jsonl'
                for r in map(json.loads,path.read_text().splitlines()):
                    key=p,t,r['case'],r['rep']
                    values.setdefault(key,[]).append((request(r),(r['peak']-r['base'])/2**20))
    records=[]
    with (dest/'prediction.csv').open() as f:
        for row in csv.DictReader(f):
            case='m'+row['cut']+row['policy']+'_'+row['mode']
            blocks=[values[row['p'],row['trial'],case,i] for i in range(7)]
            req,alloc=([max(v[j] for v in b) for b in blocks] for j in (0,1))
            if abs(median(alloc)-float(row['observed']))>1e-5:
                raise ValueError('allocation peak mismatch')
            pred=float(row['predicted'])
            records.append(dict(**row,requested=median(req),req_error=median(req)-pred,
                                worst_request_error=max(abs(x-pred) for x in req),worst=max(alloc)))
    LIB['LIB']['LIB']['LIB']['BASE']['write'](dest/'transfer.csv',records)


def main(dest):
    analyze(ROOT,dest)


if __name__=='__main__':
    main(ROOT/'reports')
