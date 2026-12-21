"""Evaluate a frozen same-shape transfer rule and verify the raw counters."""
from pathlib import Path
from runpy import run_path
from statistics import median,mean
import csv
import json

ROOT=Path(__file__).resolve().parents[1]
PRE=run_path(str(ROOT.parent/'02.501-ddp-request-transfer/scripts/analyze.py'))
LIB=PRE['LIB']
WRITE=LIB['LIB']['LIB']['LIB']['BASE']['write']
MODEL=run_path(str(ROOT.parent/'02.503-ddp-peak-transfer-audit/scripts/analyze.py'))


def check(r):
    PRE['request'](r)
    return LIB['LIB']['check'](r)


def analyze(root,dest,n,cuts,policies='NZ',extra=check):
    groups={'b25':25,**{f'm{c}{s}':48 for c in cuts for s in policies}}
    pairs=[('b25',g) for g in groups if g!='b25']
    pairs.extend((f'm2048{s}',f'm{c}{s}') for s in policies for c in cuts if c!=2048)
    if policies=='NZ':
        pairs.extend((f'm{c}N',f'm{c}Z') for c in cuts)
    LIB['LIB']['analyze'](root,dest,n,groups=groups,modes=('e001',),pairs=pairs,
                          extra=extra,spans=LIB['split'])
    source=MODEL['rows']('02.497-ddp-peak-requests/reports/summary.csv')
    values={}
    for p in 'hp':
        for t in 'AB':
            for rank in range(16):
                path=root/'data'/p/('28'+t)/f'rank-{rank:02}.jsonl'
                for r in map(json.loads,path.read_text().splitlines()):
                    key=p,t,r['case'],r['rep']
                    values.setdefault(key,[]).append((PRE['request'](r),(r['peak']-r['base'])/2**20,
                                                      r['base']/2**20,r['peak']/2**20))
    records=[]
    with (dest/'summary.csv').open() as f:
        for row in csv.DictReader(f):
            g=row['case'].split('_')[0]
            if g=='b25':
                continue
            c,s=int(g[1:-1]),g[-1]
            blocks=[values[row['p'],row['trial'],row['case'],i] for i in range(7)]
            req,alloc,base,absolute=([max(v[j] for v in b) for b in blocks] for j in range(4))
            if abs(median(alloc)-float(row['peak_mib']))>1e-5:
                raise ValueError('allocation peak mismatch')
            pred=LIB['predict'](c,s)
            point=dict(p=row['p'],trial=row['trial'],cut=str(c),policy=s)
            est=MODEL['corrected'](point,source)
            records.append(dict(**point,nominal=pred,kept=est,observed=median(alloc),worst=max(alloc),
                                base=median(base),absolute=max(absolute),requested=median(req),
                                req_error=max(abs(x-pred) for x in req),wall=float(row['wall']),
                                fits=int(max(alloc)<=260),expected=int(est<=260)))
    scores=[]
    for p in 'hp':
        v=[r for r in records if r['p']==p]
        for k in ('nominal','kept'):
            scores.append(dict(p=p,method=k,n=len(v),mae=mean(abs(r['observed']-r[k]) for r in v),
                               under=max(0,max(r['worst']-r[k] for r in v)),
                               false_fit=sum(r[k]<=260<r['worst'] for r in v),
                               false_reject=sum(r['worst']<=260<r[k] for r in v),
                               fits=sum(r['fits'] for r in v),req_error=max(r['req_error'] for r in v)))
    WRITE(dest/'transfer.csv',records)
    WRITE(dest/'scores.csv',scores)


def main(dest):
    analyze(ROOT,dest,504,(2048,2432,2528))


if __name__=='__main__':
    main(ROOT/'reports')
