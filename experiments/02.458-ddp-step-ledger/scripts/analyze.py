"""Replay full rank groups, conserve same-rank intervals and keep clock domains separate."""
from pathlib import Path
from runpy import run_path
from statistics import median,mean
import math
import sys
import json

ROOT=Path(__file__).resolve().parents[1]
LIB=run_path(str(ROOT.parent/'02.454-ddp-copy-affinity/scripts/analyze.py'))
R=LIB['LIB']['LIB']
POLICY={'x':('early',False),'t':('early',True)}
CODES=('000','001','100','101')
FIELDS=('gap','launch','forward','backward','update')


def partition(g):
    if set(g)!={'ready','open','start','forward','backward','end'} or any(
            len(a)!=12 or not all(math.isfinite(v) and v>=0 for v in a) for a in g.values()):
        raise ValueError('event count or value')
    last=0
    for i in range(12):
        marks=[last]+[g[k][i] for k in ('open','start','forward','backward','end')]
        if marks!=sorted(marks):
            raise ValueError('inverted compute stream')
        yield dict(zip(FIELDS,[b-a for a,b in zip(marks,marks[1:])]),
                   late=max(0,g['ready'][i]-last))
        last=marks[-1]


def ledger(r):
    t=r['trace']
    intervals=list(partition(t['gpu']))
    if not math.isclose(sum(sum(x[k] for k in FIELDS) for x in intervals),t['gpu']['end'][-1]):
        raise ValueError('lost interval')
    bounds=t['bounds']
    refill=t['refill']
    if len(bounds)!=12 or len(refill)!=12:
        raise ValueError('host marks')
    for i,((a,b),(x,y)) in enumerate(zip(bounds,refill)):
        if not 0<=a<b<=r['total']*1000 or not 0<=x<y<=b or b-a<t['fetch'][i]:
            raise ValueError('host order')
    return dict(**{k:mean(x[k] for x in intervals[1:]) for k in (*FIELDS,'late')},
                first=t['gpu']['end'][0],span=t['gpu']['end'][-1],
                cpu_fetch=mean(t['fetch'][1:])/1000,
                producer=mean(b-a for a,b in refill[1:])/1000,
                checkout=sum(a>=y for (a,b),(x,y) in zip(bounds[1:],refill[1:])))


def analyze(root,dest,n,policy,codes,pairs,layout=None,extra=None):
    modes=['loader','pin','keep1']+[key+code for key in policy for code in codes]
    cases={'fixed_'+m:('fixed',m) for m in modes}
    def metrics(r):
        m=r['case'].split('_')[1]
        t=r['trace']
        if extra:
            extra(r)
        if (t['phase'],t['tracked'])!=policy.get(m[0],('early',False)) or ('gpu' in t)!=t['tracked']:
            raise ValueError('instrumentation mismatch')
        if m[0] in policy:
            r=dict(r,case='fixed_x'+m[1:])
        return LIB['metrics'](r)
    rows=R['LIB']['replay'](dest,root,n,cases,metrics,layout or LIB['LIB']['layout'])
    R['paired'](dest,[('fixed_'+a,'fixed_'+b) for a,b in pairs],root=root)
    raw=[]
    summary=[]
    for p in 'hp':
        for t in 'AB':
            slow={}
            for f in sorted((root/'data'/p/('28'+t)).glob('rank-*.jsonl')):
                for r in map(json.loads,f.read_text().splitlines()):
                    LIB['AFF']['check'](r['trace'],p,r['rank'])
                    if not r['trace']['tracked']:
                        continue
                    case=r['case']
                    q=dict(platform=p,trial=t,case=case,rank=r['rank'],rep=r['rep'],wall=r['total']/12,
                           **ledger(r))
                    raw.append(q)
                    key=case,q['rep']
                    if key not in slow or q['wall']>slow[key]['wall']:
                        slow[key]=q
            for c in sorted({c for c,i in slow}):
                a=[slow[c,i] for i in range(7)]
                summary.append(dict(platform=p,trial=t,case=c,
                                    **{k:mean(x[k] for x in a) for k in a[0] if k not in
                                       ('platform','trial','case','rank','rep')}))
    if raw:
        R['LIB']['BASE']['write'](dest/'ledger.csv',raw)
        R['LIB']['BASE']['write'](dest/'path.csv',summary)
    return rows


def main(dest):
    analyze(ROOT,dest,458,POLICY,CODES,[('x'+c,'t'+c) for c in CODES])


if __name__=='__main__':
    main(Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/'reports')
