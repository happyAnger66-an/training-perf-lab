"""Check the two-slot and placement contracts for short and long windows."""
from pathlib import Path
from runpy import run_path
from statistics import mean
import json
import sys

ROOT=Path(__file__).resolve().parents[1]
PREV=run_path(str(ROOT.parent/'02.458-ddp-step-ledger/scripts/analyze.py'))
R=PREV['R']
POLICY={'a':('early',False),'d':('late',False),'f':('first',False),'r':('rest',False)}
CODES=('000','001')


def check(t,n,enabled):
    if t['advanced']!=(n-2 if enabled else 0):
        raise ValueError('prequeue count')


def analyze(root,dest,n,policy,codes,advance,pairs,steps=12,repeats=7):
    modes=['loader','pin','keep1']+[key+code for key in policy for code in codes]
    cases={'fixed_'+m:('fixed',m) for m in modes}
    def metrics(r):
        m=r['case'].split('_')[1]
        t=r['trace']
        check(t,steps,m[0] in advance)
        if (t['phase'],t['tracked'])!=policy.get(m[0],('early',False)) or ('gpu' in t)!=t['tracked']:
            raise ValueError('instrumentation mismatch')
        stored=m[0] in policy
        if (t['joins'],t['slots'],t['submitted'],t['cap'],t['reset'])!=(
                steps-2 if stored else 0,2 if stored else 0,steps if stored else 0,0,True):
            raise ValueError('bad event count')
        if t['resident']!=stored or t['buffer_bytes']!=(48*2**20 if stored else 0):
            raise ValueError('buffer mismatch')
        if t['before']['active_bytes.current']!=288*2**20:
            raise ValueError('unexpected host baseline')
        if stored and (t['placement'],t['origin'],t['chosen'])!=(
                'p'+m[2:],int(m[1]),t['cpus'][int(m[3])]):
            raise ValueError('wrong CPU group')
        f,s=t['fetch'],t['submit']
        if (len(f)!=steps or len(s)!=steps or min(f+s)<=0 or sum(f+s)>r['total']*1000
                or t['calls']!=(0 if m in ('pin','loader') else steps)):
            raise ValueError('invalid load')
        return dict(work_us=t['work']/steps/1000,fetch_us=mean(f)/1000,first_us=f[0]/1000,
                    rest_us=mean(f[1:])/1000,join_us=t['join_ns']/steps/1000,submit_us=mean(s)/1000,
                    tail_us=t['tail']/steps/1000,extra=t['allocator']['active_bytes.peak']/2**20-288)
    for p in 'hp':
        for f in (root/'data'/p).glob('28?/rank-*.jsonl'):
            for r in map(json.loads,f.read_text().splitlines()):
                PREV['LIB']['AFF']['check'](r['trace'],p,r['rank'])
    dest.mkdir(exist_ok=True,parents=True)
    rows=[r for p in 'hp' for t in 'AB' for r in R['LIB']['process'](
        root,p,t,n,cases,steps,repeats,True,PREV['LIB']['LIB']['layout'],metrics=metrics)]
    write=R['LIB']['BASE']['write']
    write(dest/'summary.csv',rows)
    write(dest/'paired.csv',[r for r in rows if r['case'][6] in policy])
    R['paired'](dest,[('fixed_'+a+c,'fixed_'+b+c) for c in codes for a,b in pairs],steps,repeats,root=root)


def main(dest):
    analyze(ROOT,dest,461,POLICY,CODES,(),('ad','af','ar'))


if __name__=='__main__':
    main(Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/'reports')
