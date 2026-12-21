"""Vary CPU prequeueing independently of the GPU issue point."""
from pathlib import Path
from runpy import run_path
import sys
import json
from statistics import mean

ROOT=Path(__file__).resolve().parents[1]
LIB=run_path(str(ROOT.parent/'02.461-ddp-first-issue/scripts/analyze.py'))
POLICY={'a':('early',True),'d':('late',True),'z':('late',True)}
CODES=('000','001')
ADVANCE=('z',)
STEPS=36
REPEATS=5


FIELDS=LIB['PREV']['FIELDS']


def phases(r):
    t=r['trace']
    g=t['gpu']
    n=r['steps']
    if (any(len(v)!=n for v in g.values()) or len(t['bounds'])!=n or len(t['refill'])!=n or
            set(g)!={'open','start','forward','backward','end','ready'}):
        raise ValueError('invalid marks')
    prev=0
    for i in range(n):
        marks=[prev]+[g[k][i] for k in ('open','start','forward','backward','end')]
        a,b=t['bounds'][i]
        x,y=t['refill'][i]
        if not (0<=a<b<=r['total']*1000 and 0<=x<y<=b and b-a>=t['fetch'][i]
                and marks==sorted(marks) and g['ready'][i]>=0):
            raise ValueError('invalid order')
        parts=dict(zip(FIELDS,[v-u for u,v in zip(marks,marks[1:])]))
        yield dict(**parts,step=marks[-1]-prev,producer=(y-x)/1000,fetch=t['fetch'][i]/1000,
                   late=max(0,g['ready'][i]-prev))
        prev=marks[-1]


def timeline(root,dest):
    slow=[]
    groups=[]
    for p in 'hp':
        for t in 'AB':
            selected={}
            for f in sorted((root/'data'/p/('28'+t)).glob('rank-*.jsonl')):
                for r in map(json.loads,f.read_text().splitlines()):
                    if not r['trace']['tracked']:
                        continue
                    d=list(phases(r))
                    if abs(sum(x['step'] for x in d)-r['trace']['gpu']['end'][-1])>.01:
                        raise ValueError('lost time')
                    key=r['case'],r['rep']
                    if key not in selected or r['total']>selected[key][0]['total']:
                        selected[key]=(r,d)
            for (case,rep),(r,d) in sorted(selected.items()):
                for i,x in enumerate(d):
                    slow.append(dict(platform=p,trial=t,case=case,rep=rep,rank=r['rank'],index=i,**x))
            for c in sorted({c for c,i in selected}):
                for label,a,b in [('first',0,1),('short',1,12),('tail',12,36)]:
                    rows=[x for x in slow if (x['platform'],x['trial'],x['case'])==(p,t,c) and a<=x['index']<b]
                    if len(rows)!=(b-a)*REPEATS:
                        raise ValueError('missing windows')
                    groups.append(dict(platform=p,trial=t,case=c,section=label,n=len(rows),
                                       **{k:mean(x[k] for x in rows) for k in (*FIELDS,'step','producer','fetch','late')}))
    write=LIB['R']['LIB']['BASE']['write']
    write(dest/'steps.csv',slow)
    write(dest/'sections.csv',groups)


def main(dest):
    LIB['analyze'](ROOT,dest,464,POLICY,CODES,ADVANCE,('ad','dz','az'),STEPS,REPEATS)
    timeline(ROOT,dest)


if __name__=='__main__':
    main(Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/'reports')
