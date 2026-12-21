"""Check completion credits independently of queue depth."""
from pathlib import Path
from runpy import run_path
import sys
import json
from statistics import median

ROOT=Path(__file__).resolve().parents[1]
SNAP=run_path(str(ROOT.parent/'02.423-ddp-host-memory-peaks/scripts/analyze.py'))
LIB=SNAP['LIB']
diff=SNAP['diff']
CASES={f'heavy_{mode}':('heavy','direct') for mode in
       ('loader','pin','keep1','keep4','cap1','cap2','cap3','cap4','cap6')}


def guard(t,mode):
    k=int(mode[-1]) if mode.startswith('cap') else 0
    if (t['cap'],t['joins'],t['submitted'])!=(k,12-k if k else 0,12 if k else 0):
        raise ValueError('bad credit ledger')


def stats(r):
    t=r['trace']
    guard(t,r['case'].split('_')[1])
    return dict(LIB['stats'](r),joined_us=t['join_ns']/12000,
                host_extra_MiB=diff(t),has_reset=int(t['reset']))


def main(dest):
    result=LIB['replay'](dest,ROOT,427,CASES,stats)
    output=[]
    for p in 'hp':
        for t in 'AB':
            folder=ROOT/'data'/p/('28'+t)
            by_case={c:[] for c in CASES}
            for f in folder.glob('rank-*.jsonl'):
                for r in map(json.loads,f.read_text().splitlines()):
                    by_case[r['case']].append(r)
            for c,rows in by_case.items():
                def wall(key,i):
                    return max(r['total'] for r in by_case[key] if r['rep']==i)
                base=c.split('_')[0]+'_keep1'
                speed=[wall(base,i)/wall(c,i) for i in range(7)]
                sides=[]
                for sender in (True,False):
                    traces=[r['trace'] for r in rows if (r['rank']<8)==sender]
                    sizes=[diff(tr) for tr in traces]
                    sides.extend([median(sizes),max(sizes)])
                output.append(dict(platform=p,trial=t,case=c,vs_keep1=median(speed),
                                   wins=sum(v>1 for v in speed),left_med=sides[0],left_max=sides[1],
                                   right_med=sides[2],right_max=sides[3]))
    LIB['BASE']['write'](dest/'capacity.csv',output)
    return result


if __name__=='__main__':
    main(Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/'reports')
