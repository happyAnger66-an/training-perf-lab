"""Compare attributable active host bytes, retaining cached high water separately."""
from pathlib import Path
from runpy import run_path
import sys
import json
from statistics import median

ROOT=Path(__file__).resolve().parents[1]
R=run_path(str(ROOT.parent/'02.422-ddp-pinned-ring/scripts/analyze.py'))
LIB=R['LIB']
CASES={f'{pattern}_{mode}':(pattern,'direct') for pattern in ('heavy','mixed')
       for mode in ('loader','pin','keep1','keep4','main2','slot2','slot4')}


def diff(t):
    if not t['reset']:
        return -1
    cap=t['allocator']['active_bytes.peak']
    start=t['before']['active_bytes.current']
    if cap<start or cap<t['allocator']['active_bytes.current']:
        raise ValueError('invalid host counters')
    return (cap-start)/2**20


def stats(r):
    t=r['trace']
    R['validate'](t,r['case'].split('_')[1].replace('main','slot'),r['rank'])
    return dict(LIB['stats'](r),joined_us=t['join_ns']/12000,
                host_extra_MiB=diff(t),has_reset=int(t['reset']),
                host_begin_MiB=t['before'].get('active_bytes.current',-2**20)/2**20,
                host_cached_total_MiB=t['allocator'].get('allocated_bytes.current',-2**20)/2**20)


def main(dest):
    result=LIB['replay'](dest,ROOT,423,CASES,stats)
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
                base=c.split('_')[0]+'_main2'
                speed=[wall(base,i)/wall(c,i) for i in range(7)]
                sides=[]
                for sender in (True,False):
                    traces=[r['trace'] for r in rows if (r['rank']<8)==sender]
                    sizes=[diff(tr) for tr in traces]
                    sides.extend([median(sizes),max(sizes)])
                output.append(dict(platform=p,trial=t,case=c,vs_main2=median(speed),
                                   wins=sum(v>1 for v in speed),left_med=sides[0],left_max=sides[1],
                                   right_med=sides[2],right_max=sides[3]))
    LIB['BASE']['write'](dest/'capacity.csv',output)
    return result


if __name__=='__main__':
    main(Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/'reports')
