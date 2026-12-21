"""Replay full-rank timings, device counters and numerical checks."""
import json
import math
from pathlib import Path
from runpy import run_path
from statistics import median

ROOT=Path(__file__).resolve().parents[1]
BASE=run_path(str(ROOT.parent/'02.316-multinode/scripts/analyze.py'))
DELAYS=['clean','single']
SYNC=['ddp']
REPEATS=7


def union(intervals):
    total=end=0
    for a,b in sorted(intervals):
        if not 0<=a<=b<math.inf:
            raise ValueError('invalid bucket interval')
        total+=max(0,b-max(a,end))
        end=max(end,b)
    return total


def metrics(kernels):
    if [k[0] for k in kernels[:3]]!=['other','ar','other'] or kernels[1][1]+kernels[1][2]>kernels[2][1]:
        raise ValueError('unexpected barrier')
    groups={'ar':[], 'other':[]}
    for label,a,d in kernels[2:]:
        if not d>0:
            raise ValueError('bad duration')
        groups[label].append((a,a+d))
    ar,other=groups['ar'],groups['other']
    if len(ar)!=3 or not other:
        raise ValueError('unexpected kernel counts')
    durations=[b-a for a,b in ar]
    overlap=union(ar)+union(other)-union(ar+other)
    return dict(first=durations[0],second=durations[1],last=durations[2],
                summed=sum(durations),covered=union(ar),other_overlap=max(0,overlap))


def process(pl,t):
    folder=ROOT/'data'/pl/f'28{t}'
    BASE['verify_state'](folder,pl,2,8)
    samples={d:[] for d in DELAYS}
    for rank in range(16):
        rows=[json.loads(line) for line in (folder/f'rank-{rank:02}.jsonl').read_text().splitlines()]
        if [r['delay'] for r in rows]!=(DELAYS if t=='A' else DELAYS[::-1]):
            raise ValueError('trial order')
        for r in rows:
            if (r['rank'],r['world'],r['trial'],r['seed'])!=(rank,16,t,349 if t=='A' else 1349):
                raise ValueError('rank mismatch')
            if r['buckets']!=[28<<20,28<<20,8<<20] or not 0<=r['rel']<.001 or len(r['ref'])!=REPEATS:
                raise ValueError('invalid gradient or repeats')
            for s in r['ref']+[r['trace']]:
                if s['delay']!=r['delay'] or not 0<s['total']<math.inf or not math.isfinite(s['loss']):
                    raise ValueError('invalid step')
                if r['delay']=='single' and rank==0 and s['wait']<12000:
                    raise ValueError('missing delay')
            samples[r['delay']].append(r)
    for d,rs in samples.items():
        ref=median(max(r['ref'][j]['total'] for r in rs) for j in range(REPEATS))
        traced=max(r['trace']['total'] for r in rs)
        bias=100*(traced/ref-1)
        for group,subset in [('r0',rs[:1]),('peers',rs[1:])]:
            vals=[metrics(r['kernels']) for r in subset]
            yield dict(platform=pl,trial=t,delay=d,group=group,
                       reference=round(ref,3),traced=round(traced,3),bias_pct=round(bias,3),
                       structural_only=int(abs(bias)>5),
                       **{k:round(median(v[k] for v in vals),4) for k in vals[0]})


def main(dest=ROOT/'reports'):
    rows=[row for pl in 'hp' for t in 'AB' for row in process(pl,t)]
    dest.mkdir(exist_ok=True)
    BASE['write'](dest/'summary.csv',rows)
    BASE['write'](dest/'paired.csv',[r for r in rows if r['group']=='peers'])


if __name__=='__main__':
    main()
