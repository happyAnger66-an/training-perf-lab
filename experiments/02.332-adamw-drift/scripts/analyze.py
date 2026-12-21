"""Replay full-rank timings, device counters and numerical checks."""
import json
import math
from pathlib import Path
from runpy import run_path
from statistics import median,mean
import sys

ROOT=Path(__file__).resolve().parents[1]
BASE=run_path(str(ROOT.parent/'02.316-multinode/scripts/analyze.py'))
MODES=['full','gather','foreach','foreach_shard','fused','fused_shard','repeat']
CASES=[(m,i) for m in MODES for i in (1,5,20,41)]


def passed(rel):
    if not 0<=rel<math.inf:
        raise ValueError("invalid deviation")
    return int(rel<0.001)


def process(pl,t):
    folder=ROOT/'data'/pl/f'28{t}'
    BASE['verify_state'](folder,pl,2,8)
    samples={key:[] for key in CASES}
    for rank in range(16):
        rows=[json.loads(line) for line in (folder/f'rank-{rank:02}.jsonl').read_text().splitlines()]
        if len(rows)!=len(CASES) or {(r['mode'],r['step']) for r in rows}!=samples.keys():
            raise ValueError("missing or duplicate configuration")
        for r in rows:
            m=r['mode']
            ref=m.split('_')[0] if m.endswith('_shard') else 'full'
            if ((r['seed'],r['rank'],r['world'],r['trial'],r['reference'])!=(332 if t=='A' else 1332,rank,16,t,ref)
                    or not 0<r['loss']<math.inf):
                raise ValueError("invalid observation")
            samples[m,r['step']].append(r)
    for (m,i),rs in samples.items():
        r=rs[0]
        if not all(0<=r[k]<=16777216 for k in ('loop_diff','matched_diff')):
            raise ValueError('invalid BF16 count')
        yield dict(platform=pl,trial=t,mode=m,step=i,loss=mean(x['loss'] for x in rs),
                   vs_loop=f"{r['loop']:.6e}",bf16_changes=r['loop_diff'],pass_loop=passed(r['loop']),
                   reference=r['reference'],vs_ref=f"{r['matched']:.6e}",changes_ref=r['matched_diff'],
                   pass_ref=passed(r['matched']))


def main(dest):
    dest.mkdir(exist_ok=True,parents=True)
    rows=[]
    pairs=[]
    for pl in 'hp':
        lookup={}
        for t in 'AB':
            for r in process(pl,t):
                rows.append(r)
                lookup[t,r['mode'],r['step']]=r
        for m in MODES:
            seq=[lookup[t,m,41] for t in 'AB']
            if not all(lookup[t,m,1]['loss']>lookup[t,m,41]['loss'] for t in 'AB'):
                raise ValueError("loss did not improve")
            pairs.append(dict(platform=pl,mode=m,reference=seq[0]['reference'],
                              max_loop_pct=max(float(r['vs_loop']) for r in seq)*100,
                              max_ref_l2=f"{max(float(r['vs_ref']) for r in seq):.6e}",
                              changed_loop=max(r['bf16_changes'] for r in seq),
                              changed_ref=max(r['changes_ref'] for r in seq),
                              pass_loop=min(r['pass_loop'] for r in seq),pass_ref=min(r['pass_ref'] for r in seq)))
    BASE['write'](dest/'summary.csv',rows)
    BASE['write'](dest/'paired.csv',pairs)


if __name__=='__main__':
    main(Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/'reports')
