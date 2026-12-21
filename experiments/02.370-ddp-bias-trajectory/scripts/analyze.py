"""Replay full-rank timings, device counters and numerical checks."""
import json
import math
from pathlib import Path
from runpy import run_path
from statistics import median,mean
import sys

ROOT=Path(__file__).resolve().parents[1]
BASE=run_path(str(ROOT.parent/'02.316-multinode/scripts/analyze.py'))
from itertools import product


def decompose(norm,actual,distance,cos):
    if not (0<norm<math.inf and 0<actual<math.inf and 0<=distance<math.inf and -1.000001<=cos<=1.000001):
        raise ValueError('invalid vector statistics')
    ratio=actual/norm
    magnitude=(ratio-1)**2
    angle=2*ratio*(1-min(1.,cos))
    if not math.isclose((distance/norm)**2,magnitude+angle,rel_tol=1e-6,abs_tol=1e-10):
        raise ValueError('law of cosines failed')
    return dict(ratio=ratio,relative=distance/norm,cos=cos,
                angular_share=angle/(angle+magnitude) if angle+magnitude else 0.)


def process(pl,t):
    folder=ROOT/'data'/pl/f'28{t}'
    BASE['verify_state'](folder,pl,2,8)
    keys=list(product((0.01,0.1),(0,3),(1,2,4,8,16),('grad','update')))
    bykey={k:[] for k in keys}
    for rank in range(16):
        rows=[json.loads(s) for s in (folder/f'rank-{rank:02}.jsonl').read_text().splitlines()]
        if len(rows)!=len(keys) or {(r['lr'],r['bias'],r['step'],r['metric']) for r in rows}!=set(keys):
            raise ValueError('incomplete checkpoints')
        for r in rows:
            if (r['seed'],r['rank'],r['world'],r['trial'])!=(370 if t=='A' else 1370,rank,16,t):
                raise ValueError('identity mismatch')
            k=r['lr'],r['bias'],r['step'],r['metric']
            bykey[k].append(decompose(r['ref'],r['actual'],r['distance'],r['cos']))
    for (lr,bias,step,metric),group in bykey.items():
        if any(not math.isclose(v,r[k],rel_tol=1e-6,abs_tol=1e-8)
               for k,v in group[0].items() for r in group):
            raise ValueError('replica statistics mismatch')
        yield dict(platform=pl,trial=t,lr=lr,bias=bias,step=step,metric=metric,**group[0])


def main(dest):
    dest.mkdir(exist_ok=True,parents=True)
    rows=[r for pl in 'hp' for t in 'AB' for r in process(pl,t)]
    BASE['write'](dest/'summary.csv',rows)
    BASE['write'](dest/'paired.csv',[r for r in rows if (r['metric'],r['step']) in [('grad',1),('update',16)]])


if __name__=='__main__':
    main(Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/'reports')
