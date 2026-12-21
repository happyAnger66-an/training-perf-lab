"""Compare observed scalar DDP gradients to exact rational expectations."""
from fractions import Fraction
import json
from pathlib import Path
from runpy import run_path
import sys

ROOT=Path(__file__).resolve().parents[1]
BASE=run_path(str(ROOT.parent/'02.316-multinode/scripts/analyze.py'))
CASES={'even':[(4,4)]*16,'micro':[(2,6)]*16,'rank':[(2,2),(6,6)]*8,'masked':[(0,2),(4,8)]*8}
MODES=('equal','local','global')


def expected(sizes,mode):
    result=Fraction()
    total=sum(map(sum,sizes))
    for rank,pair in enumerate(sizes):
        for i,count in enumerate(pair):
            if not count:
                continue
            target=(1,3,5,7)[2*(rank%2)+i]
            denom={'equal':len(sizes)*2*count,'local':len(sizes)*sum(pair),'global':total}[mode]
            result-=Fraction(target*count,denom)
    return float(result)


def measure():
    rows=[]
    for pl in 'hp':
        folder=ROOT/'data'/pl/'28A'
        BASE['verify_state'](folder,pl,2,8)
        samples={(case,m):[] for case in CASES for m in MODES}
        for rank in range(16):
            lines=[json.loads(line) for line in (folder/f'rank-{rank:02}.jsonl').read_text().splitlines()]
            if [(r['case'],r['mode']) for r in lines]!=list(samples):
                raise ValueError('missing or duplicated observation')
            for r in lines:
                sizes=CASES[r['case']]
                if ((r['world'],r['rank'],r['trial'])!=(16,rank,'A') or tuple(r['sizes'])!=sizes[rank]
                        or r['total']!=sum(map(sum,sizes))):
                    raise ValueError("invalid counts")
                samples[r['case'],r['mode']].append(r['grad'])
        for (case,m),grads in samples.items():
            pred=expected(CASES[case],m)
            true=expected(CASES[case],'global')
            if len(set(grads))!=1 or not abs(grads[0]-pred)<1e-5:
                raise ValueError("unexpected DDP reduction")
            rows.append(dict(platform=pl,case=case,mode=m,total=sum(map(sum,CASES[case])),
                             predicted=pred,observed=grads[0],target=true,abs_error=abs(grads[0]-true)))
    return rows


if __name__=='__main__':
    dest=Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/'reports'
    dest.mkdir(exist_ok=True,parents=True)
    BASE['write'](dest/'summary.csv',measure())
