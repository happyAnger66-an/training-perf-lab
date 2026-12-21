"""Deterministic synthetic cycles, plus independent exhaustive checks on prefixes."""
from itertools import permutations
from pathlib import Path
from runpy import run_path
from random import Random
from statistics import median
import sys

ROOT=Path(__file__).resolve().parents[1]
M=run_path(str(ROOT/'scripts/predict.py'))
write=run_path(str(ROOT.parent/'02.316-multinode/scripts/analyze.py'))['write']


def brute(seq):
    return min(M['peak'](tuple(x for ab in zip(a,b) for x in ab))
               for a in permutations(seq[::2]) for b in permutations(seq[1::2]))


def main(dest):
    dest.mkdir(exist_ok=True,parents=True)
    rng=Random(446)
    rows=[]
    summary=[]
    for kind,count in [('uniform',128),('split',64)]:
        for i in range(count):
            seq=tuple(rng.randint(4096,7168) if kind=='uniform' else
                      rng.randint(4096,4288)+(2880 if j%2 else 0) for j in range(12))
            if brute(seq[:6])!=M['peak'](M['plan'](seq[:6])):
                raise ValueError('prefix optimum')
            for method,s in [('input',seq),('ordered',M['ordered'](seq)),('plan',M['plan'](seq))]:
                if any(sorted(seq[j::2])!=sorted(s[j::2]) for j in (0,1)):
                    raise ValueError('parity changed')
                rows.append(dict(kind=kind,index=i,method=method,cycle=' '.join(map(str,s)),
                                 peak=M['peak'](s),MiB=M['memory'](s)))
        for method in ('input','ordered','plan'):
            group=[r for r in rows if r['kind']==kind and r['method']==method]
            summary.append(dict(kind=kind,method=method,n=count,fit=sum(r['MiB']<=64 for r in group),
                                median_jump=median(r['peak'] for r in group),worst=max(r['peak'] for r in group)))
    write(dest/'summary.csv',summary)
    write(dest/'paired.csv',rows)


if __name__=='__main__':
    main(Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/'reports')
