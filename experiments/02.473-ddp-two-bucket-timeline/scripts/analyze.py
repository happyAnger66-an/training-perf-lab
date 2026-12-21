"""Replay DDP bucket experiment 473."""
from pathlib import Path
import json
from statistics import median
from runpy import run_path

ROOT=Path(__file__).resolve().parents[1]
LIB=run_path(str(ROOT.parent/'02.470-ddp-hook-controls/scripts/analyze.py'))


def main(dest):
    LIB['analyze'](ROOT,dest,473,groups={'b25':25,'v32':32,'v48':48,'v60':60,'v64':64},
                   modes=('e001','z001'),track=True,extra=LIB['timeline'],
                   pairs=[('v32','v48'),('v32','v60'),('v32','v64')])

    # A second bucket can be ready while the first Future is still pending.
    residual=[]
    for p in 'hp':
        for t in 'AB':
            samples={}
            for file in (ROOT/'data'/p/('28'+t)).glob('rank-*.jsonl'):
                for row in map(json.loads,file.read_text().splitlines()):
                    if len(row['buckets'])!=2:
                        continue
                    for a,b in row['trace']['communication'][1:]:
                        samples.setdefault(row['case'],[]).append((a[3]-b[2],b[3]-b[2]))
            for c,pairs in sorted(samples.items()):
                if len(pairs)!=16*7*11:
                    raise ValueError('missing pair')
                lags=[x for x,y in pairs]
                residual.append(dict(p=p,trial=t,case=c,n=len(lags),pending=sum(x>0 for x in lags),
                                     lag=median(lags),second=median(y for x,y in pairs)))
    LIB['LIB']['BASE']['write'](dest/'pending.csv',residual)


if __name__=='__main__':
    main(ROOT/'reports')
