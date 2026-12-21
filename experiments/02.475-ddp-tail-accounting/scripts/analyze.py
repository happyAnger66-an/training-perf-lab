"""Paired accounting of the last-ready tail against backward and wall."""
import csv
from pathlib import Path
from runpy import run_path
from statistics import mean

ROOT=Path(__file__).resolve().parents[1]
PREV=ROOT.parent/'02.471-ddp-bucket-timeline'
write=run_path(str(ROOT.parent/'02.316-multinode/scripts/analyze.py'))['write']
PHASES=('to_ready','spread','tail','drain')
FIELDS=(*PHASES,'backward','wall')


def check(r):
    if min(r.values())<0 or abs(sum(r[k] for k in PHASES)-r['backward'])>4e-6:
        raise ValueError('lost backward interval')


def main(dest):
    dest.mkdir(exist_ok=True,parents=True)
    table={}
    with (PREV/'reports/windows.csv').open() as f:
        for r in csv.DictReader(f):
            if not r['case'].startswith('v'):
                continue
            group,m=r['case'].split('_')
            key=r['p'],r['trial'],m,int(group[1:]),int(r['rep'])
            values={k:float(r[k]) for k in FIELDS}
            check(values)
            if key in table:
                raise ValueError('duplicate block')
            table[key]=values
    if len(table)!=336:
        raise ValueError('missing cases')
    summary,paired=[],[]
    for p in 'hp':
        for m in ('a001','e001','z001'):
            def blocks(cap):
                return [table[p,t,m,cap,i] for t in 'AB' for i in range(7)]
            for cap in (4,16,25,64):
                values=blocks(cap)
                av={k:mean(r[k] for r in values) for k in FIELDS}
                check(av)
                summary.append(dict(p=p,mode=m,cap=cap,**av))
                if cap==64:
                    continue
                delta=[{k:b[k]-a[k] for k in FIELDS} for a,b in zip(values,blocks(64),strict=True)]
                longer=[r for r in delta if r['tail']>0]
                paired.append(dict(p=p,mode=m,ref=cap,test=64,blocks=len(delta),longer=len(longer),
                                   backward_faster=sum(r['backward']<0 for r in longer),
                                   wall_faster=sum(r['wall']<0 for r in longer),
                                   **{k:mean(r[k] for r in delta) for k in FIELDS}))
    write(dest/'summary.csv',summary)
    write(dest/'paired.csv',paired)


if __name__=='__main__':
    main(ROOT/'reports')
