"""Retrospective transfer of bucket selection criteria to native, marker-free runs."""
import csv
from pathlib import Path
from runpy import run_path
from statistics import mean

ROOT=Path(__file__).resolve().parents[1]
LIB=run_path(str(ROOT.parent/'02.478-ddp-bucket-rows/scripts/analyze.py'))
CAPS=(32,48,60,64)


def table(number):
    root,=ROOT.parent.glob(f'02.{number}-*')
    with (root/'reports/summary.csv').open() as f:
        records=list(csv.DictReader(f))
    data={(r['p'],r['trial'],int(r['rows']),r['case']):r for r in records}
    if len(data)!=112:
        raise ValueError('incomplete summary')
    return data


def penalty(values,cap):
    if set(values)!=set(CAPS) or min(values.values())<=0:
        raise ValueError('not comparable')
    return 100*(values[cap]/min(values.values())-1)


def main(dest):
    dest.mkdir(exist_ok=True,parents=True)
    marked,plain=table(479),table(478)
    summary,paired=[],[]
    for p in 'hp':
        for rule in ('tail','backward','wall','fixed48','fixed64','native_two'):
            records=[]
            for m in LIB['ROWS']:
                def score(cap):
                    c=('b' if rule=='native_two' else 'v')+str(cap)
                    k='wall' if rule=='native_two' else rule
                    return mean(float(marked[p,t,m,c][k]) for t in 'AB')
                if rule.startswith('fixed'):
                    selected=int(rule[5:])
                else:
                    selected=min((48,64) if rule=='native_two' else CAPS,key=score)
                for t in 'AB':
                    v={cap:float(plain[p,t,m,'b'+str(cap)]['wall']) for cap in CAPS}
                    best=min(v,key=v.get)
                    records.append(dict(p=p,rule=rule,rows=m,trial=t,selected=selected,best=best,
                                        time=v[selected],lowest=v[best],extra_pct=penalty(v,selected)))
            paired.extend(records)
            summary.append(dict(p=p,rule=rule,n=len(records),hits=sum(r['best']==r['selected'] for r in records),
                                mean_pct=mean(r['extra_pct'] for r in records),
                                worst_pct=max(r['extra_pct'] for r in records),
                                picks='/'.join(str(r['selected']) for r in records[::2])))
    for name,records in [('summary',summary),('paired',paired)]:
        LIB['BASE']['write'](dest/(name+'.csv'),records)


if __name__=='__main__':
    main(ROOT/'reports')
