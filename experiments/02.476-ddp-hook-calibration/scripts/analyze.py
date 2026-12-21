"""Leave one trial out, then transfer the cap-specific correction to fresh runs."""
from pathlib import Path
from runpy import run_path
from statistics import median,mean
import csv

ROOT=Path(__file__).resolve().parents[1]
write=run_path(str(ROOT.parent/'02.316-multinode/scripts/analyze.py'))['write']
CAPS=(4,16,64)


def load(n):
    root,=ROOT.parent.glob(f'02.{n}-*')
    with (root/'reports/windows.csv').open() as f:
        rows=[r for r in csv.DictReader(f) if r['case'].endswith('_e001')]
    data={(r['p'],r['trial'],r['case'].split('_')[0],int(r['rep'])):float(r['wall']) for r in rows}
    if len(data)!=len(rows) or min(data.values())<=0:
        raise ValueError('invalid wall')
    return data


def speed(data,p,t,prefix,cap):
    return median(data[p,t,prefix+'25',i]/data[p,t,prefix+str(cap),i] for i in range(7))


def correct(raw,factor_target,factor_ref):
    # factor = duration with marker hook / native duration
    return raw*factor_target/factor_ref


def main(dest):
    dest.mkdir(exist_ok=True,parents=True)
    runs={n:load(n) for n in range(468,472)}
    cal=runs[470]
    summary,paired=[],[]
    for p in 'hp':
        for goal in (470,469,468):
            source=470 if goal==470 else 471
            rows=[]
            for t in 'AB':
                train=('B' if t=='A' else 'A') if goal==470 else 'AB'
                def factor(cap):
                    c=str(cap)
                    return mean(median(cal[p,u,'v'+c,i]/cal[p,u,'b'+c,i] for i in range(7)) for u in train)
                for c in CAPS:
                    raw=speed(runs[source],p,t,'v',c)
                    truth=speed(runs[goal],p,t,'b',c)
                    predicted=correct(raw,factor(c),factor(25))
                    rows.append(dict(p=p,source=source,goal=goal,trial=t,train=train,cap=c,raw=raw,
                                     factor=factor(c),baseline=factor(25),corrected=predicted,native=truth,
                                     before=100*abs(raw-truth),after=100*abs(predicted-truth)))
            paired.extend(rows)
            summary.append(dict(p=p,source=source,goal=goal,n=len(rows),
                                improved=sum(r['after']<r['before'] for r in rows),
                                mean_raw=mean(r['before'] for r in rows),mean_corrected=mean(r['after'] for r in rows),
                                max_raw=max(r['before'] for r in rows),max_corrected=max(r['after'] for r in rows)))
    write(dest/'summary.csv',summary)
    write(dest/'paired.csv',paired)


if __name__=='__main__':
    main(ROOT/'reports')
