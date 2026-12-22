"""Compare fixed and recurrent synchronization costs on matched update windows."""
from pathlib import Path
from runpy import run_path
from statistics import median
import csv

ROOT=Path(__file__).resolve().parents[1]
WRITE=run_path(str(ROOT.parent/'02.316-multinode/scripts/analyze.py'))['write']


def load(n):
    folder,=ROOT.parent.glob(f'02.{n}-*')
    with (folder/'reports/windows.csv').open() as f:
        rows=list(csv.DictReader(f))
    index={(r['p'],r['trial'],r['case'].split('_')[0],int(r['rep'])):r for r in rows}
    if len(index)!=len(rows) or len(rows)!=252:
        raise ValueError('incomplete windows')
    return index


def paired(g,ref):
    if len(g)!=7 or len(ref)!=7 or min(g+ref)<=0:
        raise ValueError('invalid times')
    return [x-y for x,y in zip(g,ref)],[y/x for x,y in zip(g,ref)]


def main(dest):
    dest.mkdir(exist_ok=True,parents=True)
    data={12:load(513),48:load(514)}
    if any(data[12][k]['pos']!=data[48][k]['pos'] for k in data[12]):
        raise ValueError('order changed')
    rows,summary=[],[]
    for p in 'hp':
        for cut in (2048,2432):
            for s in 'ZE':
                wins=[]
                for t in 'AB':
                    estimate=None
                    for steps,x in data.items():
                        def times(letter):
                            return [float(x[p,t,f'm{cut}{letter}',r]['wall']) for r in range(7)]
                        d,ratios=paired(times('G'),times(s))
                        wins.append(sum(v>1 for v in ratios))
                        for i in range(7):
                            rows.append(dict(p=p,cut=cut,ref=s,trial=t,steps=steps,rep=i,
                                             step_diff=d[i],window_diff=d[i]*steps,speed=ratios[i]))
                        if steps==12:
                            estimate=median(d)/4
                        summary.append(dict(p=p,cut=cut,ref=s,trial=t,steps=steps,step_diff=median(d),
                                            low=min(d),high=max(d),window_diff=median(d)*steps,
                                            speed=median(ratios),wins=wins[-1],
                                            fixed_prediction=estimate if steps==48 and s=='Z' else ''))
                for r in summary[-4:]:
                    r['consistent']=int(min(wins)>=5)
    WRITE(dest/'summary.csv',summary)
    WRITE(dest/'paired.csv',rows)


if __name__=='__main__':
    main(ROOT/'reports')
