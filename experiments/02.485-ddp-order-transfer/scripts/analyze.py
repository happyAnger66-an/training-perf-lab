"""Compare paired changes in reduction schedule, order, and their interaction."""
import csv
from pathlib import Path
from runpy import run_path
from statistics import median

ROOT=Path(__file__).resolve().parents[1]
write=run_path(str(ROOT.parent/'02.316-multinode/scripts/analyze.py'))['write']


def read(n,count):
    root,=ROOT.parent.glob(f'02.{n}-*')
    with (root/'reports/windows.csv').open() as f:
        rows=list(csv.DictReader(f))
    values={(r['p'],r['trial'],int(r['rows']),r['case'],int(r['rep'])):float(r['wall']) for r in rows}
    if len(values)!=count or len(rows)!=count or min(values.values())<=0:
        raise ValueError('incomplete windows')
    return values


def compare(s,b,e_s,e_b):
    # Positive values are time saved by delaying the reduction or processing the larger part last.
    return dict(delay=((e_s-s)+(e_b-b))/2,order=((s-b)+(e_s-e_b))/2,
                interaction=(s-b)-(e_s-e_b),late_order=s-b,each_order=e_s-e_b)


def main(dest):
    dest.mkdir(exist_ok=True,parents=True)
    old=read(480,448)
    new=read(482,672)
    summary,paired=[],[]
    for p in 'hp':
        for m in (4096,8192):
            for cap in (25,48,64):
                blocks=[]
                for t in 'AB':
                    for i in range(7):
                        def get(k,d=new):
                            return d[p,t,m,k+str(cap),i]
                        x=compare(get('s'),get('b'),get('as'),get('ab'))
                        blocks.append(x)
                        paired.append(dict(p=p,rows=m,cap=cap,trial=t,rep=i,**x))
                def order_sign(d,t):
                    return median(d[p,t,m,'s'+str(cap),i]-d[p,t,m,'b'+str(cap),i]
                                  for i in range(7))>0
                signs=['+' if order_sign(d,t) else '-' for d in (old,new) for t in 'AB']
                summary.append(dict(p=p,rows=m,cap=cap,n=len(blocks),
                                    schedule_wins=sum(x['delay']>0 for x in blocks),
                                    larger_than_order=sum(x['delay']>abs(x['order']) for x in blocks),
                                    signs=''.join(signs),**{k:median(x[k] for x in blocks) for k in blocks[0]}))
    write(dest/'summary.csv',summary)
    write(dest/'paired.csv',paired)


if __name__=='__main__':
    main(ROOT/'reports')
