"""Replay DDP bucket experiment 494."""
from pathlib import Path
from runpy import run_path

ROOT=Path(__file__).resolve().parents[1]
LIB=run_path(str(ROOT.parent/'02.490-ddp-preserved-views/scripts/analyze.py'))

CUTS={'2e':[2048],'2w':[2516],'3e':[1408,2752],'3w':[1984,3040],
      '4e':[1024,2048,3072],'4w':[1792,2560,3328]}
GROUPS={'b25':25,**{'m'+k+s:48 for k in CUTS for s in 'NZ'}}
PAIRS=[('m'+k+'N','m'+k+'Z') for k in CUTS]
PAIRS.extend((f'm{n}e{s}',f'm{n}w{s}') for n in (2,3,4) for s in 'NZ')
PAIRS.extend(('m2eZ',f'm{n}eZ') for n in (3,4))
check=LIB['check']


def split(g):
    bounds=[0]+([] if g=='b25' else CUTS[g[1:3]])+[4096]
    return [[a,b] for a,b in zip(bounds,bounds[1:])]


def prediction(g):
    return 78+max((b-a)*70/1024+(64 if a and g[-1]=='N' else 0) for a,b in split(g))


def main(dest):
    LIB['analyze'](ROOT,dest,494,groups=GROUPS,modes=('e001',),pairs=PAIRS,extra=check,spans=split)
    import csv
    results=[]
    with (dest/'summary.csv').open() as f:
        for r in csv.DictReader(f):
            g=r['case'].split('_')[0]
            if g=='b25':
                continue
            v=prediction(g)
            results.append(dict(p=r['p'],trial=r['trial'],case=g,predicted=v,
                                observed=float(r['peak_mib']),error=float(r['peak_mib'])-v,
                                wall=float(r['wall'])))
    LIB['LIB']['LIB']['BASE']['write'](dest/'prediction.csv',results)


if __name__=='__main__':
    main(ROOT/'reports')
