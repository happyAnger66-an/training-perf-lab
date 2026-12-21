"""Check allocator predictions fixed before observing the sweep."""
from pathlib import Path
from runpy import run_path
import csv

ROOT=Path(__file__).resolve().parents[1]
LIB=run_path(str(ROOT.parent/'02.490-ddp-preserved-views/scripts/analyze.py'))
CUTS=(1024,1536,2048,2304,2560,2816,3072)


def split(g):
    if g=='b25':
        return [[0,4096]]
    cut=int(g[1:-1])
    return [[0,cut],[cut,4096]]


def predict(c,s):
    return 78+max(c*70/1024,(4096-c)*70/1024+(64 if s=='N' else 0))


def analyze(root,dest,n,cuts=CUTS,policies='NZ',modes=('e001',),steps=12,repeats=7):
    groups={'b25':25,**{f'm{c}{s}':48 for c in cuts for s in policies}}
    pairs=[(f'm2048{s}',f'm{c}{s}') for s in policies for c in cuts if c!=2048]
    if policies=='NZ':
        pairs.extend((f'm{c}N',f'm{c}Z') for c in cuts)
    LIB['analyze'](root,dest,n,groups=groups,modes=modes,steps=steps,repeats=repeats,pairs=pairs,
                   extra=LIB['check'],spans=split)
    records=[]
    with (dest/'summary.csv').open() as f:
        for r in csv.DictReader(f):
            g,m=r['case'].split('_')
            if g=='b25':
                continue
            c=int(g[1:-1])
            pred=predict(c,g[-1])
            peak=float(r['peak_mib'])
            records.append(dict(p=r['p'],trial=r['trial'],mode=m,policy=g[-1],cut=c,
                                predicted=pred,observed=peak,error=peak-pred,wall=float(r['wall'])))
    LIB['LIB']['LIB']['BASE']['write'](dest/'prediction.csv',records)


def main(dest):
    analyze(ROOT,dest,491)


if __name__=='__main__':
    main(ROOT/'reports')
