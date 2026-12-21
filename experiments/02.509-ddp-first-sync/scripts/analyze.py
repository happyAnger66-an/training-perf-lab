"""Validate mixed synchronization and reconstruct the empty-start budget."""
from collections import defaultdict
from pathlib import Path
from runpy import run_path
from statistics import median
import csv

ROOT=Path(__file__).resolve().parents[1]
LIB=run_path(str(ROOT.parent/'02.504-ddp-reduced-set/scripts/analyze.py'))
CUTS=(2048,2432,2528)
UNIT=2**20


def count(s,steps):
    return steps+(steps if s=='E' else int(s=='G'))


def check(r,observe):
    s=r['case'].split('_')[0][-1]
    if (r['strategy'],r['view'],r['clear'],r['empty'],r['each'],r['models'],r['storages'])!=(
            s,True,s in '5N',True,s=='E',2,[]):
        raise ValueError('unexpected split policy')
    # The 02.487 memory validator maps the old prefix "a" to each=True.
    # Validate the real suffix above, then normalize this in-memory flag for that validator.
    r['each']=False
    diag=r['diagnostic']
    if (diag is not None)!=observe:
        raise ValueError('unexpected probe')
    if not observe:
        return
    phases=diag['phases']
    if len(phases)!=(2 if s=='5' else 4):
        raise ValueError('missing phase')
    for k,(i,j,sync,stores) in enumerate(phases):
        expected=(k,0) if s=='5' else divmod(k,2)
        if (i,j)!=expected or sync!=(s=='5' or j==1 or s=='E' or (s=='G' and i==0)):
            raise ValueError('unexpected sync phase')
        if sum(stores)!=64*UNIT or min(stores)<=0:
            raise ValueError('unexpected gradient size')


def analyze(root,dest,observe=False,number=509,steps=12,cuts=CUTS):
    groups={'b25':25,**{f'm{c}{s}':48 for c in cuts for s in 'NZGE'}}
    pairs=[(f'm{c}{s}',f'm{c}G') for c in cuts for s in 'NZE']
    pairs.extend(('b25',g) for g in groups if g!='b25')
    req=defaultdict(list)
    probes=defaultdict(list)
    memory=defaultdict(list)

    def extra(r):
        check(r,observe)
        key=r['trial'],r['case']
        # The outer validator visits h then p; use per-platform contiguous blocks below.
        memory[key].append((r['base']/UNIT,r['peak']/UNIT))
        req[key].append(LIB['PRE']['request'](r))
        if observe:
            diag=r['diagnostic']
            probes[key].append((diag['iterations'],tuple(len(x[3]) for x in diag['phases'])))
        return {}

    LIB['LIB']['LIB']['analyze'](root,dest,number,groups=groups,modes=('e001',),steps=steps,
                                 pairs=pairs,extra=extra,spans=LIB['LIB']['split'])
    with (dest/'windows.csv').open() as f:
        data=list(csv.DictReader(f))
    records=[]
    traces=[]
    for pi,p in enumerate('hp'):
        block=slice(pi*112,(pi+1)*112)
        for t in 'AB':
            for g in groups:
                if g=='b25':
                    continue
                c,s=int(g[1:-1]),g[-1]
                case=g+'_e001'
                v=[x for x in data if (x['p'],x['trial'],x['case'])==(p,t,case)]
                assert len(v)==7 and len(req[t,case])==224
                pred=LIB['LIB']['predict'](c,'N' if s in 'NZ' else 'Z')
                val=req[t,case][block]
                maxima=[max(val[i:i+16]) for i in range(0,112,16)]
                worst=max(float(x['peak_mib']) for x in v)
                bases,peaks=zip(*memory[t,case][block])
                records.append(dict(p=p,trial=t,cut=c,policy=s,sync=count(s,steps),prediction=pred,
                                    req_error=max(abs(x-pred) for x in maxima),
                                    base=median(bases),absolute=max(peaks),under=max(worst-pred,0),
                                    peak=median(float(x['peak_mib']) for x in v),worst=worst,fits=int(worst<=260),
                                    wall=median(float(x['wall']) for x in v),
                                    max_ppm=max(float(x['full_ppm']) for x in v)))
                if observe:
                    measurements=probes[t,case][block]
                    for pattern in sorted(set(x[1] for x in measurements)):
                        iters=[i for i,a in measurements if a==pattern]
                        traces.append(dict(p=p,trial=t,cut=c,policy=s,n=len(iters),
                                          storage_counts='/'.join(map(str,pattern)),expected=count(s,steps),
                                          logged_min=min(iters),logged_max=max(iters),
                                          matched=sum(x==count(s,steps) for x in iters)))
    LIB['WRITE'](dest/'budget.csv',records)
    if observe:
        LIB['WRITE'](dest/'probes.csv',traces)


def main(dest):
    analyze(ROOT,dest)


if __name__=='__main__':
    main(ROOT/'reports')
