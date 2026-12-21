"""Replay full-rank timings, device counters and numerical checks."""
import json
import math
from pathlib import Path
from runpy import run_path
from statistics import median,mean
import sys

ROOT=Path(__file__).resolve().parents[1]
BASE=run_path(str(ROOT.parent/'02.316-multinode/scripts/analyze.py'))
STEPS=1
REPEATS=5
CASES={'full':('balanced','full','global'),
       'fixed_buffer':('fixed','buffer','global')}
for where in ('head','tail'):
    for n in (4,8,12):
        CASES[f'fixed_{where}{n}']=('fixed','buffer','global')
CASES['fixed_head16']=('fixed','buffer','global')


def split(layout,j):
    return {'balanced':[2048,2048],'fixed':[3584,3584],'swap':[3584,512]}[layout][j]


def weights(spans,norm):
    sizes=[b-a for a,b in spans]
    if len(sizes)!=2 or min(sizes)<=0:
        raise ValueError('bad split')
    return [4096/{'global':4096,'local':sum(sizes),'micro':2*n}[norm] for n in sizes]


PHASES=['forward','loss','cast','block4','block3','block2','block1','sgd']


def peaks(rs):
    if any(list(r['phases'])!=PHASES or r['peak']!=max(r['phases'].values())
           or min(r['phases'].values())<=0 for r in rs):
        raise ValueError('phase mismatch')
    return {k:max(r['phases'][k]-r['base'] for r in rs)/(1<<20) for k in PHASES}


def process(root,pl,t,number,spec,cut):
    folder=root/'data'/pl/f'28{t}'
    BASE['verify_state'](folder,pl,2,8)
    samples={(c,i):[] for c in spec for i in range(REPEATS)}
    for rank in range(16):
        rows=[json.loads(line) for line in (folder/f'rank-{rank:02}.jsonl').read_text().splitlines()]
        if len(rows)!=len(samples) or {(r['case'],r['rep']) for r in rows}!=samples.keys():
            raise ValueError('incomplete schedule')
        for index,r in enumerate(rows):
            c,i=r['case'],r['rep']
            if ((r['seed'],r['rank'],r['world'],r['trial'])!=(number if t=='A' else 1000+number,rank,16,t)
                    or not 0<=r['rel']<math.inf or not 0<r['host']<math.inf or not 0<=r['tail']<math.inf
                    or not math.isclose(r['total'],r['host']+r['tail'],abs_tol=0.01)
                    or r['buckets']!=[28<<20,28<<20,8<<20] or r['steps']!=STEPS
                    or (i,r['pos'])!=divmod(index,len(spec)) or tuple(r['spec'])!=spec[c]
                    or len(r['layout'])!=2 or not 0<r["base"] or not 0<r["prepared"]<r["peak"]):
                raise ValueError('invalid timing or update')
            samples[c,i].append(r)
    wall={}
    for (c,i),rs in samples.items():
        if len({r['pos'] for r in rs})!=1:
            raise ValueError('rank order mismatch')
        for j in range(2):
            boundary=cut(spec[c][0],j)
            for k in range(0,16,2):
                if [rs[k]['layout'][j],rs[k+1]['layout'][j]]!=[[0,boundary],[boundary,4096]]:
                    raise ValueError('sample gap or overlap')
        wall[c,i]=max(r['total'] for r in rs)
    for c,(layout,sync,norm) in spec.items():
        step=median(wall[c,i] for i in range(REPEATS))/STEPS
        rel=[r['rel'] for i in range(REPEATS) for r in samples[c,i]]
        factors=[v for r in samples[c,0] for v in weights(r['layout'],norm)]
        def speed(base):
            return median(wall[base,i]/wall[c,i] for i in range(REPEATS))
        def peak(key,x,y):
            return max(r[x]-r[y] for i in range(REPEATS) for r in samples[key,i])/(1<<20)
        values=peaks([r for i in range(REPEATS) for r in samples[c,i]])
        if max(rel)>=.02:
            raise ValueError('update mismatch')
        yield dict(platform=pl,trial=t,case=c,**values,peak=max(values.values()),
                   stage=max(values,key=values.get),max_rel=f'{max(rel):.6e}')


def main(dest):
    dest.mkdir(exist_ok=True,parents=True)
    rows=[r for pl in 'hp' for t in 'AB' for r in process(ROOT,pl,t,379,CASES,split)]
    BASE['write'](dest/'summary.csv',rows)
    import csv
    with (ROOT.parent/'02.378-ddp-checkpoint-phases/reports/summary.csv').open() as f:
        prev={(r['platform'],r['trial'],r['case']):float(r['peak']) for r in csv.DictReader(f)}
    for r in rows:
        r['vs_378_MiB']=r['peak']-prev[r['platform'],r['trial'],r['case']]
    BASE['write'](dest/'paired.csv',rows)

if __name__=='__main__':
    main(Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/'reports')
