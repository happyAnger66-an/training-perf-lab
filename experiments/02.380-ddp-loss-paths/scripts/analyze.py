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
CASES={f'{place}_{path}':(place,path) for place in ['plain','head','tail','all']
       for path in ['square','mse','diff']}


PHASES=['forward','loss','cast','block4','block3','block2','block1','sgd']


def peaks(rs):
    if any(list(r['phases'])!=PHASES or r['peak']!=max(r['phases'].values())
           or min(r['phases'].values())<=0 for r in rs):
        raise ValueError('phase mismatch')
    return {k:max(r['phases'][k]-r['base'] for r in rs)/(1<<20) for k in PHASES}


def process(root,pl,t,number,spec,steps,repeats,trace,heavy,width):
    folder=root/'data'/pl/f'28{t}'
    BASE['verify_state'](folder,pl,2,8)
    samples={(c,i):[] for c in spec for i in range(repeats)}
    buckets=set()
    for rank in range(16):
        rows=[json.loads(line) for line in (folder/f'rank-{rank:02}.jsonl').read_text().splitlines()]
        if len(rows)!=len(samples) or {(r['case'],r['rep']) for r in rows}!=samples.keys():
            raise ValueError('incomplete schedule')
        for index,r in enumerate(rows):
            c,i=r['case'],r['rep']
            if ((r['seed'],r['rank'],r['world'],r['trial'])!=(number if t=='A' else 1000+number,rank,16,t)
                    or not 0<=r['rel']<.001 or not 0<r['total']<math.inf or r['steps']!=steps
                    or (i,r['pos'])!=divmod(index,len(spec)) or r['width']!=width
                    or r['n']!=(heavy if rank%2==0 else 8192-heavy)
                    or sum(r['buckets'])!=64*width**2 or bool(r['phases'])!=trace
                    or not 0<r['base']<r['peak']):
                raise ValueError('invalid timing, shape or update')
            samples[c,i].append(r)
            buckets.add(tuple(r['buckets']))
    if len(buckets)!=1 or any(len({r['pos'] for r in group})!=1 for group in samples.values()):
        raise ValueError('inconsistent bucket or order')
    wall={k:max(r['total'] for r in rs) for k,rs in samples.items()}
    for c,(place,path) in spec.items():
        rs=[r for i in range(repeats) for r in samples[c,i]]
        metrics={}
        if trace:
            phases=peaks(rs)
            metrics.update(phases,stage=max(phases,key=phases.get))
        else:
            metrics['step_us']=median(wall[c,i] for i in range(repeats))/steps
            metrics['speed']=median(wall[place+'_square',i]/wall[c,i] for i in range(repeats))
            metrics['wins']=sum(wall[place+'_square',i]>wall[c,i] for i in range(repeats))
        peak=max(r['peak']-r['base'] for r in rs)/(1<<20)
        yield dict(platform=pl,trial=t,case=c,heavy=heavy,width=width,peak=peak,
                   max_rel=f"{max(r['rel'] for r in rs):.6e}",**metrics)


def replay(root,dest,number,spec=CASES,steps=1,repeats=5,trace=True,heavy=7168,width=1024):
    dest.mkdir(exist_ok=True,parents=True)
    rows=[r for pl in 'hp' for t in 'AB'
          for r in process(root,pl,t,number,spec,steps,repeats,trace,heavy,width)]
    BASE['write'](dest/'summary.csv',rows)
    bases={(r['platform'],r['trial'],r['case'].split('_')[0]):r['peak'] for r in rows if r['case'].endswith('_square')}
    for r in rows:
        r['saved_MiB']=bases[r['platform'],r['trial'],r['case'].split('_')[0]]-r['peak']
    BASE['write'](dest/'paired.csv',rows)
    return rows


def main(dest):
    replay(ROOT,dest,380)

if __name__=='__main__':
    main(Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/'reports')
