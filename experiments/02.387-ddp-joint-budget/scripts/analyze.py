"""Replay full-rank timings, device counters and numerical checks."""
import json
import math
from pathlib import Path
from runpy import run_path
from statistics import median,mean
import sys

ROOT=Path(__file__).resolve().parents[1]
BASE=run_path(str(ROOT.parent/'02.316-multinode/scripts/analyze.py'))
STEPS=12
REPEATS=7
CASES={'full':('balanced','full','global'),'fixed_last':('fixed','last','global')}
for case in ('head12_square','head8_square','head8_mse','head8_manual','single8_manual',
             'head12_manual','single8_square','none_manual'):
    CASES['fixed_'+case]=('fixed','buffer','global')


def split(layout,j):
    return {'balanced':[2048,2048],'fixed':[3584,3584],'swap':[3584,512]}[layout][j]


def weights(spans,norm):
    sizes=[b-a for a,b in spans]
    if len(sizes)!=2 or min(sizes)<=0:
        raise ValueError('bad split')
    return [4096/{'global':4096,'local':sum(sizes),'micro':2*n}[norm] for n in sizes]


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
                    or len(r['layout'])!=2 or r["base"]<=0 or (r["base"]>=r["peak"] and (index!=0 or rank%2==0)) or not 0<r["prepared"]<r["peak"]):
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
        inc=peak(c,'peak','base')
        ref=peak(layout+'_last','peak','base') if layout+'_last' in spec else inc
        equal=min(factors)==max(factors)==1
        yield dict(platform=pl,trial=t,case=c,step_us=step,rows_s=65536e6/step,
                   base_drop=sum(r["prepared"]<r["base"] for i in range(REPEATS) for r in samples[c,i]),
                   base_MiB=max(r['base'] for i in range(REPEATS) for r in samples[c,i])/(1<<20),
                   peak_MiB=max(r['peak'] for i in range(REPEATS) for r in samples[c,i])/(1<<20),
                   prep_MiB=peak(c,'prepared','base'),train_MiB=peak(c,'peak','prepared'),
                   inc_MiB=inc,ratio=inc/ref if layout+'_last' in spec else '',
                   min_rel=f'{min(rel):.6e}',max_rel=f'{max(rel):.6e}',
                   valid=int(equal and max(rel)<0.02),
                   vs_full=speed('full') if equal else '',
                   vs_last=speed(layout+'_last') if layout+'_last' in spec else '',
                   vs_head12=speed('fixed_head12_square'),
                   max_rows=4096 if c=='full' else 3584 if sync=='last' else 7168 if layout=='fixed' else 4096,
                   copy_MiB=384 if sync in ('cat','buffer') else 0)


def replay(root,dest,number,spec,cut):
    dest.mkdir(exist_ok=True,parents=True)
    rows=[r for pl in 'hp' for t in 'AB' for r in process(root,pl,t,number,spec,cut)]
    BASE['write'](dest/'summary.csv',rows)
    return rows


def main(dest):
    rows=replay(ROOT,dest,387,CASES,split)
    if not all(r['valid'] for r in rows):
        raise ValueError('update failed')
    BASE['write'](dest/'paired.csv',[r for r in rows if r['case']!='full'])
    budgets=[]
    for pl in 'hp':
        for trial in 'AB':
            for layout in ['fixed']:
                group=[r for r in rows if r['platform']==pl and r['trial']==trial and r['case'].startswith(layout)]
                for limit in [1,1.25,1.5,2]:
                    win=winner(group,limit)
                    budgets.append(dict(platform=pl,trial=trial,layout=layout,limit=limit,
                                        winner=win['case'],ratio=win['ratio'],speed=win['vs_last']))
    BASE['write'](dest/'budget.csv',budgets)


def winner(group,limit):
    return min((r for r in group if r['ratio']<=limit and r['valid']),key=lambda r:r['step_us'])


if __name__=='__main__':
    main(Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/'reports')
