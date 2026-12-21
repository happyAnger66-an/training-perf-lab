"""Validate the deduplicated gradient storage and stage-by-stage peak records."""
from pathlib import Path
from runpy import run_path
from statistics import median
import json

ROOT=Path(__file__).resolve().parents[1]
LIB=run_path(str(ROOT.parent/'02.488-ddp-gradient-storage/scripts/analyze.py'))
BASE=LIB['LIB']['BASE']
GROUPS=[k+'48'+s for k in 'bqa' for s in 'NZCD']
UNIT=2**20


def validate(mark):
    if (mark['gradients'] not in (0,16) or sum(mark['sizes'])!=mark['gradients']*4*UNIT
            or mark['peak']<mark['allocated'] or mark['sizes'] not in ([],[48*UNIT,16*UNIT],[4*UNIT]*16)):
        raise ValueError('unexpected storage or peak')


def analyze(root,dest,n_run):
    dest.mkdir(exist_ok=True,parents=True)
    stages,summary,paired=[],[],[]
    for p in 'hp':
        for trial in 'AB':
            folder=root/'data'/p/('28'+trial)
            BASE['verify_state'](folder,p,2,8)
            table={g:[] for g in GROUPS}
            for rank in range(16):
                lines=(folder/f'rank-{rank:02}.jsonl').read_text().splitlines()
                for g,r in zip(GROUPS,map(json.loads,lines),strict=True):
                    if (r['case'],r['rank'],r['world'],r['seed'],r['trial'])!=(
                            g,rank,16,n_run+1000*(trial=='B'),trial):
                        raise ValueError('wrong case')
                    LIB['check'](r)
                    if (r['spans']!=LIB['LIB']['SPLITS'][g[0]] or r['buckets']!=[48*UNIT,16*UNIT]
                            or not 0<=r['full']<.01):
                        raise ValueError('wrong input or update')
                    phases=['zero','f0','b0']+([] if g[0]=='b' else ['f1','b1'])+['step']
                    if [v['phase'] for v in r['marks']]!=phases*3:
                        raise ValueError('step order')
                    for v in r['marks']:
                        validate(v)
                    table[g].append(r['marks'])
            per={}
            for g in GROUPS:
                n=len(table[g][0])//3
                for i in range(3):
                    block=[]
                    for j in range(n):
                        v=[row[n*i+j] for row in table[g]]
                        if any(x['sizes']!=v[0]['sizes'] for x in v):
                            raise ValueError('rank storage mismatch')
                        block.append(dict(p=p,trial=trial,case=g,step=i+1,phase=v[0]['phase'],
                                          stores=len(v[0]['sizes']),grad_mib=sum(v[0]['sizes'])/UNIT,
                                          allocated=max(x['allocated'] for x in v)/UNIT,
                                          peak=max(x['peak'] for x in v)/UNIT))
                    stages.extend(block)
                    high=max(block,key=lambda v:v['peak'])
                    per[g,i]=high['peak']
                    summary.append(dict(p=p,trial=trial,case=g,step=i+1,peak=high['peak'],phase=high['phase'],
                                        zero_stores=block[0]['stores'],first_stores=block[2]['stores'],
                                        final_stores=block[-1]['stores'],first_delta=block[2]['allocated']))
                paired.append(dict(p=p,trial=trial,case=g,first=per[g,0],second=per[g,1],
                                   third=per[g,2],saved=per[g,0]-median((per[g,1],per[g,2]))))
    for name,data in [('stages',stages),('summary',summary),('paired',paired)]:
        BASE['write'](dest/(name+'.csv'),data)

    drift=[]
    for p in 'hp':
        for trial in 'AB':
            for j in range(16):
                f=root/'data'/p/('28'+trial)/f'rank-{j:02}.jsonl'
                rows=list(map(json.loads,f.read_text().splitlines()))
                values=[x['allocated'] for r in rows for x in r['marks']]
                drift.append(dict(p=p,trial=trial,rank=j,minimum_mib=min(values)/UNIT,
                                  negative=sum(v<0 for v in values),samples=len(values)))
    BASE['write'](dest/'drift.csv',drift)


def main(dest):
    analyze(ROOT,dest,489)


if __name__=='__main__':
    main(ROOT/'reports')
