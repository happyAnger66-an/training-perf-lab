"""Replay whole-world correctness checks without a GPU."""
import json
import math
from pathlib import Path
from runpy import run_path
import sys

ROOT=Path(__file__).resolve().parents[1]
BASE=run_path(str(ROOT.parent/'02.316-multinode/scripts/analyze.py'))


def collect(pl,t,number,expected,fields):
    folder=ROOT/'data'/pl/f'28{t}'
    BASE['verify_state'](folder,pl,2,8)
    result={}
    for rank in range(16):
        rows=[json.loads(line) for line in (folder/f'rank-{rank:02}.jsonl').read_text().splitlines()]
        if len(rows)!=len(expected) or {tuple(r[k] for k in fields) for r in rows}!=expected:
            raise ValueError('schedule mismatch')
        for r in rows:
            key=tuple(r[k] for k in fields)
            if (r.pop('rank'),r['world'],r['trial'],r['seed'])!=(rank,16,t,number if t=='A' else number+1000):
                raise ValueError('run mismatch')
            n=r.pop('n')
            if n!=size(r['i'],rank) or r['count']!=sum(size(r['i'],j) for j in range(16)):
                raise ValueError('wrong count')
            if r!=result.setdefault(key,r):
                raise ValueError('rank disagreement')
    return result


CASES=['oracle','skip','zero','none']
STEPS=8


def size(i,r):
    if i in (2,5):
        return 0
    if (r+i)%4==0:
        return 0
    return 128+32*((r*7+i)%12)


def clock(i,case):
    return i+1 if case=='zero' else i+1-int(i>=2)-int(i>=5)


def main(dest):
    dest.mkdir(exist_ok=True,parents=True)
    rows=[]
    keys={(d,c,i) for d in [0.,.1] for c in CASES for i in range(STEPS)}
    for pl in 'hp':
        for t in 'AB':
            result=collect(pl,t,372,keys,['decay','case','i'])
            for (d,c,i),r in result.items():
                if (r['steps']!=clock(i,c) or len(r['rel'])!=3
                        or not all(0<=x<math.inf for x in r['rel']+[r['motion']])
                        or (c!='zero' and max(r['rel'])>=1e-5)
                        or ((r['count']==0 and c!='zero')!=(r['motion']==0))):
                    raise ValueError('state or step mismatch')
                rows.append(dict(platform=pl,trial=t,decay=d,case=c,i=i,count=r['count'],steps=r['steps'],
                                 motion=r['motion'],update_rel=r['rel'][0],m_rel=r['rel'][1],v_rel=r['rel'][2]))
    BASE['write'](dest/'summary.csv',rows)
    BASE['write'](dest/'paired.csv',[r for r in rows if r['i']==7 or (r['case']=='zero' and r['i'] in (2,5))])

if __name__=='__main__':
    main(Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/'reports')
