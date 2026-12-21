"""Replay identical rows under contiguous, random and grouped packing."""
from pathlib import Path
from runpy import run_path
import sys
import json
from statistics import median

ROOT=Path(__file__).resolve().parents[1]
R=run_path(str(ROOT.parent/'02.422-ddp-pinned-ring/scripts/analyze.py'))
LIB=R['LIB']
CASES={f'heavy_{mode}':('heavy','direct') for mode in
       ('loader','pin','slot2','identity','random','temporary','blocked')}


def underlying(mode):
    return mode if mode in ('loader','pin') else 'slot2'


def stats(r):
    mode=underlying(r['case'].split('_')[1])
    return R['stats'](dict(r,case='heavy_'+mode))


def main(dest):
    rows=LIB['replay'](dest,ROOT,425,CASES,stats)
    pairs=[]
    for p in 'hp':
        for t in 'AB':
            wall={}
            for path in (ROOT/'data'/p/('28'+t)).glob('rank-*.jsonl'):
                for r in map(json.loads,path.read_text().splitlines()):
                    key=(r['case'],r['rep'])
                    wall[key]=max(wall.get(key,0),r['total'])
            for name in CASES:
                speed=[wall['heavy_temporary',i]/wall[name,i] for i in range(7)]
                pairs.append(dict(platform=p,trial=t,case=name,vs_temp=median(speed),
                                  wins=sum(v>1 for v in speed)))
    LIB['BASE']['write'](dest/'vs_temp.csv',pairs)
    return rows


if __name__=='__main__':
    main(Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/'reports')
