"""Validate all probe permutations, pinned counters and destination checks."""
import json
from pathlib import Path
from runpy import run_path
from statistics import median
import sys

ROOT=Path(__file__).resolve().parents[1]
LIB=run_path(str(ROOT.parent/'02.316-multinode/scripts/analyze.py'))
CASES=('unused','early','late','blocking')
PROBES=('stats','pageable','tiny','same')
M=2**20


def validate(r):
    if r['checked']!=(r['mode']!='unused') or r['ns']<=0:
        raise ValueError('missing verification')
    for k in ('before','live','released','synced','final'):
        a,b=r[k]
        if not 0<=a<=b:
            raise ValueError('invalid allocator values')
    if r['live'][0]-r['before'][0]!=16*M:
        raise ValueError('unaccounted source')


def main(dest):
    dest.mkdir(exist_ok=True,parents=True)
    data=[]
    summary=[]
    for p in 'hp':
        for t in 'AB':
            folder=ROOT/'data'/p/('28'+t)
            LIB['verify_state'](folder,p,2,8)
            for rank in range(16):
                rs=list(map(json.loads,(folder/f'rank-{rank:02}.jsonl').read_text().splitlines()))
                if len(rs)!=112 or {(r['mode'],r['probe'],r['rep']) for r in rs}!={
                        (m,q,j) for m in CASES for q in PROBES for j in range(7)}:
                    raise ValueError('incomplete cases')
                for i,r in enumerate(rs):
                    if (r['world'],r['rank'],r['trial'],r['rep'],r['pos'])!=(16,rank,t,i//16,i%16):
                        raise ValueError('incorrect rank or order')
                    validate(r)
                    data.append(dict(platform=p,trial=t,rank=rank,rep=r['rep'],mode=r['mode'],probe=r['probe'],
                                     before=r['before'][0]/M,release=(r['released'][0]-r['before'][0])/M,
                                     sync=(r['synced'][0]-r['before'][0])/M,
                                     final=(r['final'][0]-r['before'][0])/M,allocated=r['final'][1]/M,us=r['ns']/1000))
        for m in CASES:
            for q in PROBES:
                a=[x for x in data if (x['platform'],x['mode'],x['probe'])==(p,m,q)]
                summary.append(dict(platform=p,mode=m,probe=q,n=len(a),
                                    release16=sum(x['release']==16 for x in a),sync16=sum(x['sync']==16 for x in a),
                                    final16=sum(x['final']==16 for x in a),final0=sum(x['final']==0 for x in a),
                                    probe_us=median(x['us'] for x in a),allocated=median(x['allocated'] for x in a)))
    LIB['write'](dest/'summary.csv',summary)
    LIB['write'](dest/'paired.csv',data)


if __name__=='__main__':
    main(Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/'reports')
