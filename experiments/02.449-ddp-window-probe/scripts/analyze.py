"""Test schedule sensitivity at fixed input volume and fixed training rows."""
from pathlib import Path
from runpy import run_path
import sys

ROOT=Path(__file__).resolve().parents[1]
LIB=run_path(str(ROOT.parent/'02.442-ddp-host-ends/scripts/analyze.py'))
CYCLES={
    'fixed':(6049,6312,6892,6734,6626,6779,4976,4863,4668,5878,6604,4910),
    'ordered':(4668,4863,4976,4910,6049,5878,6604,6312,6626,6734,6892,6779),
    'plan':(6049,6312,6892,6734,6626,6779,6604,5878,4976,4863,4668,4910),
}

MODES=('loader','pin','keep1','cap2','parity','packed')
CASES={f'{p}_{m}':(p,m) for p in CYCLES for m in MODES}


def layout(scheme,rank,i,cross):
    n=CYCLES[scheme[0]][(rank%8+i)%12]
    side=(rank//8)^((rank+i)%2)
    a=side*4096
    return [a,a+4096,0,n,rank^8,'direct']


def main(dest):
    rows=LIB['analyze'](dest,ROOT,449,layout,CASES)
    LIB['paired'](dest,[('fixed_'+m,'plan_'+m) for m in MODES],root=ROOT)
    import json
    result=[]
    for p in 'hp':
        for t in 'AB':
            for path in sorted((ROOT/'data'/p/('28'+t)).glob('rank-*.jsonl')):
                rs=list(map(json.loads,path.read_text().splitlines()))
                pairs=[tuple((r['trace'][k]['active_bytes.current']-r['pinned'])/2**20
                             for k in ['original','before']) for r in rs]
                if min(min(pair) for pair in pairs)<0:
                    raise ValueError('lost pinned reference')
                result.append(dict(platform=p,trial=t,rank=rs[0]['rank'],first=rs[0]['case'],
                                   original=pairs[0][0],after=pairs[0][1],
                                   later_pre=max(a for a,b in pairs[1:]),later_post=max(b for a,b in pairs[1:])))
    LIB['LIB']['BASE']['write'](dest/'probe.csv',result)
    return rows


if __name__=='__main__':
    main(Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/'reports')
