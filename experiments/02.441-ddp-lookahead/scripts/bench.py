"""Test schedule sensitivity at fixed input volume and fixed training rows."""
from pathlib import Path
from runpy import run_path
import sys

LIB=run_path(str(Path(__file__).resolve().parents[2]/'02.430-ddp-host-policy/scripts/bench.py'))
SIZES=(6145,6913,4168,5119,6143,7160,5121,5889,7041,4863,6657,5633)
CASES={f'{policy}_{mode}':(policy,mode) for policy in ('fixed','alternate')
       for mode in ('loader','pin','keep1','cap6','two','three','five')}


def layout(scheme,rank,i,cross):
    n=SIZES[(rank%8+i)%12]
    side=(rank//8)^((rank+i)%2 if scheme[0]=='alternate' else 0)
    a=side*4096
    return [a,a+4096,0,n,rank^8,'direct']


DEPTH={'cap6':1,'two':2,'three':3,'five':5}


class Lookahead(LIB['Combined']):
    def __init__(self,shards,mode,state):
        super().__init__(shards,'cap6' if mode in DEPTH else mode,state)
        if mode in DEPTH:
            self.depth=DEPTH[mode]

    def finish(self):
        return dict(super().finish(),depth=self.depth)


if __name__=='__main__':
    LIB['run'](Path(sys.argv[1]),sys.argv[2],number=441,source=Lookahead,cases=CASES,layout=layout,setup=LIB['C']['setup'])
