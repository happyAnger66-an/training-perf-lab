"""Independently initialize both ordinary sources and pinned targets by CPU group."""
from pathlib import Path
from runpy import run_path
from itertools import product
import os
import sys

LIB=run_path(str(Path(__file__).resolve().parents[2]/'02.454-ddp-copy-affinity/scripts/bench.py'))
MODES=['loader','pin','keep1','cap2']+['x'+''.join(b) for b in product('01',repeat=3)]
CASES={'fixed_'+m:('fixed',m) for m in MODES}


class Source(LIB['Source']):
    def __init__(self,shards,mode,state):
        self.origin=None
        if mode.startswith('x'):
            if 'ordinary' not in state:
                allowed=os.sched_getaffinity(0)
                state['ordinary']={}
                try:
                    for side in ([0,1] if sys.argv[2]=='A' else [1,0]):
                        LIB['AFF']['bind'](state['cpus'][side])
                        state['ordinary'][side]=[tuple(t.clone() for t in pair) for pair in shards[:4]]
                finally:
                    os.sched_setaffinity(0,allowed)
            self.origin=int(mode[1])
            shards=state['ordinary'][self.origin]*3
            mode='p'+mode[-2:]
        super().__init__(shards,mode,state)

    def finish(self):
        return dict(super().finish(),origin=self.origin)


if __name__=='__main__':
    LIB['BASE']['run'](Path(sys.argv[1]),sys.argv[2],number=455,cases=CASES,layout=LIB['LIB']['layout'],
                       source=Source,setup=LIB['setup'])
