"""Ablate the number of ranks performing real per-step CPU copies."""
from pathlib import Path
from runpy import run_path
import sys
import torch.distributed as dist

R=run_path(str(Path(__file__).resolve().parents[2]/'02.422-ddp-pinned-ring/scripts/bench.py'))
LIB=R['LIB']
CASES={f'heavy_{mode}':('heavy','direct') for mode in
       ('loader','pin','cached','light','one','two','four','six','heavy','both')}


def copies(mode,rank):
    if mode=='both':
        return True
    if mode=='light':
        return rank>=8
    return rank<{'one':1,'two':2,'four':4,'six':6,'heavy':8}.get(mode,0)


class Subset(R['Ring']):
    def __init__(self,shards,mode,state):
        selected=copies(mode,dist.get_rank())
        if mode not in ('pin','loader') and not selected:
            cache=state.setdefault('cache',{})
            locked=[]
            for pair in shards:
                key=tuple((x.data_ptr(),x.numel()) for x in pair)
                if key not in cache:
                    if state.get('ready'):
                        raise ValueError('unexpected cold shard')
                    cache[key]=tuple(x.pin_memory() for x in pair)
                locked.append(cache[key])
            shards=locked
            mode='loader'
            if len(cache)!=4:
                raise ValueError('expected four rotating samples')
            state['ready']=True
        super().__init__(shards,'slot2' if selected else mode,state)


if __name__=='__main__':
    LIB['run'](Path(sys.argv[1]),sys.argv[2],number=424,cases=CASES,source=Subset,setup=R['setup'])
