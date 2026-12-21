"""Control the free-list before the measured forward, without retaining a buffer."""
from pathlib import Path
from runpy import run_path
import sys
import torch

LIB=run_path(str(Path(__file__).resolve().parents[2]/'02.389-ddp-weight-ledger/scripts/bench.py'))
CASES={f'{place}_{mode}':(place,'meter') for place in ['plain','head']
       for mode in ['current','clean','exact','larger']}


def prime(case,width):
    mode=case.split('_')[1]
    if mode=='current':
        return
    torch.cuda.empty_cache()
    if mode=='clean':
        return
    size=2*width**2
    if mode=='larger':
        size=((size>>20)+1)<<20
    cache=[torch.empty(size,dtype=torch.uint8,device='cuda') for _ in range(16)]
    del cache


if __name__=='__main__':
    LIB['run'](Path(sys.argv[1]),sys.argv[2],number=391,cases=CASES,policy=prime,width=1280)
