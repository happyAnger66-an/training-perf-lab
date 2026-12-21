"""A diagnostic cache eviction, never used in the timed training path."""
from pathlib import Path
from runpy import run_path

LIB=run_path(str(Path(__file__).resolve().parents[2]/'02.496-ddp-one-model/scripts/bench.py'))
CUTS=(1024,1536,2048,2304,2432,2496,2512,2516,2528,2560,2624,2816,3072)
CASES=[(c,s) for c in CUTS for s in 'NZ']


def release(rep,cut,policy):
    import torch
    torch.cuda.synchronize()
    torch.cuda.empty_cache()


if __name__=='__main__':
    LIB['run'](497,cases=CASES,repeats=2,init='prime',probe=release)
