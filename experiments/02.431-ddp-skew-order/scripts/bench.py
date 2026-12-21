"""Test schedule sensitivity at fixed input volume and fixed training rows."""
from pathlib import Path
from runpy import run_path
import sys

LIB=run_path(str(Path(__file__).resolve().parents[2]/'02.430-ddp-host-policy/scripts/bench.py'))
SIZES=(7168,4352,6656,4608,6912,4096,6144,4352,7168,4480,6400,4224)
CASES={f'{policy}_{mode}':(policy,mode) for policy in ('fixed','alternate','greedy')
       for mode in ('loader','pin','cap2','slot2')}


def direction(policy,pair,i):
    if policy=='fixed':
        return 0
    if policy=='alternate':
        return (pair+i)%2
    if policy!='greedy':
        raise ValueError(policy)
    gap=0
    for j in range(i+1):
        reverse=int(gap>0) if gap else pair%2
        excess=SIZES[(j+pair)%12]-4096
        gap+=(-1 if reverse else 1)*excess
    return reverse


def layout(scheme,rank,i,cross):
    policy,mode=scheme
    pair=rank%8
    n=SIZES[(i+pair)%12]
    a=4096*((rank//8)^direction(policy,pair,i))
    return [a,a+4096,0,n,rank^8,'direct']


if __name__=='__main__':
    LIB['run'](Path(sys.argv[1]),sys.argv[2],number=431,cases=CASES,layout=layout)
