"""Test schedule sensitivity at fixed input volume and fixed training rows."""
from pathlib import Path
from runpy import run_path
import sys

LIB=run_path(str(Path(__file__).resolve().parents[2]/'02.442-ddp-host-ends/scripts/bench.py'))
SIZES=(6145,6913,4168,5119,6143,7160,5121,5889,7041,4863,6657,5633)
def layout(scheme,rank,i,cross):
    n=SIZES[(rank%8+i)%12]
    side=(rank//8)^((rank+i)%2 if scheme[0]=='alternate' else 0)
    a=side*4096
    return [a,a+4096,0,n,rank^8,'direct']


if __name__=='__main__':
    LIB['run'](443,layout)
