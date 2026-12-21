"""Test schedule sensitivity at fixed input volume and fixed training rows."""
from pathlib import Path
from runpy import run_path
import sys

LIB=run_path(str(Path(__file__).resolve().parents[2]/'02.430-ddp-host-policy/scripts/bench.py'))
PERIOD={'fixed':6,'three':3,'two':2,'alternate':1}
CASES={f'{policy}_{mode}':(policy,mode) for policy in PERIOD
       for mode in ('loader','pin','slot2')}


def layout(scheme,rank,i,cross):
    policy,mode=scheme
    reverse=(rank%8+i//PERIOD[policy])%2
    a=4096*((rank//8)^reverse)
    return [a,a+4096,0,7168,rank^8,'direct']


if __name__=='__main__':
    LIB['run'](Path(sys.argv[1]),sys.argv[2],number=432,cases=CASES,layout=layout)
