"""Run real DDP with the 02.400 row exchange."""
from pathlib import Path
from runpy import run_path
import sys

LIB=run_path(str(Path(__file__).resolve().parents[2]/'02.400-ddp-row-redistribution/scripts/bench.py'))
SENDERS={'f8':8,'f6':6,'f4':4,'alt':4,'f2':2,'f0':0}
CASES={f'{name}_{mode}':(name,[7168],mode) for name in SENDERS for mode in ('local','direct')}
CASES['even_oracle']=('even',[4096],'oracle')


def layout(scheme,rank,i,cross):
    name,sizes,mode=scheme
    if name=='even':
        return LIB['plan'](([],sizes,mode),rank,i,cross)
    pair=rank%8
    flip=pair%2 if name=='alt' else pair>=SENDERS[name]
    spec=LIB['plan']((range(8),sizes,mode),rank^(8 if flip else 0),i,cross)
    spec[4]=rank^8
    return spec


if __name__=='__main__':
    LIB['run'](Path(sys.argv[1]),sys.argv[2],number=404,cases=CASES,cross=True,layout=layout)
