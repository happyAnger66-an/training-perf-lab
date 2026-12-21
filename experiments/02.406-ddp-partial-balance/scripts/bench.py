"""Run real DDP with the 02.400 row exchange."""
from pathlib import Path
from runpy import run_path
import sys

LIB=run_path(str(Path(__file__).resolve().parents[2]/'02.400-ddp-row-redistribution/scripts/bench.py'))
SIZES=(4608,6144,7168)
CASES={f'{n}_{mode}':(list(range(8)),[n],mode) for n in SIZES
       for mode in ('local','direct','to4352','to5376') if mode!='to5376' or n>5376}
CASES['even_oracle']=([],[4096],'oracle')


def layout(scheme,rank,i,cross):
    pairs,sizes,mode=scheme
    if not mode.startswith('to'):
        return LIB['plan'](scheme,rank,i,cross)
    cut=int(mode[2:])
    a,b=(0,cut) if rank<8 else (cut,8192)
    return [a,b,LIB['P']['choose'](b-a),sizes[0],rank^8,mode]


def prepare(xs,ys,i,spec):
    a,b,k,n,peer,mode=spec
    if not mode.startswith('to'):
        return LIB['prepare'](xs,ys,i,spec)
    cut=int(mode[2:])
    count=n-cut
    x,y=xs[i%4],ys[i%4]
    if a==0:
        work=[LIB['dist'].isend(z[cut:n],dst=peer) for z in (x,y)]
        bx,by=x[:cut].clone(),y[:cut].clone()
    else:
        bx=x.new_empty((b-a,x.shape[1]))
        by=y.new_empty((b-a,y.shape[1]))
        work=[LIB['dist'].irecv(z[:count],src=peer) for z in (bx,by)]
        bx[count:].copy_(x[n:])
        by[count:].copy_(y[n:])
    for op in work:
        op.wait()
    return bx,by


if __name__=='__main__':
    LIB['run'](Path(sys.argv[1]),sys.argv[2],number=406,cases=CASES,cross=True,layout=layout,prepare_fn=prepare)
