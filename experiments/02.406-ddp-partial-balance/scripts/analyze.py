"""Replay an independent set of 16-rank training runs."""
from pathlib import Path
from runpy import run_path
import sys

ROOT=Path(__file__).resolve().parents[1]
LIB=run_path(str(ROOT.parent/'02.400-ddp-row-redistribution/scripts/analyze.py'))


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


def main(dest):
    rows=LIB['replay'](ROOT,dest,406,CASES,steps=12,cross=True,layout=layout)
    filtered=[]
    for r in rows:
        if r['case'].endswith('_oracle'):
            continue
        speed=1/r['vs_direct']
        filtered.append(dict(platform=r['platform'],trial=r['trial'],case=r['case'],peak=r['peak'],
                             fits=r['fits'],total_MiB=r['total_MiB'],prefix=r['prefix'],
                             direct_over_case=speed,case_over_local=r['speed']))
    LIB['BASE']['write'](dest/'relative.csv',filtered)

if __name__=='__main__':
    main(Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/'reports')
