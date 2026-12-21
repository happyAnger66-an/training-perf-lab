"""Replay an independent set of 16-rank training runs."""
from pathlib import Path
from runpy import run_path
import sys

ROOT=Path(__file__).resolve().parents[1]
LIB=run_path(str(ROOT.parent/'02.400-ddp-row-redistribution/scripts/analyze.py'))


SIZES=(4352,4608,5120,6144,7168)
CASES={f'{n}_{mode}':(list(range(8)),[n],mode) for n in SIZES for mode in ('local','free','direct')}
CASES['even_oracle']=([],[4096],'oracle')


def layout(scheme,rank,i,cross):
    pairs,sizes,mode=scheme
    if mode!='free':
        return LIB['plan'](scheme,rank,i,cross)
    spec=LIB['plan']((pairs,sizes,'local'),rank,i,cross)
    spec[2]=0
    return spec


def main(dest):
    rows=LIB['replay'](ROOT,dest,405,CASES,steps=10,cross=True,layout=layout)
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
