"""Replay DDP bucket experiment 483."""
from pathlib import Path
from runpy import run_path

ROOT=Path(__file__).resolve().parents[1]
LIB=run_path(str(ROOT.parent/'02.478-ddp-bucket-rows/scripts/analyze.py'))

ORDERS=('123','132','213','231','312','321')
GROUPS={'b25':25,**{f'b{v}_{seq}':v for v in (48,64) for seq in ORDERS}}
PAIRS=[(f'b{v}_{a}',f'b{v}_{b}') for v in (48,64)
       for a,b in [('231','213'),('132','123'),('321','312'),
                   ('231','321'),('132','312'),('123','213')]]
PAIRS.extend(('b64_'+s,'b48_'+s) for s in ORDERS)


def check(r):
    seq='123' if r['case']=='b25' else r['case'].split('_')[1]
    parts=[[0,1024],[1024,3072],[3072,8192]]
    if r['spans']!=[parts[int(v)-1] for v in seq]:
        raise ValueError('incorrect order')


def main(dest):
    LIB['analyze'](ROOT,dest,483,groups=GROUPS,rows=(8192,),pairs=PAIRS,check=check)


if __name__=='__main__':
    main(ROOT/'reports')
