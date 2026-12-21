"""Check host-buffer reuse and the 16-rank timing contract."""
from pathlib import Path
from runpy import run_path
import sys

ROOT=Path(__file__).resolve().parents[1]
LIB=run_path(str(ROOT.parent/'02.421-ddp-pin-lifetime/scripts/analyze.py'))
CASES={f'{pattern}_{mode}':(pattern,'direct') for pattern in ('heavy','mixed')
       for mode in ('loader','pin','keep1','slot1','slot2','slot3','slot4')}


def validate(tr,mode,rank):
    count=int(mode[-1]) if mode.startswith('slot') else 0
    capacity=7168 if rank<8 else 4096
    size=count*capacity*6144
    if ((tr['slots'],tr['submitted'],tr['joins'],tr['buffer_bytes'])!=
            (count,12 if count else 0,12-count if count else 0,size)
            or not 0<=tr['join_ns']<float('inf')):
        raise ValueError('invalid slot capacity or reuse count')
    return size


def stats(r):
    tr=r['trace']
    mode=r['case'].split('_')[1]
    validate(tr,mode,r['rank'])
    return dict(LIB['stats'](r),joined_us=tr['join_ns']/12000,
                left_node_MiB=tr['slots']*8*42,right_node_MiB=tr['slots']*8*24)


def main(dest):
    return LIB['replay'](dest,ROOT,422,CASES,stats)


if __name__=='__main__':
    main(Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/'reports')
