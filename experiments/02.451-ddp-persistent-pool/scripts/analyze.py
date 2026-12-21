"""Compare one host pool across windows with equivalent fresh allocations."""
from pathlib import Path
from runpy import run_path
import sys


ROOT=Path(__file__).resolve().parents[1]
LIB=run_path(str(ROOT.parent/'02.442-ddp-host-ends/scripts/analyze.py'))
MODES=('loader','pin','keep1','cap2','ends','persist')
CASES={f'{d}_{m}':(d,m) for d in ('fixed','rotate') for m in MODES}


def layout(scheme,rank,i,cross):
    side=(rank//8)^((rank+i)%2)
    if scheme[0]=='rotate':
        side^=rank%2
    a=4096*side
    return [a,a+4096,0,7168,rank^8,'direct']


def metrics(r):
    t=r['trace']
    resident=r['case'].endswith('_persist')
    if t['resident']!=resident or t['before']['active_bytes.current']<240*2**20:
        raise ValueError('missing persistent pool')
    if resident:
        if t['capacity']!=[8192] or t['buffer_bytes']!=48*2**20:
            raise ValueError('invalid capacity')
        if (t['joins'],t['slots'],t['submitted'],t['cap'],t['reset'])!=(10,2,12,0,True):
            raise ValueError('invalid reuse')
        b=t['before']['active_bytes.current']
        return dict(LIB['LIB']['R']['LIB']['stats'](r),joined_us=t['join_ns']/12000,
                    extra=(t['allocator']['active_bytes.peak']-b)/2**20,logical=48.,baseline=b/2**20)
    return LIB['metrics'](r)


def main(dest):
    rows=LIB['LIB']['replay'](dest,ROOT,451,CASES,metrics,layout)
    LIB['paired'](dest,[(d+'_ends',d+'_persist') for d in ('fixed','rotate')],root=ROOT)
    return rows


if __name__=='__main__':
    main(Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/'reports')
