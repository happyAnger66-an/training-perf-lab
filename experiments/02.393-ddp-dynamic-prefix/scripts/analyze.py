"""Replay an independent set of 16-rank training runs."""
from pathlib import Path
from runpy import run_path
import sys

ROOT=Path(__file__).resolve().parents[1]
LIB=run_path(str(ROOT.parent/'02.392-ddp-prefix-budget/scripts/analyze.py'))


SEQUENCES={'ordered':[4096,5120,6144,7168,7680],'mixed':[7168,4096,7680,5120,6144]}
CASES={f'{name}_{k}':(sizes,k) for name,sizes in SEQUENCES.items() for k in (0,8,12,16,'local','uniform')}


def main(dest):
    rows=LIB['replay'](ROOT,dest,393,CASES,15,7,ref=lambda c:c.split('_')[0]+'_12')
    LIB['BASE']['write'](dest/'paired.csv',[r for r in rows if r['case'].endswith(('local','uniform','12'))])

if __name__=='__main__':
    main(Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/'reports')
