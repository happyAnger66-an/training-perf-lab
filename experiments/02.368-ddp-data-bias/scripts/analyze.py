"""Evaluate equal-row semantics separately from empirical drift."""
from pathlib import Path
from runpy import run_path
import sys
import csv

ROOT=Path(__file__).resolve().parents[1]
CORE=run_path(str(ROOT.parent/'02.364-ddp-unequal-accum/scripts/analyze.py'))
STEPS=16
REPEATS=7
CASES={'full':('balanced','full','global')}
for layout in ['fixed','swap','mixed']:
    for norm in ['global','local','micro']:
        CASES[layout+'_'+norm]=(layout,'last',norm)


def split(layout,j):
    return {'balanced':[2048,2048],'fixed':[3584,3584],
            'swap':[3584,512],'mixed':[3584,2048]}[layout][j]


def main(dest):
    rows=CORE['replay'](ROOT,dest,365,CASES,split)
    with (ROOT.parent/'02.365-ddp-denominators/reports/summary.csv').open() as f:
        prior={(r['platform'],r['trial'],r['case']):r for r in csv.DictReader(f)}
    for row in rows:
        ref=prior[row['platform'],row['trial'],row['case']]
        row['prior_rel']=ref['max_rel']
        row['change_pp']=100*(float(row['max_rel'])-float(row['prior_rel']))
    keys=['platform','trial','case','weight_min','weight_max','equal','prior_rel','max_rel','change_pp','valid']
    CORE['BASE']['write'](dest/'paired.csv',[{k:r[k] for k in keys} for r in rows if r['case']!='full'])


if __name__=='__main__':
    main(Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/'reports')
