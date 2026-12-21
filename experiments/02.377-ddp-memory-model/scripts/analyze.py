"""Evaluate the frozen prediction on 02.376 and its forward-only ablation."""
from pathlib import Path
from runpy import run_path
from statistics import mean
import sys

ROOT=Path(__file__).resolve().parents[1]
PREV=run_path(str(ROOT.parent/'02.376-ddp-checkpoint-placement/scripts/analyze.py'))
predict=run_path(str(ROOT/'scripts/predict.py'))['predict']


def main(dest):
    dest.mkdir(exist_ok=True,parents=True)
    rows=[]
    summary=[]
    for pl in 'hp':
        for t in 'AB':
            samples=PREV['process'](PREV['ROOT'],pl,t,376,PREV['CASES'],PREV['split'])
            obs={r['case']:r['inc_MiB'] for r in samples if r['valid']}
            group=[]
            for n in (4,8,12):
                if not obs[f'fixed_head{n}']<obs[f'fixed_tail{n}']:
                    raise ValueError('placement direction changed')
                for where in ('head','tail'):
                    actual=obs[f'fixed_{where}{n}']
                    f,b,m=predict(where,n)
                    group.append(dict(platform=pl,trial=t,side=where,layers=n,observed=actual,
                                      forward=f,backward=b,predicted=m,err=m-actual,single_err=f-actual))
            rows.extend(group)
            mae=mean(abs(r['err']) for r in group)
            summary.append(dict(platform=pl,trial=t,mae=mae,forward_mae=mean(abs(r['single_err']) for r in group),
                                max_abs=max(abs(r['err']) for r in group),within_target=int(mae<=16)))
    PREV['BASE']['write'](dest/'paired.csv',rows)
    PREV['BASE']['write'](dest/'summary.csv',summary)

if __name__=='__main__':
    main(Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/'reports')
