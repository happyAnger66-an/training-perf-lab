"""Compare the predictions from 83b5337 to independent shapes."""
from pathlib import Path
from runpy import run_path
from statistics import mean
import csv
import sys

ROOT=Path(__file__).resolve().parents[1]
LIB=run_path(str(ROOT.parent/'02.380-ddp-loss-paths/scripts/analyze.py'))
predict=run_path(str(ROOT/'scripts/predict.py'))['predict']
SHAPES=[(385,5120,1024,'rows'),(386,6144,1536,'width')]
CASES={f'{place}_{path}':(place,path) for place in ['plain','head','tail','all']
       for path in ['square','manual','mse']}


def main(dest):
    dest.mkdir(exist_ok=True,parents=True)
    summary=[]
    pairs=[]
    for num,n,w,suffix in SHAPES:
        root=ROOT.parent/f'02.{num}-ddp-holdout-{suffix}'
        batch=[]
        for pl in 'hp':
            for t in 'AB':
                for r in LIB['process'](root,pl,t,num,CASES,1,5,True,n,w):
                    place,path=CASES[r['case']]
                    pred=predict(place,path,n,w)
                    linear=predict(place,path,7168,1024)['peak']*n*w/(7168*1024)
                    row=dict(platform=pl,trial=t,n=n,width=w,case=r['case'],observed=r['peak'],
                             estimate=pred['peak'],linear=linear,linear_err=linear-r['peak'],
                             **{k+'_err':v-r[k] for k,v in pred.items()})
                    batch.append(row)
        pairs.extend(batch)
        def mae(k):
            return mean(abs(r[k+'_err']) for r in batch)
        metrics={k:mae(k) for k in ('forward','loss','block4','peak','linear')}
        summary.append(dict(n=n,width=w,points=len(batch),**metrics,
                            max_abs=max(abs(r['peak_err']) for r in batch),
                            pass_all=int(mae('peak')<=8 and max(mae(k) for k in ('forward','loss','block4'))<=12)))
    LIB['BASE']['write'](dest/'summary.csv',summary)
    LIB['BASE']['write'](dest/'paired.csv',pairs)

if __name__=='__main__':
    main(Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/'reports')
