"""Replay an independent set of 16-rank training runs."""
from pathlib import Path
from runpy import run_path
import sys

ROOT=Path(__file__).resolve().parents[1]
LIB=run_path(str(ROOT.parent/'02.400-ddp-row-redistribution/scripts/analyze.py'))


from statistics import median
import json
SENDERS={'f8':8,'f6':6,'f4':4,'alt':4,'f2':2,'f0':0}
CASES={f'{name}_{mode}':(name,[7168],mode) for name in SENDERS for mode in ('local','direct')}
CASES['even_oracle']=('even',[4096],'oracle')


def layout(scheme,rank,i,cross):
    name,sizes,mode=scheme
    if name=='even':
        return LIB['plan'](([],sizes,mode),rank,i,cross)
    pair=rank%8
    flip=pair%2 if name=='alt' else pair>=SENDERS[name]
    spec=LIB['plan']((range(8),sizes,mode),rank^(8 if flip else 0),i,cross)
    spec[4]=rank^8
    return spec


def main(dest):
    LIB['replay'](ROOT,dest,404,CASES,cross=True,layout=layout)
    rows=[]
    for pl in 'hp':
        for t in 'AB':
            data={}
            for f in (ROOT/'data'/pl/f'28{t}').glob('rank-*.jsonl'):
                for line in f.read_text().splitlines():
                    r=json.loads(line)
                    key=r['case'],r['rep']
                    data[key]=max(data.get(key,0),r['total'])
            for c,n in SENDERS.items():
                ratio=[data['f8_direct',i]/data[c+'_direct',i] for i in range(7)]
                rows.append(dict(platform=pl,trial=t,case=c,forward_MiB=18*n,
                                 reverse_MiB=18*(8-n),vs_f8=median(ratio),wins=sum(x>1 for x in ratio)))
    LIB['BASE']['write'](dest/'direction.csv',rows)

if __name__=='__main__':
    main(Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/'reports')
