"""Evaluate three fixed hypotheses on seven non-anchor DDP combinations."""
import csv
from pathlib import Path
from runpy import run_path
from statistics import mean
import sys

ROOT=Path(__file__).resolve().parents[1]
BASE=run_path(str(ROOT.parent/'02.316-multinode/scripts/analyze.py'))
MODES=run_path(str(ROOT.parent/'02.452-host-affinity/scripts/analyze.py'))['MODES']


def predict(anchor,ref,candidate):
    return dict(flat=anchor,serial=anchor+candidate-ref,overlap=max(anchor,candidate))


def load(n,key,p,t,prefix):
    with next(ROOT.parent.glob(f'02.{n}-*/reports/summary.csv')).open() as f:
        rows=[r for r in csv.DictReader(f) if r['platform']==p and r['trial']==t and r['case'].startswith(prefix)]
    result={r['case'][len(prefix):]:float(r[key]) for r in rows}
    if len(rows)!=8 or set(result)!=set(MODES) or min(result.values())<=0:
        raise ValueError('incomplete placement matrix')
    return result


def main(dest):
    dest.mkdir(exist_ok=True,parents=True)
    raw=[]
    summary=[]
    for p in 'hp':
        for t in 'AB':
            big=load(452,'stage',p,t,'c')
            small=load(453,'stage',p,t,'c')
            train=load(455,'step_us',p,t,'fixed_x')
            cpu={m:(small[m]*5+big[m]*2)/7 for m in MODES}
            for m in MODES[1:]:
                for k,v in predict(train['000'],cpu['000'],cpu[m]).items():
                    error=abs(v-train[m])
                    raw.append(dict(platform=p,trial=t,case='x'+m,model=k,anchor=train['000'],
                                    cpu=cpu[m],pred=v,observed=train[m],error=error,ape=100*error/train[m]))
            for k in ('flat','serial','overlap'):
                a=[r for r in raw if (r['platform'],r['trial'],r['model'])==(p,t,k)]
                summary.append(dict(platform=p,trial=t,model=k,n=len(a),mae=mean(r['error'] for r in a),
                                    mape=mean(r['ape'] for r in a),max_ape=max(r['ape'] for r in a)))
    BASE['write'](dest/'summary.csv',summary)
    BASE['write'](dest/'paired.csv',raw)


if __name__=='__main__':
    main(Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/'reports')
