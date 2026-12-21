"""Evaluate a frozen row-only prediction on per-rank allocator windows."""
import json
from pathlib import Path
from runpy import run_path
from statistics import mean
import sys

ROOT=Path(__file__).resolve().parents[1]
BASE=run_path(str(ROOT.parent/'02.316-multinode/scripts/analyze.py'))
forecast=run_path(str(ROOT/'scripts/predict.py'))['forecast']


def compare(folder,n,platforms,expected):
    details=[]
    for p in platforms:
        for t in 'AB':
            d=folder/'data'/p/('28'+t)
            BASE['verify_state'](d,p,2,8)
            for rank in range(16):
                for line in (d/f'rank-{rank:02}.jsonl').read_text().splitlines():
                    r=json.loads(line)
                    mode=r['case'].split('_')[1]
                    if not mode.startswith('cap'):
                        continue
                    k=int(mode[3:])
                    tr=r['trace']
                    if (not tr['reset'] or tr['cap']!=k or tr['joins']!=12-k or
                            len(r['schedule'])!=12 or r['rank']!=rank or r['trial']!=t):
                        raise ValueError('invalid credit record')
                    sizes=[s[3] if s[0]==0 else 8192-s[3] for s in r['schedule']]
                    adj,classes=forecast(sizes,k)
                    actual=tr['allocator']['active_bytes.peak']-tr['before']['active_bytes.current']
                    details.append(dict(stage=n,platform=p,trial=t,rank=rank,rep=r['rep'],
                                        case=r['case'],k=k,adj=adj,classes=classes,actual=actual,
                                        adj_err=actual-adj,err=actual-classes))
    keys={(r['platform'],r['trial'],r['rank'],r['rep'],r['case']) for r in details}
    if len(keys)!=len(details) or len(keys)!=expected:
        raise ValueError('missing or duplicate credit window')
    return details


def summarize(rows):
    result=[]
    for n,p,k in sorted({(r['stage'],r['platform'],r['k']) for r in rows}):
        group=[r for r in rows if (r['stage'],r['platform'],r['k'])==(n,p,k)]
        def errors(key):
            return [abs(r[key])/2**20 for r in group]
        result.append(dict(stage=n,platform=p,k=k,n=len(group),
                           adj_exact=errors('adj_err').count(0),exact=errors('err').count(0),
                           adj_mae=mean(errors('adj_err')),mae=mean(errors('err')),
                           max_err=max(errors('err')),exceeds=sum(r['err']>0 for r in group)))
    return result


def main(dest):
    dest.mkdir(exist_ok=True,parents=True)
    rows=compare(ROOT.parent/'02.434-ddp-host-credit-model',434,'hp',1344)
    rows+=compare(ROOT.parent/'02.435-ddp-pair-planning',435,'hp',1792)
    BASE['write'](dest/'summary.csv',summarize(rows))
    BASE['write'](dest/'paired.csv',rows)


if __name__=='__main__':
    main(Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/'reports')
