"""Replay idle-gated 2x8 BF16 runs against the original 02.316 samples."""
import csv
import json
from pathlib import Path
from runpy import run_path
from statistics import median

ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT.parent/'02.316-multinode'
LIB=run_path(str(BASE/'scripts/analyze.py'))
LABELS=('idle1','idle2','before','after')


def idle(rows,platform):
    models={'h':('NVIDIA L20X','NVIDIA H200','NVIDIA H200 NVL'),'p':('ZW-M890P',)}[platform]
    if len(rows)!=8 or any(len(r)!=4 or int(r[0])!=i or r[1] not in models
                           or not 0<=float(r[2])<=128 or float(r[3])!=0
                           for i,r in enumerate(rows)):
        raise ValueError('busy or unexpected accelerator')
    return max(float(r[2]) for r in rows)


def read(folder,p,t,new):
    records=list(LIB['process'](folder,p,2,8,t))
    checks=[]
    for j in (0,1):
        if new:
            with (folder/f'process-count-{j}.csv').open() as f:
                if list(csv.reader(f))!=[[label,'0'] for label in LABELS]:
                    raise ValueError('incomplete idle check')
        for label in (LABELS if new else LABELS[2:]):
            with (folder/f'{label}-{j}.csv').open() as f:
                rows=list(csv.reader(f,skipinitialspace=True))
            peak=idle(rows,p)
            checks.append(dict(source='repeat' if new else 'original',platform=p,trial=t,
                               node=j,phase=label,cards=len(rows),max_util_pct=0,
                               max_used_mib=peak,apps=0 if new else 'gate_only'))
    order=[(op,m) for op in ('all_reduce','all_gather','all_to_all','reduce_scatter')
           for m in LIB['SIZES']]
    for rank in range(16):
        rows=map(json.loads,(folder/f'rank-{rank:02}.jsonl').read_text().splitlines())
        if [(r['case'],r['mib']) for r in rows]!=(order if t=='A' else order[::-1]):
            raise ValueError('wrong case order')
    return records,checks


def throughput(a,b):
    return a['MiB']*2**20/median([a['us'],b['us']])/1000


def main(dest):
    result,checks,raw=[],[],[]
    for p in 'hp':
        current=ROOT/'data'/p
        index={}
        for new,root in [(False,BASE/'data'/p),(True,current)]:
            if new and not current.exists():
                continue
            for t in 'AB':
                folder=root/('28'+t)
                records,status=read(folder,p,t,new)
                checks.extend(status)
                if new:
                    for r in (0,8):
                        filename=f'sdk-{r}.txt'
                        if (folder/filename).read_bytes()!=(BASE/'data'/p/('28'+t)/filename).read_bytes():
                            raise ValueError('software stack changed')
                for r in records:
                    index[new,t,r['op'],r['MiB']]=r
                    raw.append(dict(source='repeat' if new else 'original',**r))
        for op in LIB['OPS']:
            for m in LIB['SIZES']:
                old=throughput(*(index[False,t,op,m] for t in 'AB'))
                row=dict(platform=p,op=op,MiB=m,original_GBs=old,repeat_GBs='',change_pct='',
                         A_GBs='',B_GBs='',spread_pct='',max_p90_us='',worst_us='')
                if current.exists():
                    a,b=(index[True,t,op,m] for t in 'AB')
                    now=throughput(a,b)
                    row.update(repeat_GBs=now,change_pct=100*(now/old-1),A_GBs=a['alg_GBs'],
                               B_GBs=b['alg_GBs'],spread_pct=200*abs(a['us']-b['us'])/(a['us']+b['us']),
                               max_p90_us=max(a['p90'],b['p90']),worst_us=max(a['worst'],b['worst']))
                result.append(row)
    if not any(x['source']=='repeat' for x in raw):
        raise ValueError('no new observations')
    merged=[]
    for row in result:
        p,m,op=row['platform'],row['MiB'],row['op']
        if row['repeat_GBs']=='':
            continue
        if (ROOT/'confirm/data'/p).exists() and not any(
                r['source']=='confirm' and r['platform']==p for r in raw):
            for t in 'BA':
                folder=ROOT/'confirm/data'/p/('28'+t)
                records,status=read(folder,p,t,True)
                for j in (0,8):
                    name=f'sdk-{j}.txt'
                    if (folder/name).read_bytes()!=(BASE/'data'/p/('28'+t)/name).read_bytes():
                        raise ValueError('software stack changed')
                checks.extend(dict(r,source='confirm') for r in status)
                raw.extend(dict(r,source='confirm') for r in records)
        sample=[r for r in raw if r['platform']==p and r['op']==op and r['MiB']==m
                and r['source']!='original']
        typical=m*2**20/median(r['us'] for r in sample)/1000
        merged.append(dict(platform=p,op=op,MiB=m,original=row['original_GBs'],
                           repeats=len(sample),repeat=typical,change_pct=100*(typical/row['original_GBs']-1),
                           slowest=min(r['alg_GBs'] for r in sample),fastest=max(r['alg_GBs'] for r in sample),
                           max_p90_us=max(r['p90'] for r in sample)))
    dest.mkdir(exist_ok=True,parents=True)
    LIB['write'](dest/'all_runs.csv',merged)
    LIB['write'](dest/'all_large.csv',[r for r in merged if r['MiB']==256])
    for name,rows in [('summary',result),('large',[r for r in result if r['MiB']==256]),
                      ('windows',raw),('idle',checks)]:
        LIB['write'](dest/(name+'.csv'),rows)


if __name__=='__main__':
    main(ROOT/'reports')
