"""Validate per-rank observations, replay legacy accelerator files separately."""
import argparse
from pathlib import Path
from runpy import run_path
from statistics import median
import math
import json

ROOT=Path(__file__).resolve().parents[1]
LIB=run_path(str(ROOT.parent/'02.316-multinode/scripts/analyze.py'))
MODES=['native','fp32','bf16','fp16']
ORDERS=dict(A='0123',B='3210',C='0132',D='1203',E='2310',F='3021')


def window_time(rows,metric):
    if any(len(r[metric])!=7 or not all(0<t<math.inf for t in r[metric]) for r in rows):
        raise ValueError('bad timing')
    return median(max(times) for times in zip(*(r[metric] for r in rows),strict=True))


def trial(folder,t,platform,nodes=2):
    cpu=platform=='cpu'
    world=2 if cpu else 8*nodes
    shape=[128,256] if cpu else [2048,1024]
    if cpu:
        if LIB['verify'](folder)!={'rank-00.jsonl','rank-01.jsonl'}:
            raise ValueError('missing CPU rank')
    else:
        LIB['verify_state'](folder,platform,nodes,8)
        gates=run_path(str(ROOT.parent/'02.520-idle-collectives/scripts/analyze.py'))
        import csv
        for j in range(nodes):
            counts=(folder/f'process-count-{j}.csv').read_text().splitlines()
            if counts!=[s+',0' for s in gates['LABELS']]:
                raise ValueError('incomplete idle checks')
            for s in gates['LABELS']:
                with (folder/f'{s}-{j}.csv').open() as f:
                    gates['idle'](list(csv.reader(f,skipinitialspace=True)),platform)
    by_mode={m:[] for m in MODES}
    for rank in range(world):
        rows=[json.loads(l) for l in (folder/f'rank-{rank:02}.jsonl').read_text().splitlines()]
        if [r['mode'] for r in rows]!=[MODES[int(i)] for i in ORDERS[t]]:
            raise ValueError('mode order')
        for r in rows:
            if ((r['rank'],r['world'],r['shape'],r['trial'],r['seed']) !=
                    (rank,world,shape,t,1524 if t=='B' else 524)):
                raise ValueError('rank, trial, seed or shape')
            if (r['backend'],r['device']) != (('gloo','cpu') if cpu else ('nccl','cuda')):
                raise ValueError('unexpected backend')
            if (r['initial']!=rows[0]['initial'] or not 0<r['final']<r['initial']<math.inf
                    or r['nonzero']!=rows[0]['nonzero'] or not 0<r['nonzero']<=16*shape[1]**2
                    or not 0<=r['dropped']<=r['nonzero']
                    or any(not 0<=r[k]<math.inf for k in ('grad_pct','update_pct'))
                    or (r['mode']=='native' and any(r[k] for k in ('grad_pct','update_pct','dropped')))):
                raise ValueError('invalid numerical check')
            if (r['buckets']!=rows[0]['buckets'] or sum(r['buckets'])!=16*shape[1]**2*4
                    or any(n<=0 or n%4 for n in r['buckets'])):
                raise ValueError('bucket shape')
            by_mode[r['mode']].append(r)
    if len({(tuple(r['buckets']),r['torch']) for r in by_mode['native']})!=1:
        raise ValueError('rank mismatch')
    rec={}
    for m,rows in by_mode.items():
        sizes=rows[0]['buckets']
        rec[m]=dict(trial=t,mode=m,world=world,buckets=len(sizes),
                    input_MiB=sum(sizes)/2**20/(2 if m in ('bf16','fp16') else 1),
                    wire_us=window_time(rows,'wire_us') if m!='native' else '',
                    hook_us=window_time(rows,'hook_us') if m!='native' else '',
                    step_us=window_time(rows,'step_us'),
                    grad_pct=max(r['grad_pct'] for r in rows),
                    update_pct=max(r['update_pct'] for r in rows),
                    zero_pct=max(100*r['dropped']/r['nonzero'] for r in rows))
    for m,row in rec.items():
        row['vs_native']=rec['native']['step_us']/row['step_us']
        row['vs_fp32']=rec['fp32']['step_us']/row['step_us']
        for metric in ('wire','hook'):
            row[metric+'_speed']=rec['fp32'][metric+'_us']/row[metric+'_us'] if m!='native' else ''
    return rec


def archive():
    for source in ('02.324-ddp-compression','02.326-ddp-scaling-order'):
        root=ROOT.parent/source
        lib=run_path(str(root/'scripts/analyze.py'))
        for p in 'hp':
            for n in ((1,2) if source.startswith('02.324') else (2,)):
                for t in 'AB':
                    rows=list(lib['process'](root/'data'/p/f'{n}8{t}',p,n,t))
                    for r in rows:
                        native=next(x for x in rows if x['mode']=='native' and x['batch']==r['batch'])
                        yield dict(source=source.split('-')[0],**r,
                                   vs_native=native['update_us']/r['update_us'])


def replay(data,dest,platform):
    runs={t:trial(data/t,t,platform) for t in ORDERS}
    summary=[]
    for m in MODES[2:]:
        first=[runs[t][m] for t in 'AB']
        gate=all(min(r['vs_native'],r['vs_fp32'])>1.03 for r in first)
        for key in ('wire_speed','hook_speed','vs_native','vs_fp32'):
            values=[runs[t][m][key] for t in 'CDEF']
            summary.append(dict(mode=m,metric=key,A=first[0][key],B=first[1][key],
                                AB_step_candidate=int(gate),confirm_median=median(values),
                                confirm_min=min(values),confirm_max=max(values),
                                wins_of_4=sum(x>1 for x in values)))
    historical=list(archive())
    dest.mkdir(parents=True,exist_ok=True)
    LIB['write'](dest/'timings.csv',[r for group in runs.values() for r in group.values()])
    LIB['write'](dest/'ratios.csv',summary)
    LIB['write'](dest/'archive.csv',historical)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--platform',choices=('cpu','h','p'),default='cpu')
    parser.add_argument('--data',type=Path)
    parser.add_argument('--dest',type=Path)
    a=parser.parse_args()
    replay(a.data or ROOT/'data'/a.platform,
           a.dest or ROOT/'reports'/a.platform,a.platform)
