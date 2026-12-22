"""Compare one-host and two-host bucket milestones with identical event definitions."""
import argparse
import csv
import json
from pathlib import Path
import random
from runpy import run_path
from statistics import median

ROOT = Path(__file__).resolve().parents[1]
TIMING = run_path(str(ROOT.parent/'02.527-ddp-update-timeline/scripts/analyze.py'))
HOOK = TIMING['OLD']
BASE = HOOK['LIB']['BASE']
GATE = run_path(str(ROOT.parent/'02.520-idle-collectives/scripts/analyze.py'))
schedule = run_path(str(ROOT/'scripts/plan.py'))['schedule']


def inventory(folder):
    if BASE['verify'](folder) != {'host.json'}:
        raise ValueError('expected one host')
    meta = json.loads((folder/'host.json').read_text())
    links = [['X' if i==j else 'NV18' for j in range(8)] for i in range(8)]
    if (meta['nodes'], meta['slots'], meta['links']) != (1, 8, links):
        raise ValueError('unexpected allocation or topology')
    if (len(meta['gpus'])!=8 or any(g['compute_cap']!='9.0' or int(g['index'])!=i or
            g['name'] not in ('NVIDIA H200','NVIDIA H200 NVL','NVIDIA L20X')
            for i,g in enumerate(meta['gpus']))):
        raise ValueError('expected eight CC 9.0 GPUs')
    return meta['torch']+' '+meta['cuda']


def check_run(folder, nodes, version):
    transport = BASE['verify_state'](folder,'h',nodes,8).split(',')
    if nodes==2 and 'GDRDMA' not in transport:
        raise ValueError('check archived inter-node transport')
    if nodes==1:
        if 'GDRDMA' in transport:
            raise ValueError('unexpected network transport on single node')
        counts = (folder/'process-count-0.csv').read_text().splitlines()
        if counts!=[s+',0' for s in GATE['LABELS']]:
            raise ValueError('incomplete idle history')
        for s in GATE['LABELS']:
            with (folder/f'{s}-0.csv').open() as f:
                GATE['idle'](list(csv.reader(f,skipinitialspace=True)),'h')
    for rank in range(0,nodes*8,8):
        if (folder/f'sdk-{rank}.txt').read_text().strip()!=version:
            raise ValueError('unexpected torch or CUDA build')


def summarize(rows):
    stats = TIMING['count'](rows)
    def pct(n, d):
        return 100*n/d if d else ''
    early = stats['early_callback']
    robust = [r for r in rows if r['callback']>10]
    later = sum(r['end'] < -10 for r in robust)
    return dict(**stats, reversal_pct=pct(stats['later_end_given_callback'],early),
                early_gt10=len(robust), later_gt10=later, reversal_gt10_pct=pct(later,len(robust)))


def trial(folder, nodes, t, version):
    check_run(folder, nodes, version)
    world = nodes*8
    lines = [(folder/f'rank-{r:02}.jsonl').read_text().splitlines() for r in range(world)]
    order = list(HOOK['GROUPS'])
    if t=='B':
        order.reverse()
    if any(len(seq)!=7*len(order) for seq in lines):
        raise ValueError('incomplete trial')
    seed = 470 if t=='A' else 1470
    rng = random.Random(seed)
    for rep in range(7):
        rng.shuffle(order)
        windows, wall = {}, {}
        for pos,group in enumerate(order):
            rows = [json.loads(seq[rep*len(order)+pos]) for seq in lines]
            for rank,row in enumerate(rows):
                HOOK['LIB']['validate'](row,'h',t,seed,rank,rep,pos,group+'_e001',
                    HOOK['GROUPS'][group],12,True,world=world,cross=nodes==2,
                    schedule_fn=schedule if nodes==1 else None)
                HOOK['timeline'](row)
            wall[group] = max(r['total'] for r in rows)/12
            if group in ('v25','v64'):
                windows[group] = rows
        key = dict(nodes=nodes,trial=t,rep=rep)
        pairs = []
        for rank,(three,one) in enumerate(zip(windows['v25'],windows['v64'],strict=True)):
            if three['schedule']!=one['schedule']:
                raise ValueError('unequal sources')
            for i in range(1,12):
                a,b = (TIMING['marks'](row,i) for row in (three,one))
                delta = TIMING['compare'](a,b)
                pairs.append(dict(**key,rank=rank,step=i+1,**delta,
                    three_callback=a['callback'],one_callback=b['callback'],
                    three_end=a['end'],one_end=b['end']))
        times = [dict(**key,path=p,three_us=wall[p+'25'],one_us=wall[p+'64'],
                      three_speed=wall[p+'64']/wall[p+'25']) for p in 'bhv']
        yield pairs, times, dict(**key,**summarize(pairs))


def compare(data,nodes):
    if nodes==1:
        version = inventory(data/'topology')
    elif nodes==2:
        version = '2.14.1+cu130 13.0'
    else:
        raise ValueError('expected one or two nodes')
    events, timings, blocks, summary = [], [], [], []
    for t in 'AB':
        source = data/t if nodes==1 else TIMING['SOURCE']/'data/h'/('28'+t)
        start = len(events)
        for pairs,times,block in trial(source,nodes,t,version):
            events.extend(pairs)
            timings.extend(times)
            blocks.append(block)
        summary.append(dict(nodes=nodes,trial=t,**summarize(events[start:])))
    if len(events)!=nodes*1232:
        raise ValueError('unexpected count')
    summary.append(dict(nodes=nodes,trial='AB',**summarize(events)))
    if nodes==2:
        with (TIMING['ROOT']/'reports/summary.csv').open() as stream:
            ref = next(r for r in csv.DictReader(stream) if r['platform']=='h')
        for k,v in TIMING['count'](events).items():
            if round(v,6)!=float(ref[k]):
                raise ValueError('02.527 replay mismatch: '+k)
    speed = []
    for p in 'bhv':
        values = [x['three_speed'] for x in timings if x['path']==p]
        speed.append(dict(nodes=nodes,path=p,three_speed=median(values),
                          wins=sum(v>1 for v in values),blocks=len(values)))
    return dict(summary=summary,blocks=blocks,events=events,timings=timings,speed=speed)


def replay(data,dest):
    single,dual = compare(data,1),compare(data,2)
    dest.mkdir(parents=True,exist_ok=True)
    for k in single:
        BASE['write'](dest/(k+'.csv'),single[k]+dual[k])


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data',type=Path,default=ROOT/'data')
    parser.add_argument('--dest',type=Path,default=ROOT/'reports')
    args = parser.parse_args()
    replay(args.data,args.dest)
