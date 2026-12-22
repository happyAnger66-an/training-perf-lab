"""Replay all rank windows and correlate the optimizer intervals with GPU activity."""
import csv
from hashlib import sha256
import json
from math import ceil
from pathlib import Path
import random
from runpy import run_path
from statistics import mean, median
import sys

ROOT = Path(__file__).resolve().parents[1]
P = run_path(str(ROOT.parent/'02.528-ddp-single-node/scripts/analyze.py'))
T = P['TIMING']
GROUPS = ['b25','v25','b64','v64']


def split(row, update, anchored, record):
    """Times in ns relative to CPU backward return. Durations returned in us."""
    jobs = row['kernels']
    if len(jobs)!=16 or len(row['bounds'])!=2*anchored:
        raise ValueError('missing kernels or event anchors')
    for a,b,c,d,name in jobs:
        if not (0<=row['sgd_start']<=a<=b<=row['sgd_end'] and a<=c<d
                and name=='vectorized_elementwise_kernel'):
            raise ValueError('invalid kernel or launch')
    start_api,start_ret,end_api,end_ret = record
    if not 0<=start_api<=start_ret<=row['sgd_start']<=row['sgd_end']<=end_api<=end_ret:
        raise ValueError('event record ordering')
    wait = 0
    for left,right in zip(jobs,jobs[1:]):
        if left[3]>right[2] or left[1]>right[0]:
            raise ValueError('overlapping intervals')
        wait += max(0,right[0]-left[3])
    busy = sum(d-c for _,_,c,d,_ in jobs)/1000
    first,last = jobs[0][2],jobs[-1][3]
    span = (last-first)/1000
    gap = span-busy
    if not 0<span<=update:
        raise ValueError('kernel span exceeds update')
    result = dict(busy=busy,gap=gap,pre_api=wait/1000,other_gap=gap-wait/1000,
                  outside=update-span,pre_end_api=max(0,end_api-last)/1000,
                  after_sgd=(end_api-row['sgd_end'])/1000,entry=None,exit=None,error=None,submitted=None)
    if anchored:
        start,end = row['bounds']
        if not (start_api<=start<=first<last<=end and end_api<=end):
            raise ValueError('kernels outside device events')
        result.update(entry=(first-start)/1000,exit=(end-last)/1000,
                      error=update-(end-start)/1000,
                      submitted=sum(b<=start for _,b,*_ in jobs))
    return result


def verify(data):
    folder = data/'topology'
    if P['BASE']['verify'](folder)!={'host.json','version.txt'}:
        raise ValueError('missing inventory')
    m = json.loads((folder/'host.json').read_text())
    if ((m['nodes'],m['slots'])!=(1,8) or len(m['gpus'])!=8 or
            any(g['compute_cap']!='9.0' or int(g['index'])!=i for i,g in enumerate(m['gpus'])) or
            m['links']!=[['X' if i==j else 'NV18' for j in range(8)] for i in range(8)]):
        raise ValueError('unexpected hardware')
    for suffix,manifest in [('', 'kernels.sha256'),('.records','records.sha256')]:
        verify_hashes(data,suffix,manifest)
    return m['torch']+' '+m['cuda']


def verify_hashes(data,suffix,manifest):
    expected = {f'{mode}{t}{suffix}.jsonl' for mode in ('on','lite') for t in 'AB'}
    for line in (data/manifest).read_text().splitlines():
        digest,file = line.split()
        expected.remove(file)
        if sha256((data/file).read_bytes()).hexdigest()!=digest:
            raise ValueError('kernel checksum')
    if expected:
        raise ValueError('incomplete traces')


def windows(data, mode, t, version):
    folder = data/(mode+t)
    P['check_run'](folder,1,version)
    traces = {}
    if mode!='off':
        rows = (data/(mode+t+'.jsonl')).read_text().splitlines()
        calls = (data/(mode+t+'.records.jsonl')).read_text().splitlines()
        for x,y in zip(map(json.loads,rows),map(json.loads,calls),strict=True):
            key = x['rank'],x['rep'],x['case'],x['step']
            if key in traces or tuple(y[:4])!=key:
                raise ValueError('duplicate trace')
            traces[key] = x,y[4:]
    lines = [(folder/f'rank-{r:02}.jsonl').read_text().splitlines() for r in range(8)]
    if any(len(seq)!=12 for seq in lines):
        raise ValueError('unexpected window count')
    seed = 470 if t=='A' else 1470
    rng = random.Random(seed)
    order = GROUPS[:] if t=='A' else GROUPS[::-1]
    for rep in range(3):
        rng.shuffle(order)
        schedules = {}
        for pos,group in enumerate(order):
            rows = [json.loads(seq[4*rep+pos]) for seq in lines]
            steps = []
            for rank,r in enumerate(rows):
                P['HOOK']['LIB']['validate'](r,'h',t,seed,rank,rep,pos,group+'_e001',
                    int(group[1:]),12,True,world=8,cross=False,schedule_fn=P['schedule'])
                P['HOOK']['timeline'](r)
                if schedules.setdefault(rank,r['schedule'])!=r['schedule']:
                    raise ValueError('input mismatch')
                g = r['trace']['gpu']
                for i in range(12):
                    marks = T['marks'](r,i) if group.startswith('v') else dict(
                        update=g['end'][i]-g['backward'][i])
                    detail = {}
                    if mode!='off':
                        x,record = traces.pop((rank,rep,r['case'],i+1))
                        detail = split(x,marks['update'],mode=='on',record)
                    if i:
                        steps.append(dict(mode=mode,trial=t,rep=rep,rank=rank,step=i+1,
                                          case=group,**marks,**detail))
            yield (t,rep,group),max(r['total'] for r in rows)/12,steps
    if traces:
        raise ValueError('unmatched traces')


def write(path, rows):
    with path.open('w',newline='') as f:
        w = csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        w.writeheader()
        for r in rows:
            w.writerow({k:round(v,4) if isinstance(v,float) else v for k,v in r.items()})


def replay(dest, data=ROOT/'data'):
    version = verify(data)
    dest.mkdir(exist_ok=True,parents=True)
    baseline,summary,dist,examples,wall = {},[],[],[],[]
    for mode in ('off','on','lite'):
        pairs,steps,ratio = {},[],[]
        for t in 'AB':
            for key,time,rows in windows(data,mode,t,version):
                if mode=='off':
                    baseline[key] = time
                ratio.append(time/baseline[key])
                wall.append(dict(mode=mode,trial=t,rep=key[1],case=key[2],us=time,ratio=ratio[-1]))
                steps.extend(rows)
                for r in rows:
                    if r['case'][0]=='v':
                        pair = (t,r['rep'],r['rank'],r['step'])
                        pairs.setdefault(pair,{})[r['case']] = r
        early = flips = after = 0
        for p in pairs.values():
            a,b = p['v25'],p['v64']
            if a['callback']<b['callback']:
                early += 1
                if a['end']>b['end']:
                    flips += 1
                    if a['backward']<b['backward']:
                        after += 1
                        examples.extend([a,b])
        summary.append(dict(mode=mode,windows=len(ratio),median_ratio=median(ratio),
                            pairs=len(pairs),early=early,flips=flips,after_backward=after))
        if mode=='off':
            continue
        for path in 'vb':
            group = sorted((r for r in steps if r['case'][0]==path),key=lambda r:r['update'])
            cut = ceil(.95*len(group))
            for stat,items,fn in [('median',group,median),('p95',group,lambda v:sorted(v)[cut-1]),
                                  ('lower95_mean',group[:cut],mean),('upper5_mean',group[cut:],mean)]:
                metrics = {k:fn([r[k] for r in items]) if items[0][k] is not None else None
                           for k in ('update','busy','gap','pre_api','other_gap','outside','entry','exit','pre_end_api','after_sgd')}
                dist.append(dict(mode=mode,path=path,stat=stat,n=len(items),**metrics,
                    fully_submitted=sum(r['submitted']==16 for r in items) if mode=='on' else None,
                    max_abs_error=max(abs(r['error']) for r in items) if mode=='on' else None))
    run_path(str(ROOT/'scripts/chart.py'))['draw'](data,dest/'timeline.svg')
    write(dest/'summary.csv',summary)
    write(dest/'distribution.csv',dist)
    write(dest/'windows.csv',wall)
    fields = 'mode trial rep rank step case callback backward end drain update busy gap pre_api other_gap outside pre_end_api after_sgd entry exit error submitted'.split()
    write(dest/'reversals.csv',[{k:r.get(k) for k in fields} for r in examples])


if __name__=='__main__':
    replay(Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/'reports',
           Path(sys.argv[2]) if len(sys.argv)>2 else ROOT/'data')
