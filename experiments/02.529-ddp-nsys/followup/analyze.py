"""Distinguish CPU elapsed time from the part after the final GPU kernel."""
import csv
from pathlib import Path
from runpy import run_path
from statistics import median
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
LAB = run_path(str(ROOT/'scripts/analyze.py'))


def cpu(path):
    with path.open() as f:
        rows = list(csv.DictReader(f))
    groups = {}
    for r in rows:
        key = int(r['width']),int(r['rows']),r['mode']
        groups.setdefault(key,[]).append(r)
    result = []
    for w,n in ((64,32),(128,64)):
        positions = set()
        for mode in ('normal','detached','loss','node'):
            seq = groups.pop((w,n,mode))
            if sorted(int(r['rep']) for r in seq)!=list(range(64)):
                raise ValueError('incomplete CPU probe')
            positions.update((int(r['rep']),int(r['pos'])) for r in seq)
            a = [int(r['return_ns'])/1000 for r in seq]
            b = [int(r['release_ns'])/1000 for r in seq]
            result.append(dict(width=w,rows=n,mode=mode,blocks=len(seq),return_us=median(a),
                               release_us=median(b),total_us=median([x+y for x,y in zip(a,b)])))
        if positions!={(i,j) for i in range(64) for j in range(4)}:
            raise ValueError('invalid positions')
    if groups:
        raise ValueError('unknown CPU configuration')
    return result


def host(sgd_end,last,end_api):
    # API entry and kernel end are on the Nsight timeline, all arguments in us.
    cpu = end_api-sgd_end
    lead = last-sgd_end
    return dict(cpu=cpu,lead=lead,exposed=max(0,cpu-lead))


def launch_gaps(jobs):
    # Split each GPU gap by entry/exit of the next launch API.
    before = inside = after = 0
    for prev,nxt in zip(jobs,jobs[1:]):
        start,stop = prev[3],nxt[2]
        first = max(start,nxt[0])
        second = max(first,min(stop,nxt[1]))
        before += first-start
        inside += second-first
        after += stop-second
    return dict(before=before/1000,inside=inside/1000,after=after/1000)


def details(data,mode,t):
    import json
    def records(suffix):
        return map(json.loads,(data/(mode+t+suffix+'.jsonl')).read_text().splitlines())
    result = {}
    for x,y in zip(records(''),records('.records'),strict=True):
        key = x['rep'],x['rank'],x['step'],x['case'].split('_')[0]
        result[key] = host(x['sgd_end']/1000,x['kernels'][-1][3]/1000,y[6]/1000)
        result[key].update(launch_gaps(x['kernels']))
    return result


def analyze(data):
    version = LAB['verify'](data)
    examples,summary = [],[]
    for mode in ('on','lite'):
        pairs = {}
        for t in 'AB':
            stamps = details(data,mode,t)
            for (_,rep,case),_,rows in LAB['windows'](data,mode,t,version):
                if case[0]!='v':
                    continue
                for r in rows:
                    key = t,rep,r['rank'],r['step']
                    r.update(stamps[(*key[1:],case)])
                    if abs(r['before']+r['inside']+r['after']-r['gap'])>1e-6:
                        raise ValueError('gap mismatch')
                    if abs(r['exposed']-r['pre_end_api'])>1e-6 or r['exposed']>r['outside']+1e-6:
                        raise ValueError('inconsistent time bounds')
                    if mode=='on' and r['exposed']>r['exit']+1e-6:
                        raise ValueError('invalid exit')
                    pairs.setdefault(key,{})[case] = r
        if len(pairs)!=528:
            raise ValueError('missing pairs')
        for case in ['v25','v64']:
            group = [pair[case] for pair in pairs.values()]
            summary.append(dict(mode=mode,case=case,n=len(group),
                cpu_median=median(r['cpu'] for r in group),
                fully_hidden=sum(r['exposed']==0 for r in group),
                max_abs_error=max(abs(r['error']) for r in group) if mode=='on' else None))
        for (t,rep,rank,step),pair in sorted(pairs.items()):
            a,b = pair['v25'],pair['v64']
            if not (a['callback']<b['callback'] and a['backward']<b['backward'] and a['end']>b['end']):
                continue
            delta = a['end']-b['end']
            # Last kernel = recorded end - exit. Without anchors, estimate bounds
            # using pre_end_api <= exit <= update - kernel_span (ignoring clock error).
            examples.append(dict(mode=mode,trial=t,rep=rep,rank=rank,step=step,
                cpu_three=a['cpu'],cpu_one=b['cpu'],lead_three=a['lead'],lead_one=b['lead'],
                exposed_three=a['exposed'],exposed_one=b['exposed'],end_delta=delta,
                gap_before_three=a['before'],gap_inside_three=a['inside'],gap_after_three=a['after'],
                gap_before_one=b['before'],gap_inside_one=b['inside'],gap_after_one=b['after'],
                last_min=delta-a['outside']+b['exposed'],last_max=delta-a['exposed']+b['outside'],
                last_from_end=delta-a['exit']+b['exit'] if mode=='on' else None,
                last_from_start=delta-a['exit']+b['exit']-a['error']+b['error'] if mode=='on' else None))
    return summary,examples


def replay(dest):
    dest.mkdir(exist_ok=True,parents=True)
    summary,examples = analyze(ROOT/'data')
    LAB['write'](dest/'host.csv',summary)
    LAB['write'](dest/'pairs.csv',examples)
    LAB['write'](dest/'lifetime.csv',cpu(HERE/'cpu.csv'))


if __name__=='__main__':
    replay(Path(sys.argv[1]) if len(sys.argv)>1 else HERE)
