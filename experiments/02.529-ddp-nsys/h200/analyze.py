"""Validate DDP observations and compare randomized three-window blocks."""
from collections import defaultdict
from hashlib import sha256
import json
from math import ceil
from pathlib import Path
import random
from runpy import run_path
from statistics import median,mean
import sys

ROOT = Path(__file__).resolve().parent
LAB = run_path(str(ROOT.parent/'scripts/analyze.py'))
P = LAB['P']
plan = run_path(str(ROOT/'bench.py'))['plan']
MODES = ('normal','detach','hold')
write = LAB['write']


def measurements(path,version):
    trace = not path.name.startswith('off')
    trial = path.name[-1]
    modes = plan(trial,1 if trace else 5)
    P['check_run'](path,1,version)
    lines = [(path/f'rank-{r:02}.jsonl').read_text().splitlines() for r in range(8)]
    if any(len(seq)!=4*len(modes) for seq in lines):
        raise ValueError('incomplete windows')
    stamps = {}
    if trace:
        details = path.parent/(path.name+'.jsonl')
        digest,file = details.with_suffix('.sha256').read_text().split()
        if file!=details.name or sha256(details.read_bytes()).hexdigest()!=digest:
            raise ValueError('trace checksum')
        for row in map(json.loads,details.read_text().splitlines()):
            key = row['rank'],row['rep'],row['case'],row['step']
            if key in stamps:
                raise ValueError('duplicate step')
            stamps[key] = row
    seed = 470 if trial=='A' else 1470
    rng = random.Random(seed)
    order = LAB['GROUPS'][:] if trial=='A' else LAB['GROUPS'][::-1]
    for rep,mode in enumerate(modes):
        rng.shuffle(order)
        for pos,group in enumerate(order):
            rows = [json.loads(seq[4*rep+pos]) for seq in lines]
            samples = []
            for rank,r in enumerate(rows):
                P['HOOK']['LIB']['validate'](r,'h',trial,seed,rank,rep,pos,group+'_e001',
                    int(group[1:]),12,True,world=8,cross=False,schedule_fn=P['schedule'])
                P['HOOK']['timeline'](r)
                g = r['trace']['gpu']
                obs = r['trace']['lifetime']
                if obs['mode']!=mode or len(obs['ns'])!=12:
                    raise ValueError('lifetime order')
                for i,points in enumerate(obs['ns']):
                    if len(points)!=5 or min(points)<0:
                        raise ValueError('timing error')
                    ret,rc,mark,drop,dc = [v/1000 for v in points]
                    update = g['end'][i]-g['backward'][i]
                    s = dict(ret=ret,ret_cpu=rc,mark=mark,drop=drop,drop_cpu=dc,
                             host=ret+mark+drop,update=update,
                             following=g['forward'][i+1]-g['end'][i] if i<11 else None)
                    if trace:
                        x = stamps.pop((rank,rep,r['case'],i+1))
                        d = LAB['split'](x,update,True,x['records'])
                        if not 0<=x['host']['ret_exposed']<=d['pre_end_api']+1e-6:
                            raise ValueError('invalid return overlap')
                        s.update(busy=d['busy'],gap=d['gap'],exit=d['exit'],
                                 wait=d['pre_end_api'],error=abs(d['error']),**x['host'])
                    if i:
                        samples.append(s)
            meta = dict(trace=path.name[:-1],trial=trial,block=rep//3,
                        rep=rep,case=group,mode=mode,wall=max(r['total'] for r in rows)/12)
            yield meta,samples
    if stamps:
        raise ValueError('unmatched steps')


def summarize(rows):
    result = dict(n=len(rows))
    for k in rows[0]:
        v = [s[k] for s in rows if s[k] is not None]
        if k.endswith(('_samples','_switches','_graph','_tensor')):
            result[k] = sum(v)
        elif k=='error':
            result[k] = max(v)
        else:
            result[k] = median(v)
            if k in ('ret','drop','update','following','wait','exit','ret_exposed'):
                result[k+'_p95'] = sorted(v)[ceil(len(v)*.95)-1]
                result[k+'_mean'] = mean(v)
            if k=='wait':
                result['wait_gt10'] = sum(n>10 for n in v)
    return result


def replay(dest,data=ROOT/'data',traces=('off','on','dense')):
    dest.mkdir(exist_ok=True,parents=True)
    folder = data/'topology'
    if P['BASE']['verify'](folder)!={'host.json','version.txt'}:
        raise ValueError('inventory mismatch')
    m = json.loads((folder/'host.json').read_text())
    if ((m['nodes'],m['slots'])!=(1,8) or len(m['gpus'])!=8
            or any(g['compute_cap']!='9.0' for g in m['gpus'])
            or m['links']!=[['X' if i==j else 'NV18' for j in range(8)] for i in range(8)]):
        raise ValueError('unexpected topology')
    for trace in traces:
        blocks = defaultdict(dict)
        groups = defaultdict(list)
        windows,summary,paired,examples = [],[],[],[]
        for t in 'AB':
            for meta,samples in measurements(data/(trace+t),m['torch']+' '+m['cuda']):
                if trace!='off':
                    for idx,s in enumerate(samples):
                        if s['return_graph'] or s['drop_graph']:
                            examples.append(dict(**meta,rank=idx//11,step=2+idx%11,**s))
                row = dict(**meta,**summarize(samples))
                windows.append(row)
                case,mode = meta['case'],meta['mode']
                blocks[t,meta['block'],case][mode] = row
                for prefix in ('all',case[0],case):
                    groups[prefix,mode].extend(samples)
        for (prefix,mode),rows in sorted(groups.items()):
            summary.append(dict(path=prefix,mode=mode,**summarize(rows)))
        for prefix in ['v','b','v25','v64','b25','b64']:
            selected = [d for (t,block,case),d in blocks.items() if case.startswith(prefix)]
            for mode in ('hold','detach'):
                ratios = [d[mode]['wall']/d['normal']['wall'] for d in selected]
                deltas = {k:median(d[mode][k]-d['normal'][k] for d in selected)
                          for k in ('ret','ret_cpu','drop','drop_cpu','host','update','following')}
                paired.append(dict(path=prefix,mode=mode,windows=len(selected),ratio=median(ratios),
                    low=min(ratios),high=max(ratios),faster=sum(x<1 for x in ratios),**deltas))
        if examples:
            write(dest/f'{trace}-stacks.csv',examples)
        for label,rows in [('summary',summary),('paired',paired),('windows',windows)]:
            write(dest/f'{trace}-{label}.csv',rows)


if __name__=='__main__':
    replay(Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/'reports',
           Path(sys.argv[2]) if len(sys.argv)>2 else ROOT/'data')
