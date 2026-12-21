"""Pair maximum-rank step times, compare real serial and ideal overlap separately."""
from pathlib import Path
from runpy import run_path
import sys
import json
import math
from statistics import median

ROOT = Path(__file__).resolve().parents[1]
BASE = run_path(str(ROOT.parent/'02.316-multinode/scripts/analyze.py'))
OPS = ('mm','ar','serial','async')
CASES = [(1,4),(1,32),(1,64),(1,128),(1,256),(2,64),(4,64),(4,256)]


def one(values):
    mm,ar,serial,concurrent = (values[k] for k in OPS)
    return dict(mm=mm,ar=ar,serial=serial,concurrent=concurrent,
                speed=serial/concurrent,saved=serial-concurrent,
                ideal=max(mm,ar),excess=concurrent-max(mm,ar),
                hidden_frac=(serial-concurrent)/min(mm,ar))


def summarize(group):
    if len(group) != 9:
        raise ValueError('expected 9 paired rounds')
    metrics = {k:median(v[k] for v in group) for k in one(dict.fromkeys(OPS,1))}
    wins = sum(r['speed']>1 for r in group)
    return dict(**metrics,wins=wins,gate=int(wins>=7 and metrics['speed']>1.03))


def process(folder, pl, nodes, trial):
    backend = BASE["verify_state"](folder,pl,nodes,8)
    world = nodes * 8
    keys = {(m,s,r,op):[] for m,s in CASES for r in range(9) for op in OPS}
    order = {}
    for rank in range(world):
        seen = set()
        for line in (folder/f'rank-{rank:02}.jsonl').read_text().splitlines():
            d = json.loads(line)
            k = (d['repeat'],d['mib'],d['round'],d['mode'])
            if ((d['rank'],d['world'],d['trial'],d['batch'])!=(rank,world,trial,6)
                    or k in seen or k not in keys or not math.isfinite(d['us']) or d['us']<=0
                    or order.setdefault(k,d['order'])!=d['order']):
                raise ValueError('bad or inconsistent rank sample')
            seen.add(k)
            keys[k].append(d['us'])
        if seen!=keys.keys():
            raise ValueError('missing measurements')
    for m,s in CASES:
        for r in range(9):
            if {order[m,s,r,op] for op in OPS}!=set(range(4)):
                raise ValueError("bad permutation")
            timings = {op:max(keys[m,s,r,op]) for op in OPS}
            yield dict(platform=pl,nodes=nodes,trial=trial,repeat=m,MiB=s,round=r,
                       backend=backend,**one(timings))


def replay(dest):
    dest.mkdir(exist_ok=True,parents=True)
    samples,summary,paired=[],[],[]
    for pl in "hp":
        for nodes in (1,2):
            groups = {}
            for trial in "AB":
                rows=list(process(ROOT/'data'/pl/f'{nodes}8{trial}',pl,nodes,trial))
                samples.extend(rows)
                for m,s in CASES:
                    group=[r for r in rows if (r['repeat'],r['MiB'])==(m,s)]
                    agg=summarize(group)
                    groups[m,s,trial]=agg
                    summary.append(dict(platform=pl,nodes=nodes,trial=trial,repeat=m,MiB=s,**agg))
            for m,s in CASES:
                a,b=[groups[m,s,t] for t in "AB"]
                paired.append(dict(platform=pl,nodes=nodes,repeat=m,MiB=s,
                                   serial_us=median((a['serial'],b['serial'])),
                                   async_us=median((a['concurrent'],b['concurrent'])),
                                   ideal_us=median((a['ideal'],b['ideal'])),
                                   speed_A=a['speed'],speed_B=b['speed'],wins_A=a['wins'],wins_B=b['wins'],
                                   gate=int(a['gate'] and b['gate'])))
    for name,rows in [('samples',samples),('summary',summary),('paired',paired)]:
        BASE['write'](dest/(name+'.csv'),rows)


if __name__=='__main__':
    replay(Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/'reports')
