"""Check per-rank timers, per-node traffic and logical payload independently."""
from pathlib import Path
import json
import math
import sys
from runpy import run_path

ROOT = Path(__file__).resolve().parents[1]
analysis = run_path(str(ROOT/'scripts/analyze.py'))
lib = analysis['LIB']


def analyze(folder):
    analysis['TOPO']['rows'](ROOT/'topology')
    lib['verify_state'](folder, 'h', 2, 8)
    for node in range(2):
        list(analysis['check_node'](folder,node,'base',8))
    samples = []
    for rank in range(16):
        lines = (folder/f'rank-{rank:02}.jsonl').read_text().splitlines()
        rows = list(map(json.loads, lines))
        if len(rows) != 3:
            raise ValueError('window count')
        for i, row in enumerate(rows):
            if (row['rank']!=rank or row['window']!=i or row['steps']!=128
                    or row['nbytes']!=256*2**20 or row['verified'] is not True
                    or any(not math.isfinite(row[k]) or row[k]<=0 for k in ['wall_s','event_ms'])):
                raise ValueError('invalid sample')
        samples.append(rows)
    for w, group in enumerate(zip(*samples, strict=True)):
        wall = max(r['wall_s'] for r in group)
        device = max(r['event_ms'] for r in group)/1000
        per_rank = group[0]['nbytes']*group[0]['steps']/1e9
        expected = per_rank*8/2
        for j in range(2):
            row = group[8*j]
            if any(len(row[k])!=8 or any(len(p)!=2 for p in row[k]) for k in ('pre','post')):
                raise ValueError('counter shape')
            deltas = [[(b-a)*4/1e9 for a,b in zip(pre,post,strict=True)]
                      for pre,post in zip(row['pre'], row['post'], strict=True)]
            if any(min(pair)<0 for pair in deltas):
                raise ValueError('counter reset')
            tx,rx = map(sum,zip(*deltas,strict=True))
            yield dict(tag=folder.name,window=w,node=j,wall_s=wall,event_s=device,
                       GBs=per_rank/wall,expected_GB=expected,tx_GB=tx,rx_GB=rx,
                       tx_over_expected=tx/expected,rx_over_expected=rx/expected,
                       active_tx=sum(x>0.01 for x,y in deltas),
                       logical_node_GBs=expected/wall)


if __name__=='__main__':
    dest = Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/'reports'
    dest.mkdir(parents=True,exist_ok=True)
    lib['write'](dest/'audit.csv',[r for t in 'AB' for r in analyze(ROOT/'data'/('28audit'+t))])
