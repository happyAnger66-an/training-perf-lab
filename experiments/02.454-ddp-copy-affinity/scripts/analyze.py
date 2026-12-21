"""Validate host placement, per-window CPU traces and end-to-end DDP ratios."""
from pathlib import Path
from runpy import run_path
import sys

ROOT=Path(__file__).resolve().parents[1]
LIB=run_path(str(ROOT.parent/'02.451-ddp-persistent-pool/scripts/analyze.py'))
AFF=run_path(str(ROOT.parent/'02.452-host-affinity/scripts/analyze.py'))
MODES=('loader','pin','keep1','cap2','p00','p01','p10','p11','auto')
CASES={f'{d}_{m}':(d,m) for d in ('fixed','rotate') for m in MODES}


def metrics(r):
    m=r['case'].split('_')[1]
    t=r['trace']
    code='p'+m[2:] if m.startswith('x') else m
    if t['placement']!=code or t.get('origin')!=(int(m[1]) if m.startswith('x') else None):
        raise ValueError('placement mismatch')
    pinned=code in ('p00','p01','p10','p11')
    if t['chosen']!=(t['cpus'][int(code[2])] if pinned else None):
        raise ValueError('producer CPU')
    if t['before']['active_bytes.current']!=288*2**20:
        raise ValueError('unexpected start')
    if pinned or m=='auto':
        r=dict(r,case='fixed_persist')
    return LIB['metrics'](r)


def analyze(root,n,dest,cases,pairs):
    import json
    for p in 'hp':
        for f in (root/'data'/p).glob('28?/rank-*.jsonl'):
            for r in map(json.loads,f.read_text().splitlines()):
                AFF['check'](r['trace'],p,r['rank'])
    LIB['LIB']['LIB']['replay'](dest,root,n,cases,metrics,LIB['layout'])
    LIB['LIB']['paired'](dest,pairs,root=root)


def main(dest):
    pairs=[(d+'_auto',d+'_'+m) for d in ('fixed','rotate') for m in MODES if m.startswith('p0') or m.startswith('p1')]
    pairs+=[(d+'_p00',d+'_'+m) for d in ('fixed','rotate') for m in ('p01','p10','p11')]
    analyze(ROOT,454,dest,CASES,pairs)


if __name__=='__main__':
    main(Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/'reports')
