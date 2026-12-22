"""Audit complete six-group DDP sweeps and compute paired weak scaling."""
import json
from pathlib import Path
from runpy import run_path
from statistics import median
import argparse

ROOT=Path(__file__).resolve().parents[1]
BENCH=run_path(str(ROOT.parent/'02.524-ddp-wire-precision/scripts/analyze.py'))
TOPO=run_path(str(ROOT.parent/'02.314-h200-topology/scripts/analyze.py'))
TRIALS='ABCDEF'
REPEATS='CDEF'
MODES=BENCH['MODES']


def inspect(folder,nodes,trial,version):
    group=BENCH['trial'](folder,trial,'h',nodes)
    transport=(folder/'transport.txt').read_text().strip()
    if nodes>1 and 'GDRDMA' not in transport.split(','):
        raise ValueError('check inter-node route before comparison')
    rows={mode:[] for mode in MODES}
    for rank in range(8*nodes):
        for line in (folder/f'rank-{rank:02}.jsonl').read_text().splitlines():
            r=json.loads(line)
            if r['torch']!=version or r['buckets']!=[28*2**20,28*2**20,8*2**20]:
                raise ValueError('SDK or buckets changed')
            rows[r['mode']].append(r['step_us'])
    for mode,r in group.items():
        slow=[max(window) for window in zip(*rows[mode],strict=True)]
        r['worst_us']=max(slow)
        r['rows_s']=r['world']*2048*1e6/r['step_us']
        r['nodes']=nodes
        r['transport_log']=transport
    return group


def compare(n,mode,groups):
    runs=[groups[n,t][mode] for t in REPEATS]
    initial=[groups[n,t][mode] for t in 'AB']
    record=dict(nodes=n,world=n*8,mode=mode)
    for k in ('wire_us','hook_us','step_us','rows_s','wire_speed','hook_speed','vs_native','vs_fp32'):
        record[k]=median(r[k] for r in runs) if runs[0][k]!='' else ''
    # Per-rank work is fixed. Compare the same trial and same hook across scales.
    record['weak_eff_pct']=100*median(groups[1,t][mode]['step_us']/groups[n,t][mode]['step_us']
                                      for t in REPEATS)
    for k in ('grad_pct','update_pct','zero_pct','worst_us'):
        record['max_'+k]=max(r[k] for r in runs)
    record['vs_native_min']=min(r['vs_native'] for r in runs)
    record['vs_native_max']=max(r['vs_native'] for r in runs)
    record['wins']=sum(r['vs_native']>1 for r in runs)
    record['AB_candidate']=int(all(min(r['vs_native'],r['vs_fp32'])>1.03 for r in initial))
    return record


def replay(data,dest):
    topology=TOPO['rows'](data/'topology')
    versions=set()
    for node in topology:
        meta=json.loads((data/'topology'/(node['role']+'.json')).read_text())
        versions.add((meta['torch'],meta['cuda_build'],tuple(meta['nccl'])))
        if (node['active_ports']!=8 or node['nv18_pairs']!=28 or
                any(g['compute_cap']!='9.0' for g in meta['gpus'])):
            raise ValueError('unexpected topology')
    if len(versions)!=1:
        raise ValueError('mixed SDK')
    version=next(iter(versions))[0]
    groups={(n,t):inspect(data/f'n{n}'/t,n,t,version) for n in (1,2) for t in TRIALS}
    summary=[compare(n,m,groups) for n in (1,2) for m in MODES]
    dest.mkdir(exist_ok=True,parents=True)
    write=BENCH['LIB']['write']
    write(dest/'topology.csv',topology)
    write(dest/'trials.csv',[r for group in groups.values() for r in group.values()])
    write(dest/'summary.csv',summary)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('dest', type=Path, nargs='?', default=ROOT/'reports')
    parser.add_argument('--data', type=Path, default=ROOT/'data')
    args=parser.parse_args()
    replay(args.data,args.dest)
