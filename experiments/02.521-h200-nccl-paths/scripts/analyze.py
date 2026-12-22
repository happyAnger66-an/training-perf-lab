"""Replay clean groups using the 02.316 timing model. Do not pool debug runs."""
import csv
import json
from pathlib import Path
from runpy import run_path
from statistics import median
import sys

ROOT = Path(__file__).resolve().parents[1]
LIB = run_path(str(ROOT.parent / '02.316-multinode/scripts/analyze.py'))
TOPO = run_path(str(ROOT.parent / '02.314-h200-topology/scripts/analyze.py'))
IDLE = run_path(str(ROOT.parent / '02.520-idle-collectives/scripts/analyze.py'))['idle']
PHASES = ('idle1', 'idle2', 'before', 'after')
BASE = ['18base', '21base', '24base', '28base']
NET = ['21h1'] + ['28'+mode for mode in 'h1 h2 h4 h8 q2 q4 q8 c0 c1'.split()]


def settings(mode):
    cfg = dict(NCCL_SOCKET_IFNAME='eth0')
    if mode == 'diag':
        cfg.update(NCCL_DEBUG='INFO', NCCL_DEBUG_SUBSYS='INIT,NET,GRAPH,ENV')
    elif mode.startswith('h'):
        cfg['NCCL_IB_HCA'] = '=' + ','.join(f'mlx5_{i}:1' for i in range(int(mode[1:])))
    elif mode.startswith(('q','c')):
        key = 'NCCL_CROSS_NIC' if mode.startswith('c') else 'NCCL_IB_QPS_PER_CONNECTION'
        cfg[key] = mode[1:]
    elif mode in ('ring','tree','nvls'):
        cfg['NCCL_ALGO'] = mode.upper()
    elif mode in ('simple','ll','ll128'):
        cfg['NCCL_PROTO'] = mode.upper()
    elif mode.startswith(('max','min')):
        cfg['NCCL_'+mode[:3].upper()+'_CTAS'] = mode[3:]
    elif mode != 'base':
        raise ValueError(mode)
    return sorted(f'{k}={v}' for k,v in cfg.items())


def check_node(folder, node, mode, cards):
    def read(name, ext='csv'):
        return (folder / f'{name}-{node}.{ext}').read_text().splitlines()

    if read('process-count') != [phase+',0' for phase in PHASES]:
        raise ValueError('missing idle checks')
    if read('settings','txt') != settings(mode):
        raise ValueError('wrong settings')
    if folder.name in ('28auditA','28auditB'):
        # The dedicated audit entry point only records timers and counters.
        role = ('master','worker')[node]
        meta = json.loads((ROOT/'topology'/(role+'.json')).read_text())
        if (meta['torch'],meta['cuda_build'],meta['slots']) != ('2.14.1+cu130','13.0',8):
            raise ValueError('unexpected allocation SDK')
    elif (folder / f'sdk-{node*cards}.txt').read_text().strip() != '2.14.1+cu130 13.0 8':
        raise ValueError('unexpected SDK')
    peak = max(IDLE(list(csv.reader(read(label), skipinitialspace=True)), 'h') for label in PHASES)
    pre, post = [list(csv.reader(read(label+'-counters'))) for label in ('pre','post')]
    if len(pre) != 8:
        raise ValueError('port count')
    for i, (a, b) in enumerate(zip(pre, post, strict=True)):
        if a[0] != b[0] or a[0] != f'mlx5_{i}':
            raise ValueError('port order')
        tx, rx = [(int(y)-int(x))*4/1e9 if x.isdigit() and y.isdigit() and int(y)>=int(x)
                  else 'NA' for x,y in zip(a[1:], b[1:], strict=True)]
        yield dict(tag=folder.name,node=node,port=i,tx_GB=tx,rx_GB=rx,
                   idle_samples_per_card=4,peak_idle_MiB=peak)


def replay(dest, groups):
    dest.mkdir(parents=True, exist_ok=True)
    topo = TOPO['rows'](ROOT/'topology')
    for row in topo:
        meta = json.loads((ROOT/'topology'/(row['role']+'.json')).read_text())
        if (row['nv18_pairs']!=28 or row['active_ports']!=8 or meta['nccl']!=[2,30,7]
                or any(g['compute_cap']!='9.0' for g in meta['gpus'])):
            raise ValueError('unexpected topology')
    LIB['write'](dest/'topology.csv', topo)
    samples, ports, pairs, index = [], [], [], {}
    for group in ['28diag']+groups:
        nodes, cards, mode = int(group[0]), int(group[1]), group[2:]
        for trial in ('A' if mode=='diag' else 'AB'):
            folder = ROOT/'data'/(group+trial)
            records = list(LIB['process'](folder,'h',nodes,cards,trial))
            if mode=='diag' and records[0]['backend']!='GDRDMA,IB':
                raise ValueError('unexpected diagnostic route')
            for j in range(nodes):
                ports.extend(check_node(folder,j,mode,cards))
            order = [(op,m) for op in ('all_reduce','all_gather','all_to_all','reduce_scatter')
                     for m in LIB['SIZES']]
            for rank in range(nodes*cards):
                rows = map(json.loads, (folder/f'rank-{rank:02}.jsonl').read_text().splitlines())
                if [(r['case'],r['mib']) for r in rows] != (order if trial=='A' else order[::-1]):
                    raise ValueError('case order')
            for r in records:
                samples.append(dict(tag=folder.name,**r))
                index[group,trial,r['op'],r['MiB']] = r
        if mode=='diag':
            continue
        for r in records:
            op, size = r['op'], r['MiB']
            a,b = [index[group,t,op,size] for t in 'AB']
            us = median([a['us'], b['us']])
            ba,bb = [index[group[:2]+'base',t,op,size] for t in 'AB']
            pairs.append(dict(group=group,nodes=nodes,local=cards,op=op,MiB=size,
                              A=a['alg_GBs'],B=b['alg_GBs'],GBs=size*2**20/us/1000,
                              vs_base_pct=100*(median([ba['us'],bb['us']])/us-1),
                              both_faster=a['us']<ba['us'] and b['us']<bb['us'],
                              max_p90_us=max(a['p90'],b['p90'])))
    for name,rows in [('windows',samples),('ports',ports),('pairs',pairs),
                      ('large',[r for r in pairs if r['MiB']==256])]:
        LIB['write'](dest/(name+'.csv'),rows)


if __name__=='__main__':
    replay(Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/'reports',
           BASE + ([] if '--base' in sys.argv else NET))
