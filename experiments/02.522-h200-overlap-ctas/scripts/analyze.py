"""Replay historical overlap budgets or compare complete fresh CTA sweeps."""
import argparse
import csv
import json
from pathlib import Path
from runpy import run_path
from statistics import median

ROOT = Path(__file__).resolve().parents[1]
OLD = ROOT.parent / '02.319-communication-gemm'
BENCH = run_path(str(OLD / 'scripts/analyze.py'))
LIB = BENCH['BASE']
TOPO = run_path(str(ROOT.parent / '02.314-h200-topology/scripts/analyze.py'))
MODES = ('base', 'max4', 'max8', 'max16')


def preflight(data):
    folder = data / 'topology'
    for row in TOPO['rows'](folder):
        meta = json.loads((folder / (row['role']+'.json')).read_text())
        if (row['nv18_pairs'] != 28 or row['active_ports'] != 8
                or meta['nccl'] != [2,30,7] or meta['torch'] != '2.14.1+cu130'
                or meta['cuda_build'] != '13.0'
                or any(g['compute_cap'] != '9.0' for g in meta['gpus'])):
            raise ValueError('check allocation topology and SDK before comparison')


def check_node(folder, node, mode):
    if (folder/f'sdk-{8*node}.txt').read_text().strip() != '2.14.1+cu130 13.0':
        raise ValueError('SDK mismatch')
    settings = ['NCCL_SOCKET_IFNAME=eth0']
    if mode != 'base':
        settings.insert(0,'NCCL_MAX_CTAS='+mode[3:])
    if (folder/f'settings-{node}.txt').read_text().splitlines() != settings:
        raise ValueError('settings mismatch')
    phases = ['idle1','idle2','before','after']
    if (folder/f'process-count-{node}.csv').read_text().splitlines() != [p+',0' for p in phases]:
        raise ValueError('process gate failed')
    for phase in phases:
        with (folder/f'{phase}-{node}.csv').open() as stream:
            rows = list(csv.reader(stream,skipinitialspace=True))
        if len(rows)!=8 or any(len(r)!=4 or int(r[0])!=i or r[1]!='NVIDIA L20X'
                              or not 0<=float(r[2])<=128 or float(r[3])!=0
                              for i,r in enumerate(rows)):
            raise ValueError('idle gate failed')


def summarize(rows):
    result = BENCH['summarize'](rows)
    result['margin_us'] = median(r['serial']/1.03-r['concurrent'] for r in rows)
    return result


def compare(base, test):
    ratios = [min(b['serial'],b['concurrent'])/c['concurrent']
              for b,c in zip(base,test,strict=True)]
    if len(ratios)!=2:
        raise ValueError('two independent runs required')
    return dict(default_A_us=min(base[0]['serial'],base[0]['concurrent']),
                default_B_us=min(base[1]['serial'],base[1]['concurrent']),
                capped_A_us=test[0]['concurrent'],capped_B_us=test[1]['concurrent'],
                speed_A=ratios[0],speed_B=ratios[1],
                candidate=int(min(ratios)>1.03 and all(r['gate'] for r in test)))


def replay(data, dest, historical=False):
    if not historical:
        preflight(data)
    modes = ('base',) if historical else MODES
    summary, comparisons = [], []
    for nodes in (1,2):
        groups = {}
        for mode in modes:
            for trial in 'AB':
                tag = f'{nodes}8' + ('' if historical else mode) + trial
                folder = data/tag
                rows = list(BENCH['process'](folder,'h',nodes,trial))
                if not historical:
                    for j in range(nodes):
                        check_node(folder,j,mode)
                for repeat,mib in BENCH['CASES']:
                    group = [r for r in rows if (r['repeat'],r['MiB'])==(repeat,mib)]
                    result = summarize(group)
                    groups[mode,trial,repeat,mib] = result
                    summary.append(dict(nodes=nodes,local=8,mode=mode,trial=trial,
                                        repeat=repeat,MiB=mib,**result))
        for mode in modes[1:]:
            for repeat,mib in BENCH['CASES']:
                base = [groups['base',t,repeat,mib] for t in 'AB']
                test = [groups[mode,t,repeat,mib] for t in 'AB']
                comparisons.append(dict(nodes=nodes,local=8,mode=mode,repeat=repeat,MiB=mib,
                                        **compare(base,test)))
    dest.mkdir(parents=True,exist_ok=True)
    LIB['write'](dest/('historical.csv' if historical else 'sweep.csv'),summary)
    if comparisons:
        LIB['write'](dest/'candidates.csv',comparisons)


if __name__=='__main__':
    p = argparse.ArgumentParser()
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument('--historical',action='store_true')
    mode.add_argument('--preflight',type=Path)
    mode.add_argument('--data',type=Path)
    p.add_argument('--dest',type=Path,default=ROOT/'reports')
    args = p.parse_args()
    if args.preflight:
        preflight(args.preflight)
    elif args.historical:
        replay(OLD/'data/h',args.dest,True)
    else:
        replay(args.data,args.dest)
