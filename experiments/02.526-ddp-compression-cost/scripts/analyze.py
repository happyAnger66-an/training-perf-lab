"""Check all cards and replay paired speedups. Comparisons never sum isolated timings."""
import argparse
import csv
import json
import math
from pathlib import Path
from runpy import run_path
from statistics import median

ROOT = Path(__file__).resolve().parents[1]
SPEC = run_path(str(ROOT/'scripts/spec.py'))
GATE = run_path(str(ROOT.parent/'02.520-idle-collectives/scripts/analyze.py'))
LIB = GATE['LIB']
TOPO = run_path(str(ROOT.parent/'02.314-h200-topology/scripts/analyze.py'))
PAIRS = {
    'cast': ('micro_cast_new', 'micro_cast_reuse'),
    'wire': ('micro_sum32', 'micro_sum16'),
    'dynamic_hook': ('micro_fp32', 'micro_dynamic'),
    'reuse_hook': ('micro_fp32', 'micro_reuse'),
    'buffer_hook': ('micro_dynamic', 'micro_reuse'),
    'buffer_step': ('step_dynamic', 'step_reuse'),
    'early_dynamic': ('step_post_dynamic','step_dynamic'),
    'early_reuse': ('step_post_reuse','step_reuse'),
    'dynamic_native': ('step_native','step_dynamic'),
    'reuse_native': ('step_native','step_reuse'),
}


def validate(row, trial, rank, width, version):
    _, modes, micro = SPEC['order'](trial)
    if (row['trial'],row['rank'],row['world'],row['width'],row['torch']) != (trial,rank,16,width,version):
        raise ValueError('trial metadata')
    if row['buckets'] != SPEC['sizes'](width):
        raise ValueError('wrong buckets')
    if list(row['step']) != modes or tuple(row['micro']) != micro:
        raise ValueError('unbalanced order')
    if (set(row['equal']) != set(modes)-{'native','fp32'} or row['equal']['dynamic'] is not True
            or not all(type(v) is bool for v in row['equal'].values())):
        raise ValueError('invalid comparison flags')
    for m in modes:
        if row['cache_bytes'][m] != (sum(row['buckets'])//2 if 'reuse' in m else 0):
            raise ValueError('unexpected cache size')
        if not 0 <= row['update_pct'][m] < math.inf or (m=='native' and row['update_pct'][m]):
            raise ValueError('invalid update')
    for label in ('step','micro'):
        for values in row[label].values():
            if len(values)!=7 or not all(0<v<math.inf for v in values):
                raise ValueError('missing or invalid window')


def window(rows, group, key):
    windows = zip(*(r[group][key] for r in rows), strict=True)
    return median(max(w) for w in windows)


def check_folder(folder):
    route = LIB['verify_state'](folder,'h',2,8)
    if 'GDRDMA' not in route.split(','):
        raise ValueError('check inter-node route')
    for i in range(2):
        if (folder/f'process-count-{i}.csv').read_text().splitlines()!=[s+',0' for s in GATE['LABELS']]:
            raise ValueError('busy host')
        for s in GATE['LABELS']:
            with (folder/f'{s}-{i}.csv').open() as f:
                GATE['idle'](list(csv.reader(f,skipinitialspace=True)),'h')

def read(data, t, version):
    folder = data/t
    check_folder(folder)
    widths,_,_ = SPEC['order'](t)
    groups = {w:[] for w in widths}
    for rank in range(16):
        lines = (folder/f'rank-{rank:02}.jsonl').read_text().splitlines()
        for width,line in zip(widths, lines, strict=True):
            row = json.loads(line)
            validate(row,t,rank,width,version)
            groups[width].append(row)
    for width,rows in groups.items():
        rec = dict(trial=t,width=width,MiB=sum(SPEC['sizes'](width))//2**20)
        for label,names in [('step',SPEC['MODES']),('micro',SPEC['MICRO'])]:
            for name in names:
                rec[label+'_'+name] = window(rows,label,name)
        rec['max_update_pct'] = max(r['update_pct'][m] for r in rows for m in r['equal'])
        for m in ('reuse','post_dynamic','post_reuse'):
            rec['matching_ranks_'+m] = sum(r['equal'][m] for r in rows)
        for metric,(base,target) in PAIRS.items():
            rec[metric] = rec[base]/rec[target]
        yield rec


def summarize(rows):
    timings, ratios = [], []
    for size in (16,64,256):
        group = [r for r in rows if r['MiB']==size]
        if sorted(r['trial'] for r in group)!=list(SPEC['TRIALS']):
            raise ValueError('incomplete trials')
        timings.append(dict(MiB=size,**{k:median(r[k] for r in group)
            for k in group[0] if k.startswith(('micro_','step_'))},
            max_update_pct=max(r['max_update_pct'] for r in group)))
        for metric,(base,target) in PAIRS.items():
            vals = [r[metric] for r in group]
            wins = sum(v>1 for v in vals)
            ratios.append(dict(MiB=size,metric=metric,base=base,target=target,
                               speed=median(vals),low=min(vals),high=max(vals),wins=wins,
                               candidate=int(median(vals)>=1.03 and wins>=5) if metric.endswith('_native') else ''))
    return timings,ratios


def correctness(data,version):
    comparisons = ('fp32','compression','buffer','post_buffer','schedule','schedule_reuse')
    fields = ('changed','max_abs','relative_pct')
    for trial in 'AB':
        folder = data/'validation'/trial
        check_folder(folder)
        widths = SPEC['order'](trial)[0]
        records = {w:[] for w in widths}
        for rank in range(16):
            lines = (folder/f'rank-{rank:02}.jsonl').read_text().splitlines()
            for w,line in zip(widths,lines,strict=True):
                r = json.loads(line)
                if (r['trial'],r['rank'],r['width'],r['torch'],r['world']) != (trial,rank,w,version,16):
                    raise ValueError('invalid numerical replay metadata')
                diffs = r['diffs']
                if set(diffs)!=set(comparisons):
                    raise ValueError('missing comparison')
                for vals in diffs.values():
                    if (set(vals)!=set(fields) or not all(0<=v<math.inf for v in vals.values())
                            or not isinstance(vals['changed'],int) or vals['changed']>16*w*w
                            or len({v>0 for v in vals.values()})!=1):
                        raise ValueError('invalid numerical replay metrics')
                records[w].append(diffs)
        for w in widths:
            for k in comparisons:
                yield dict(trial=trial,MiB=sum(SPEC['sizes'](w))//2**20,pair=k,elements=16*w*w,
                           **{field:max(row[k][field] for row in records[w]) for field in fields})


def replay(data, dest):
    topology = TOPO['rows'](data/'topology')
    versions = set()
    for node in topology:
        meta = json.loads((data/'topology'/(node['role']+'.json')).read_text())
        if (node['nv18_pairs']!=28 or node['active_ports']!=8 or node['rated_GB_s']!=200
                or any(g['compute_cap']!='9.0' for g in meta['gpus'])):
            raise ValueError('unexpected topology')
        versions.add((meta['torch'],meta['cuda_build'],tuple(meta['nccl'])))
    if len(versions)!=1:
        raise ValueError('mixed SDK')
    rows = [r for t in SPEC['TRIALS'] for r in read(data,t,next(iter(versions))[0])]
    timings,ratios = summarize(rows)
    checks = list(correctness(data,next(iter(versions))[0]))
    dest.mkdir(exist_ok=True,parents=True)
    # Preserve small nonzero differences below the generic CSV writer's precision.
    with (dest/'validation.csv').open('w') as f:
        writer = csv.DictWriter(f,list(checks[0]),lineterminator='\n')
        writer.writeheader()
        writer.writerows(checks)
    for name,items in [('topology',topology),('trials',rows),('timings_us',timings),('summary',ratios)]:
        LIB['write'](dest/(name+'.csv'),items)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=ROOT/'data')
    parser.add_argument('dest', type=Path, nargs='?', default=ROOT/'reports')
    args = parser.parse_args()
    replay(args.data,args.dest)
