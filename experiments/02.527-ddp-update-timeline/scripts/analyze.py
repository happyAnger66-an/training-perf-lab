"""Pair identical rank/block/step in archived 02.470 data. Times relative to forward-end."""
from pathlib import Path
from runpy import run_path
from statistics import median
from tempfile import TemporaryDirectory
import json
import math
import sys

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT.parent/'02.470-ddp-hook-controls'
OLD = run_path(str(SOURCE/'scripts/analyze.py'))
write = OLD['LIB']['BASE']['write']


def marks(row, i):
    trace = row['trace']
    g = trace['gpu']
    zero = g['forward'][i]
    buckets = trace['communication'][i]
    OLD['decompose'](buckets, row['buckets'], zero, g['backward'][i])
    cb = max(e[3] for e in buckets) - zero
    boundary = g['backward'][i] - zero
    end = g['end'][i] - zero
    if not 0 <= cb <= boundary <= end < math.inf:
        raise ValueError('invalid device event order')
    return dict(callback=cb, backward=boundary, end=end,
                drain=boundary-cb, update=end-boundary)


def compare(three, one):
    # Positive savings: the three-bucket run reaches the mark earlier.
    delta = {key:one[key]-three[key] for key in one}
    if not math.isclose(delta['callback']+delta['drain']+delta['update'],
                        delta['end'], abs_tol=1e-6):
        raise ValueError('time conservation')
    return delta


def count(group):
    earlier = [d for d in group if d['callback'] > 0]
    return dict(pairs=len(group), early_callback=len(earlier),
                early_backward_given_callback=sum(d['backward']>0 for d in earlier),
                early_end_given_callback=sum(d['end']>0 for d in earlier),
                later_end_given_callback=sum(d['end']<0 for d in earlier),
                median_end_saving_us=median(d['end'] for d in group))


def replay(dest):
    # Reuse the original validation of hashes, rank membership, order, shape,
    # update reference and per-stream event ordering. Do not edit source reports.
    with TemporaryDirectory() as check:
        OLD['main'](Path(check))
    dest.mkdir(exist_ok=True, parents=True)
    samples, blocks, summary, example = [], [], [], []
    for platform in 'hp':
        start = len(samples)
        for trial in 'AB':
            folder = SOURCE/'data'/platform/('28'+trial)
            groups = [[] for _ in range(7)]
            for rank in range(16):
                lines = (folder/f'rank-{rank:02}.jsonl').read_text().splitlines()
                by_key = {(r['rep'],r['case']):r for r in map(json.loads,lines)}
                for rep, group in enumerate(groups):
                    pair = [by_key[rep,f'v{cap}_e001'] for cap in (25,64)]
                    if pair[0]['schedule'] != pair[1]['schedule']:
                        raise ValueError('different data')
                    for i in range(1,12):
                        both = [marks(r,i) for r in pair]
                        delta = compare(*both)
                        key = dict(platform=platform,trial=trial,rep=rep,rank=rank,step=i+1)
                        samples.append(dict(**key,**delta))
                        group.append(delta)
                        if (platform,trial,rep,rank,i+1)==('h','A',0,1,3):
                            for row,m in zip(pair,both):
                                t = row['trace']
                                zero = t['gpu']['forward'][i]
                                for j,n,a,b in t['communication'][i]:
                                    example.append(dict(**key,cap=row['cap'],bucket=j+1,
                                                        MiB=n//2**20,ready=a-zero,done=b-zero,**m))
            for rep,group in enumerate(groups):
                blocks.append(dict(platform=platform,trial=trial,rep=rep,**count(group)))
        subset = samples[start:]
        if len(subset)!=2464:
            raise ValueError('missing pairs')
        summary.append(dict(platform=platform,**count(subset)))
    for name, data in [('example',example),('blocks',blocks),('summary',summary)]:
        write(dest/(name+'.csv'),data)
    return example


if __name__=='__main__':
    replay(Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/'reports')
