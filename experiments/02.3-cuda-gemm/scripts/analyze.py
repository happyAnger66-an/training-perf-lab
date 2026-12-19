"""Validate the GPU benchmark records and produce CSV. Standard library only."""
import csv
import json
import math
import sys
from pathlib import Path
from statistics import median

NAMES = ('naive','shared16','reg4','tensor16','cublas')
SIZES = (1024,2048,4096)


def summarize(records):
    checks, timing = set(), {}
    devices = 0
    for row in records:
        kind = row['kind']
        if kind == 'device':
            devices += 1
            continue
        m,n,k = row['m'],row['n'],row['k']
        if kind == 'check' and row['elements'] == m*n:
            checks.add((m,n,k))
        elif kind == 'timing' and m == n == k and (m,n,k) in checks:
            key = (n,row['kernel'],row['round'])
            us = row['us']
            if (key in timing or len(us)!=11 or not all(math.isfinite(t) and t>0 for t in us)
                    or row['batch'] != {1024:32,2048:8,4096:4}[n]):
                raise ValueError('Invalid or duplicate timing')
            timing[key] = median(us)
        else:
            raise ValueError('Unknown or unvalidated run')
    required = {(n,v,r) for n in SIZES for v in NAMES for r in range(1,6)}
    if devices!=1 or (128,192,64) not in checks or set(timing)!=required:
        raise ValueError('Incomplete benchmark')
    results = []
    for n in SIZES:
        stats = {v:[timing[n,v,r] for r in range(1,6)] for v in NAMES}
        for name,values in stats.items():
            us = median(values)
            results.append(dict(size=n,version=name,median_us=us,
                tflops=2*n**3/us/1e6,speedup=median(stats['naive'])/us,
                cublas_pct=100*median(stats['cublas'])/us,
                spread_pct=100*(max(values)-min(values))/us))
    return results


if __name__ == '__main__':
    src = Path(sys.argv[1])
    rows = summarize(map(json.loads,src.read_text().splitlines()))
    with src.with_name('summary.csv').open('w', newline='') as f:
        w = csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        w.writeheader()
        w.writerows(rows)
    for row in rows:
        print('{size:4} {version:9} {median_us:9.2f} us {tflops:7.2f} TFLOP/s {speedup:6.2f}x'.format(**row))
