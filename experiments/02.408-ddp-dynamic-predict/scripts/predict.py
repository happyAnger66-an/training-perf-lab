"""Predict a mixed 12-step window from uniform eight-pair calibrations."""
from pathlib import Path
from statistics import mean
import csv

ROOT=Path(__file__).resolve().parents[1]
SIZES=(4096,4224,4352,4480,5120,7168)


def lookup(n,policy):
    if n==4096:
        return 'even_oracle'
    threshold={'direct':4097,'local':8193,'budget':4480,'large':5120}[policy]
    return f'{n}_'+('direct' if n>=threshold else 'local')


def predict(table,case):
    pattern,policy=case.split('_')
    assert pattern in ('aligned','rotating')
    steps=[]
    for i in range(12):
        costs=[table[lookup(SIZES[(i+(0 if pattern=='aligned' else j))%6],policy)] for j in range(8)]
        steps.append(costs)
    return mean(map(mean,steps)),mean(map(max,steps))


def calibrate(pl):
    with (ROOT.parent/'02.403-ddp-cross-sweep/reports/summary.csv').open() as f:
        rows=[r for r in csv.DictReader(f) if r['platform']==pl]
    if len(rows)!=34:
        raise ValueError('missing calibration')
    return {c:mean(float(r['step_us']) for r in rows if r['case']==c) for c in {r['case'] for r in rows}}
