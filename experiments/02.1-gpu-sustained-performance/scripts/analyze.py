"""Validate the 02.1 data and regenerate summary tables and four SVG figures."""
import csv
import json
import math
from pathlib import Path
from statistics import median, mean
from itertools import groupby
from bisect import bisect_left
import sys

ROOT = Path(__file__).resolve().parents[1]
SIZES = [4096, 8192, 16384]
COLORS = ['#00766c','#3155ae','#c04a18']


def load(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def rate(rows):
    return sum(2 * x['n']**3 * x['count'] for x in rows) / (1e9 * sum(x['ms'] for x in rows))


def summarize(windows, sensors, seconds=120, rounds=3):
    times = [s['t'] for s in sensors]
    if not times or any(a >= b for a,b in zip(times,times[1:])):
        raise ValueError('Invalid telemetry timestamps')
    if any(a['end'] > b['t'] for a,b in zip(windows, windows[1:])):
        raise ValueError('Overlapping measurement windows')
    expected = [(i+1,n) for i in range(rounds) for n in SIZES[i%3:]+SIZES[:i%3]]
    summary, plots = [], {}
    for key, block in groupby(windows, lambda x: (x['round'],x['n'])):
        rows = list(block)
        r,n = key
        if not expected or key != expected.pop(0):
            raise ValueError(f'Unexpected ordering {key}')
        for row in rows:
            if not (row['end'] > row['t'] and row['ms'] > 0 and
                    row['count'] == 512 // (n//4096)**3 and
                    math.isclose(rate([row]), row['tflops'])):
                raise ValueError('Bad window')
        start, end = rows[0]['t'], rows[-1]['end']
        if end-start < seconds or end-start > seconds+1:
            raise ValueError('Duration out of range')
        points = sensors[bisect_left(times,start):bisect_left(times,end)]
        if len(points) < seconds*8:
            raise ValueError('Missing telemetry')
        if any(p['mask'] is None for p in points):
            raise ValueError('Clock event telemetry unavailable')
        def window(a,b):
            return [x for x in rows if a <= (x['t']+x['end'])/2-start < b]
        steady = window(10,seconds)
        stable = [p for p in points if 10 <= p['t']-start < seconds]
        def fraction(mask):
            return 100*mean(bool(p['mask'] & mask) for p in stable)
        summary.append(dict(round=r,n=n,seconds=end-start,windows=len(rows),
                            samples=len(points),first_block=rate(rows[:1]),
                            first_second=rate(window(0,1)),steady=rate(steady),
                            last_10s=rate(window(seconds-10,seconds)),
                            overall=rate(rows),wall=2*n**3*sum(x['count'] for x in rows)/(end-start)/1e12,
                            sm_mhz=mean(p['sm'] for p in stable),mem_mhz=mean(p['mem'] for p in stable),
                            gpu_pct=mean(p['gpu'] for p in stable),watts=mean(p['watts'] for p in stable),
                            peak_c=max(p['temp'] for p in points),power_pct=fraction(4),
                            thermal_pct=fraction(32|64),brake_pct=fraction(128)))
        def bucket(i):
            group = [p for p in points if i <= p['t']-start < i+1]
            return [rate(window(i,i+1))] + [mean(p[k] for p in group) for k in ('watts','sm','temp')]
        plots[key] = [bucket(i) for i in range(int(seconds))]
    if expected:
        raise ValueError('Incomplete run')
    return summary, plots


def write_csv(path, rows):
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n')
        w.writeheader()
        for row in rows:
            w.writerow({k:round(v,5) if isinstance(v,float) else v for k,v in row.items()})


def main():
    root = Path(sys.argv[1]) if len(sys.argv)>1 else ROOT
    data = root/'data'
    device=json.loads((data/'device.json').read_text())
    if (device['seconds'],device['rounds']) != (120,3):
        raise ValueError('Expected three 120-second rounds')
    sensors=load(data/'telemetry.jsonl')
    windows=load(data/'windows.jsonl')
    rows,plots=summarize(windows,sensors)
    (root/'figures').mkdir(exist_ok=True)
    (root/'reports').mkdir(exist_ok=True)
    write_csv(root/'reports/summary.csv',rows)
    print('Windows, telemetry, maximum sample gap (s):',len(windows),len(sensors),
          max(b['t']-a['t'] for a,b in zip(sensors,sensors[1:])))
    for n in SIZES:
        group=[x for x in rows if x['n']==n]
        print(n,{k:round(median(p[k] for p in group),2) for k in group[0]})
    from charts import draw
    draw(root/'figures',rows,plots)


if __name__ == '__main__':
    main()
