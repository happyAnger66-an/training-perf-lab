"""Combine independent CUDA Event measurements and profiler launch records."""
from pathlib import Path
from statistics import median
import csv
import json
import math
import sys


def collect(data):
    props = json.loads((data/'resources.json').read_text())
    dev = json.loads((data/'device.json').read_text())
    times = list(map(json.loads,(data/'timing.jsonl').read_text().splitlines()))
    if len(times) != 50:
        raise ValueError("Expected 50 timing groups")
    rows = []
    for m in [1,8,32,64,128,256,512,1024,2048,4096]:
        groups = [x for x in times if x['m']==m]
        if sorted(g['round'] for g in groups) != [1,2,3,4,5]:
            raise ValueError("Incomplete rounds")
        if any(len(g['samples_us']) != 100 or min(g['samples_us'])<=0 for g in groups):
            raise ValueError("Invalid event timings")
        latency = median(median(g['samples_us']) for g in groups)
        trace = json.loads((data/f'activity-{m}.json').read_text())
        primary = [x for x in trace if 'splitKreduce' not in x['kernel']]
        reduce = [x for x in trace if 'splitKreduce' in x['kernel']]
        if len(primary)!=10 or len(reduce) not in (0,10):
            raise ValueError("Inspect new kernel dispatch")
        first = primary[0]
        fields = ['kernel','grid','block','registers per thread','shared memory']
        if any(x[k]!=first[k] for x in primary for k in fields):
            raise ValueError("Multiple primary configurations")
        threads = math.prod(first['block'])
        regs = first['registers per thread']
        shared = first['shared memory']
        blocks = min(props['max_threads_per_multi_processor']//threads,
                     props['regs_per_multiprocessor']//(regs*threads),
                     props['shared_memory_per_multiprocessor']//max(1,shared))
        warps = math.ceil(threads/props['warp_size'])
        max_warps = dev['threads_per_sm']//props['warp_size']
        main_us = sum(x['duration_us'] for x in primary)/10
        red_us = sum(x['duration_us'] for x in reduce)/10
        rows.append(dict(m=m,event_us=latency,tflops=2*m*4096**2/latency/1e6,
                         main_us=main_us,reduce_us=red_us,reduce_pct=100*red_us/(main_us+red_us),
                         grid_blocks=math.prod(first['grid']),threads=threads,regs=regs,
                         shared_bytes=shared,max_blocks_per_sm=blocks,
                         resident_warp_upper_pct=100*blocks*warps/max_warps,
                         kernel=first['kernel']))
    return rows


def render(rows):
    lines=['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 930 560" width="930" height="560" font-family="sans-serif">',
           '<rect width="100%" height="100%" fill="#f8faf9"/>']
    def label(x,y,s,size=16,color='#18344b'):
        lines.append(f'<text x="{x}" y="{y}" font-size="{size}" fill="{color}">{s}</text>')
    label(30,42,'BF16 矩阵乘法   /   输入行数与 Kernel 选择',25)
    label(30,74,'K = N = 4096   ·   左图为独立计时吞吐，右列为归约占所记录 Kernel 总时长的比例',15)
    for x,s in [(30,'M'),(106,'TFLOP/s'),(642,'主网格块数'),(790,'归约占比')]:
        label(x,119,s,15,'#526575')
    for i,row in enumerate(rows):
        y=153+39*i
        label(30,y,row['m'])
        width=435*row['tflops']/max(x['tflops'] for x in rows)
        color='#bc5422' if row['reduce_us'] else '#00766c'
        lines.append(f'<rect x="106" y="{y-15}" width="{width:.2f}" height="17" rx="2" fill="{color}"/>')
        label(116+width,y,round(row['tflops'],1))
        label(665,y,row['grid_blocks'])
        label(795,y,("%.1f%%"%row["reduce_pct"]) if row['reduce_us'] else '—',16,color)
    label(30,542,'橙色表示 Split-K 加独立归约。绿色表示只观察到一个 Kernel。',14)
    return '\n'.join(lines+['</svg>'])


if __name__ == '__main__':
    root = Path(__file__).resolve().parents[1]
    data = Path(sys.argv[1]) if len(sys.argv)>1 else root/'data'
    rows = collect(data)
    dest = data if len(sys.argv)>1 else root/'reports'
    with (dest/'summary.csv').open('w',newline='') as f:
        w = csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        w.writeheader()
        for row in rows:
            w.writerow({k:round(v,4) if isinstance(v,float) else v for k,v in row.items()})
    target = data if len(sys.argv)>1 else root/'figures'
    (target/'dispatch.svg').write_text(render(rows))
