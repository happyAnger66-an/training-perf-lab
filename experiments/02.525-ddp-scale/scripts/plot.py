"""Paired medians and repeat ranges by layout, precision, and timing scope."""
import csv
from pathlib import Path
from statistics import median
import sys


def plot(folder):
    with (folder/'trials.csv').open() as stream:
        rows=list(csv.DictReader(stream))
    out=['<svg xmlns="http://www.w3.org/2000/svg" width="960" height="584" viewBox="0 0 960 584">',
         '<title>H200 gradient compression, four order-balanced trials</title>',
         '<rect width="960" height="584" fill="#f8fafc"/>',
         '<g font-family="Arial, sans-serif" font-size="15" fill="#192c47">']

    def text(x,y,content,attr=''):
        out.append(f'<text x="{x}" y="{y}" {attr}>{content}</text>')

    def line(x,y,x2,y2,color,width=1):
        out.append(f'<path d="M{x} {y} L{x2} {y2}" stroke="{color}" stroke-width="{width}"/>')

    text(24,34,'H200   /   Gradient compression', 'font-size="23" font-weight="bold"')
    text(24,62,'Throughput ratio    ·    circle = median    ·    line = min to max    ·    above 1.0 favors compression')
    specs=[('wire_speed','AllReduce / FP32'),('hook_speed','Hook / FP32'),
           ('vs_fp32','Step / FP32 hook'),('vs_native','Step / native DDP')]
    vals=[float(r[key]) for r in rows if r['mode'] in ('bf16','fp16') and r['trial'] in 'CDEF'
          for key,_ in specs]
    limit=max(2, int(max(vals))+1)
    for n,start in [(1,250),(2,610)]:
        text(start,101,f'{n} × 8 GPUs','font-weight="bold" font-size="19"')
        for tick in range(2*limit+1):
            x=start+240*tick/(2*limit)
            text(x,127,f'{tick/2:.1f}','text-anchor="middle" font-size="13"')
            line(x,136,x,516,'#64758e' if tick==2 else '#dfe6ee',2 if tick==2 else 1)
        for i,(key,title) in enumerate(specs):
            y=173+i*94
            if n==1:
                text(24,y+5,title,'font-weight="bold"')
                if i: line(24,y-46,935,y-46,'#d8e1ea')
            for name,color,dy in [('fp16','#1d56b9',-15),('bf16','#a64313',15)]:
                subset=[float(r[key]) for r in rows if r['mode']==name and int(r['nodes'])==n
                        and r['trial'] in 'CDEF']
                if len(subset)!=4:
                    raise ValueError('incomplete repeat')
                cy=y+dy
                low,center,high=[start+v*240/limit for v in (min(subset),median(subset),max(subset))]
                line(low,cy,high,cy,color,3)
                out.append(f'<circle cx="{center}" cy="{cy}" r="6" fill="{color}" stroke="#fff"/>')
                text(start+255,cy+5,f'{median(subset):.3f}×',f'style="fill:{color}"')
    text(24,549,'●  FP16','style="fill:#1d56b9" font-weight="bold"')
    text(128,549,'●  BF16','style="fill:#a64313" font-weight="bold"')
    text(250,549,'C–F   ·   2048 rows / GPU   ·   28 + 28 + 8 MiB FP32 buckets')
    out.append('</g></svg>')
    (folder/'ratios.svg').write_text('\n'.join(out)+'\n')


if __name__=='__main__':
    plot(Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).resolve().parents[1]/'reports')
