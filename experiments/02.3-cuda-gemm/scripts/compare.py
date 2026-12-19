"""Rebuild the two-run comparison from GPU records, with no plotting dependencies."""
from pathlib import Path
import csv
import json
from math import log10
from analyze import summarize, SIZES

ROOT = Path(__file__).resolve().parents[1]
names = ['V1  Naive','V2  Shared','V3  Register','V4  WMMA','V5  cuBLAS']


def collect():
    runs=[]
    for number in (1,2):
        src = ROOT/'data'/f'run{number}'/'raw.jsonl'
        runs.append(summarize(map(json.loads,src.read_text().splitlines())))
    rows=[]
    for a,b in zip(*runs):
        if (a['size'],a['version']) != (b['size'],b['version']):
            raise ValueError('Mismatched implementations or shapes')
        rows.append(dict(size=a['size'],version=a['version'],run1_us=a['median_us'],
                         run2_us=b['median_us'],run1_tf=a['tflops'],run2_tf=b['tflops'],
                         change_pct=100*(b['tflops']/a['tflops']-1),
                         run1_speedup=a['speedup'],run1_cublas_pct=a['cublas_pct']))
    return rows


def chart(rows):
    def x(t):
        return 183+211*log10(t)
    def text(x,y,s,size=15,color='#294555',anchor='start'):
        return f'<text x="{x}" y="{y}" fill="{color}" text-anchor="{anchor}" font-size="{size}">{s}</text>'
    parts=['<svg xmlns="http://www.w3.org/2000/svg" width="960" height="665" viewBox="0 0 960 665" font-family="sans-serif">',
           '<title>H200 矩阵乘法的 5 种实现，两次复测</title>',
           '<rect width="960" height="665" fill="#fafbf9"/>',
           text(30,42,'H200   /   BF16 GEMM  ·  FP32 accumulation and output',25),
           text(30,74,'CUDA events   ·   log scale   ·   median of five rounds'),
           text(686,74,'● Run 1',16,'#00736c'),text(809,74,'◆ Run 2',16,'#b34018')]
    for v in (1,10,100,1000):
        parts.extend([f'<path d="M{x(v)} 122 V630" stroke="#d6dfdf"/>',text(x(v),111,v,14,anchor='middle')])
    parts.append(text(931,111,'TFLOP/s',14,anchor='end'))
    for i,n in enumerate(SIZES):
        y=142+i*173
        parts.append(text(31,y,f'{n}³',18))
        for j,r in enumerate(row for row in rows if row['size']==n):
            cy=y+24+j*28
            a,b=r['run1_tf'],r['run2_tf']
            parts += [text(31,cy+5,names[j]),f'<path d="M183 {cy} H{x(a)}" stroke="#b6d9d2" stroke-width="4"/>',
                      f'<circle cx="{x(a)}" cy="{cy-3}" r="5" fill="#00736c"/>',
                      f'<path d="M{x(b)} {cy-1} l5 5 -5 5 -5 -5Z" fill="#b34018"/>',
                      text(930,cy+5,f'{a:.1f} / {b:.1f}',14,anchor='end')]
    return '\n'.join(parts+['</svg>'])


if __name__=='__main__':
    rows=collect()
    with (ROOT/'reports/comparison.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n')
        w.writeheader()
        w.writerows(rows)
    (ROOT/'figures/speed.svg').write_text(chart(rows))
    print('Largest absolute change, %:',max(abs(r['change_pct']) for r in rows))
