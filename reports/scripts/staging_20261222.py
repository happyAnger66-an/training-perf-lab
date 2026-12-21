"""Plot measured training time relative to cached host shards, experiment 02.424."""
from pathlib import Path
import csv

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'reports/staging-20261222.svg'


def render():
    with (ROOT/'experiments/02.424-ddp-staging-sides/reports/scaling.csv').open() as f:
        rows=list(csv.DictReader(f))
    lines=['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 960 474" role="img">',
           '<title>重卡实时准备数据的张数与整步耗时倍数</title>',
           '<rect width="960" height="474" fill="#fafbfd"/>',
           '<g font-family="sans-serif" fill="#1a3045" font-size="15">']
    def label(x,y,s,extra=''):
        lines.append(f'<text x="{x}" y="{y}" {extra}>{s}</text>')
    label(42,39,'保持传输量不变，逐张增加 CPU 实时复制', 'font-size="23" font-weight="bold"')
    label(42,68,'双机 16 卡 · 每张重卡每步复制 42 MiB · 纵轴为相对提前锁页常驻的耗时倍数，越低越好')
    def y(v):
        return round(366-144*(v-1),2)
    for i in range(5):
        val=1+i*.4
        yy=y(val)
        lines.append(f'<path d="M92 {yy}H819" stroke="#c1ccd7" fill="none"/>')
        label(42,yy+5,f'{val:.1f}×')
    ticks=[0,1,2,4,6,8]
    for n in ticks:
        label(92+n*90,392,n,'text-anchor="middle"')
    for p,color,title in [('h','#254db1','H200'),('p','#a34217','PPU')]:
        for t in 'AB':
            points={int(r['senders']):float(r['slowdown']) for r in rows
                    if r['platform']==p and r['trial']==t and r['receivers']=='0'
                    and r['case']!='heavy_loader'}
            assert sorted(points)==ticks and points[0]==1
            loc=' '.join(f'{92+n*90},{y(points[n])}' for n in ticks)
            dash='stroke-dasharray="7 4"' if t=='B' else ''
            lines.append(f'<polyline points="{loc}" fill="none" stroke="{color}" stroke-width="2.5" {dash}/>')
            for n in ticks:
                fill=color if t=='A' else '#fafbfd'
                x,yy=92+n*90,y(points[n])
                lines.append(f'<circle cx="{x}" cy="{yy}" r="4" fill="{fill}" stroke="{color}" stroke-width="2"><title>{title} {t} · {n} 张 · {points[n]:.3f}×</title></circle>')
            label(830,y(points[8])+5,f'{title} {t}  {points[8]:.2f}×',f'fill="{color}"')
    label(450,424,'每步实时准备分片的重卡数量（张）','text-anchor="middle"')
    label(42,455,'实线 A 和虚线 B 为独立种子。每点取 7 个配对块的中位数，折线仅连接实测点。','font-size="14"')
    return '\n'.join(lines+['</g></svg>',''])


if __name__=='__main__':
    OUT.write_text(render())
