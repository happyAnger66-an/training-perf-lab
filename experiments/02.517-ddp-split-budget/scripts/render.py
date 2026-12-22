"""Paired plots with a common K axis, directly from the two-seed replay."""
from pathlib import Path
import csv

ROOT=Path(__file__).resolve().parents[1]


def render():
    with (ROOT/'reports/points.csv').open() as f:
        rows=list(csv.DictReader(f))
    ink='#102d48'
    muted='#40576e'
    colors={'h':'#2450ad','p':'#b3471e'}
    svg=['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1040 535" role="img" aria-labelledby="title">',
         '<title id="title">每卡拆成二至八个微批时，显存增量与每步耗时的权衡</title>',
         '<rect width="1040" height="535" fill="#f7f9fc"/>',
         '<g font-family="Noto Sans CJK SC, Microsoft YaHei, sans-serif">']

    def label(x,y,t,size=15,color=ink,anchor='start',weight=400):
        svg.append(f'<text x="{x}" y="{y}" font-size="{size}" fill="{color}" text-anchor="{anchor}" font-weight="{weight}">{t}</text>')

    label(28,41,'拆成几段才能装下？多拆一段要花多久？',25,weight=700)
    label(28,76,'双机 16 卡，每卡 4096 行。只有窗口第一个微批与每次更新的最后一个微批同步。',16,muted)
    for x,p,name in [(762,'h','H200'),(864,'p','ZW-M890P')]:
        svg.append(f'<circle cx="{x}" cy="33" r="6" fill="{colors[p]}"/>')
        label(x+13,39,name,16,colors[p])
    for offset,key,title in [(0,'worst','最大额外分配 (MiB)'),(508,'wall','每步耗时 (ms)')]:
        label(offset+36,123,title,18,weight=600)
        def val(r):
            return float(r[key])/(1000 if key=='wall' else 1)
        step=25 if key=='worst' else 5
        lo=100 if key=='worst' else 0
        hi=(int(max(val(r) for r in rows)/step)+1)*step
        def xy(k,v):
            return (offset+83+63*(k-2),413-(v-lo)*251/(hi-lo))
        for n in range(lo,hi+1,step):
            x,y=xy(2,n)
            label(x-12,y+5,n,14,muted,'end')
            svg.append(f'<path d="M{x} {y}h390" stroke="#ccd8e5"/>')
        for k in range(2,9):
            label(xy(k,lo)[0],437,k,15,muted,'middle')
        label(offset+270,464,'微批数 K',16,muted,'middle')
        for p in 'hp':
            points=[xy(int(r['k']),val(r)) for r in rows if r['p']==p]
            coords=' '.join(f'{x},{y:.2f}' for x,y in points)
            dash=' stroke-dasharray="5 4"' if p=='p' else ''
            svg.append(f'<polyline points="{coords}" stroke="{colors[p]}" stroke-width="2.6" fill="none"{dash}/>')
            for x,y in points:
                radius=6 if p=='h' else 3.4
                svg.append(f'<circle cx="{x}" cy="{y}" r="{radius}" fill="{colors[p]}" stroke="white"/>')
    label(28,506,'每点取两种子中较大的显存增量峰值和较慢的每步耗时中位数。连线只用于读图。',15,muted)
    return '\n'.join(svg+['</g></svg>'])+'\n'


if __name__=='__main__':
    (ROOT/'reports/splits.svg').write_text(render())
