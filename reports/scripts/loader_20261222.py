"""Replay paired full-step speed ratios for four DataLoader controls."""
from pathlib import Path
import csv
from statistics import median

ROOT=Path(__file__).resolve().parents[1]
PATHS=[
    ('02.339-loader-storage','fresh','shared','共享输出'),
    ('02.340-loader-allocation','new_index','reuse_index','同一索引操作'),
    ('02.341-loader-validation','fresh','shared','变化排列和逐批核验'),
    ('02.342-loader-sharing','auto','direct','进程间共享方式'),
]


def read_all():
    rows=[]
    for folder,a,b,desc in PATHS:
        src=ROOT.parent/'experiments'/folder/'reports/summary.csv'
        values={}
        with src.open() as f:
            for r in csv.DictReader(f):
                if r['mode'] not in (a,b):
                    continue
                key=r['platform'],r['trial'],r['mode']
                if (key in values or r['nodes']!='2' or r['passed']!='1'
                        or not 0<float(r['us'])<float('inf')):
                    raise ValueError('invalid comparison')
                values[key]=float(r['us'])
        if len(values)!=8:
            raise ValueError('missing pair')
        rows.append((folder[:6],desc,[values[p,t,a]/values[p,t,b] for p in 'hp' for t in 'AB']))
    return rows


def render(rows):
    data=['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 900 370" role="img">',
          '<title>16 卡 DDP 吞吐比，共享槽直接输出对每次新建张量</title>',
          '<rect width="900" height="370" rx="16" fill="#f7f9fc"/>',
          '<g font-family="sans-serif" fill="#172b48">']
    add=data.append
    def label(x,y,s,size=15,color='#172b48',anchor='start'):
        add(f'<text x="{x}" y="{y}" font-size="{size}" fill="{color}" text-anchor="{anchor}">{s}</text>')
    def pos(r):
        return 250+(r-0.8)*300
    label(24,35,'16 卡 DDP 吞吐比，复用共享槽 ÷ 每批新建张量',22)
    label(24,61,'每个点代表一轮，右侧列出 A / B 轮结果。虚线表示两种方案等速。',14)
    for r in [1,1.25,1.5,1.75,2]:
        x=pos(r)
        color='#536882' if r==1 else '#d6e0ec'
        add(f'<path d="M{x} 92V320" stroke="{color}" stroke-dasharray="4 4"/>')
        label(x,86,f'{r:g}×',13,anchor='middle')
    for i,(lesson,name,ratios) in enumerate(rows):
        y=119+i*57
        label(24,y+5,lesson+'  '+name,14)
        for j,(hw,color) in enumerate([('H200','#2452be'),('PPU','#a74b0d')]):
            a,b=ratios[2*j:2*j+2]
            v=y+21*j-10
            add(f'<path d="M{pos(a)} {v}H{pos(b)}" stroke="{color}" stroke-width="2"/>')
            for x in (a,b):
                add(f'<circle cx="{pos(x)}" cy="{v}" r="4.5" fill="{color}"/>')
            label(685,v+5,hw,14,color)
            label(748,v+5,f'{a:.3f} / {b:.3f}',14,color)
    for j,(hw,x,color) in enumerate([('H200',24,'#2452be'),('PPU',466,'#a74b0d')]):
        values=[v for _,_,r in rows for v in r[2*j:2*j+2]]
        label(x,348,f'{hw}    8 轮中位数 {median(values):.3f}×，超过 1.03× 的有 {sum(v>1.03 for v in values)} 轮',15,color)
    add('</g></svg>')
    return '\n'.join(data)+'\n'


if __name__=='__main__':
    rows=read_all()
    for j in [0,1]:
        vs=[v for _,_,r in rows for v in r[2*j:2*j+2]]
        print('hp'[j],min(vs),median(vs),max(vs),sum(v>1.03 for v in vs))
    (ROOT/'loader-20261222.svg').write_text(render(rows))
