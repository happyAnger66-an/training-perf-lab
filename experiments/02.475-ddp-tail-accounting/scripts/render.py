"""Render phase means using one common zero and scale for both platforms."""
from pathlib import Path
import csv

ROOT=Path(__file__).resolve().parents[1]


def render():
    with (ROOT/'reports/summary.csv').open() as f:
        rows=[r for r in csv.DictReader(f) if r['mode']=='e001']
    out=['<svg xmlns="http://www.w3.org/2000/svg" width="1040" height="612" viewBox="0 0 1040 612">',
         '<title>DDP backward intervals by target bucket cap</title>',
         '<rect width="1040" height="612" fill="#f7fafc"/>',
         '<g font-family="Noto Sans CJK SC, Microsoft YaHei, sans-serif" fill="#17324d">']
    def label(x,y,s,size=15,weight=400,anchor='start'):
        out.append(f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{weight}" text-anchor="{anchor}">{s}</text>')
    label(30,40,'DDP 反向时间分解 · 末桶等待更长，反向仍可能更短',25,700)
    label(30,69,'双机 16 卡  /  每卡 4096 行  /  早取并预排  /  通信钩子打点  /  单位 ms',16)
    parts=[('to_ready','到首桶就绪','#3d61a5'),('spread','首末就绪跨度','#45a89d'),
           ('tail','末桶就绪到最后回调','#df7835'),('drain','反向排空','#75539a')]
    def rect(x,y,w,h,c):
        out.append(f'<rect x="{x:.3f}" y="{y}" width="{w:.3f}" height="{h}" fill="{c}"/>')
    for x,(_,title,col) in zip((30,215,423,690),parts):
        rect(x,91,16,16,col)
        label(x+23,105,title)
    for i in range(7):
        x=163+107*i
        rect(x,150,1,394,'#d4e0e8')
        label(x,141,i,14,400,'middle')
    label(900,141,'反向',14,700,'end')
    label(1005,141,'整步墙钟',14,700,'end')
    for i,r in enumerate(rows):
        y=162+i*45+32*(i//4)
        if i in (0,4):
            label(23,y+18,'H200' if i==0 else 'PPU',16,700)
        label(150,y+18,r['cap']+' MiB',14,400,'end')
        x=163
        for k,_,c in parts:
            w=float(r[k])*.107
            rect(x,y,w,25,c)
            x+=w
        for j,k in enumerate(('backward','wall')):
            label(900+j*105,y+18,format(float(r[k])/1000,'.3f'),16,700 if not j else 400,'end')
    label(30,572,'每块选窗口墙钟最慢进程。柱长为第 2–12 步反向的均值，整步墙钟包含首步。两种子合计 14 块取平均。',14)
    label(30,596,'回调区间含排队和调度。钩子扰动随桶数改变，选型需要复核无打点训练。数据源 02.471 → 02.475。',14)
    return '\n'.join(out+['</g></svg>',''])


if __name__=='__main__':
    (ROOT/'reports/backward.svg').write_text(render())
