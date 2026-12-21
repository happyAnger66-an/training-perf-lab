"""Plot model and observations without interpolating measurements."""
import csv
from pathlib import Path
from runpy import run_path

ROOT=Path(__file__).resolve().parents[1]
model=run_path(str(ROOT/'scripts/analyze.py'))['model']


def render():
    with (ROOT/'reports/paired.csv').open() as f:
        rows=list(csv.DictReader(f))
    out=['<svg xmlns="http://www.w3.org/2000/svg" width="1060" height="525" viewBox="0 0 1060 525">',
         '<title>额外分配峰值与首段行数</title>',
         '<rect width="1060" height="525" fill="#f7fafc"/>',
         '<g font-family="Noto Sans CJK SC, sans-serif" fill="#18324a">']
    def label(x,y,s,size=15,bold=400,align='start'):
        out.append(f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{bold}" text-anchor="{align}">{s}</text>')
    label(30,40,'两段共 4096 行 · 第一段应该放多少行？',25,700)
    label(30,69,'纵轴为窗口额外分配峰值（MiB），横轴为第一段行数。实测点取早取预排 A 组，线为事前模型。',15)
    for i,(p,name) in enumerate([('h','H200'),('p','PPU')]):
        left=72+516*i
        x=lambda c:left+(c-1024)*420/2048
        y=lambda v:382-(v-200)*1.44
        label(left,105,name,18,700)
        for v in range(200,361,40):
            out.append(f'<path d="M {left} {y(v)} h420" stroke="#d3dde5"/>')
            label(left-10,y(v)+5,v,14,400,'end')
        for c in (1024,1536,2048,2560,3072):
            label(x(c),408,c,14,400,'middle')
        for s,color in [('Z','#008573'),('N','#b3431c')]:
            pts=' '.join(f'{x(c):.2f},{y(model(c,s)[1]):.3f}' for c in range(1024,3073,4))
            out.append(f'<polyline points="{pts}" stroke="{color}" stroke-width="2.4" stroke-dasharray="6 4" fill="none"/>')
            for r in rows:
                if (r['source'],r['p'],r['trial'],r['policy'])==('491',p,'A',s):
                    u,w=x(int(r['cut'])),y(float(r['observed']))
                    if s=='Z':
                        out.append(f'<rect x="{u-5}" y="{w-5}" width="10" height="10" fill="{color}"/>')
                    else:
                        out.append(f'<circle cx="{u}" cy="{w}" r="4.3" fill="{color}" stroke="white"/>')
    out.append('<circle cx="62" cy="448" r="5" fill="#b3431c"/><rect x="464" y="443" width="10" height="10" fill="#008573"/>')
    label(78,454,'N  每次将梯度设为 None，后段加 64 MiB')
    label(485,454,'Z  保留已建立的桶视图并原地清零')
    label(40,496,'首段 2560 行时，N 的实测峰值在两平台都高于预测。规划显存时仍需用真实形状和运行时复核。')
    return '\n'.join(out+['</g></svg>',''])


if __name__=='__main__':
    (ROOT/'reports/peak.svg').write_text(render())
