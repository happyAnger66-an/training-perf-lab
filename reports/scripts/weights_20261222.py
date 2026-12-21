"""Reproduce the weighting and target-shift comparison."""
from pathlib import Path
import csv
from xml.etree import ElementTree as ET

ROOT=Path(__file__).resolve().parents[1]


def render():
    with (ROOT.parent/'experiments/02.368-ddp-data-bias/reports/paired.csv').open() as f:
        r=next(v for v in csv.DictReader(f) if (v['platform'],v['trial'],v['case'])==('p','A','fixed_local'))
    svg=ET.Element('svg',xmlns='http://www.w3.org/2000/svg',viewBox='0 0 1030 408',
                   width='1030',height='408',role='img')
    ET.SubElement(svg,'title').text='行数不均时平均各卡均值会放大小组样本的损失权重'
    def rect(x,y,w,h,color):
        ET.SubElement(svg,'rect',x=str(x),y=str(y),width=str(w),height=str(h),fill=color,rx='4')
    def label(x,y,s,size=17,fill='#182e4a',weight='normal',anchor='start'):
        ET.SubElement(svg,'text',x=str(x),y=str(y),fill=fill,
                      style=f'font:{weight} {size}px sans-serif',**{'text-anchor':anchor}).text=s
    rect(0,0,1030,408,'#f6f9fc')
    label(32,42,'两张卡的均值各占一半，谁被放大了？',26,weight='bold')
    label(32,77,'每对卡每微批 4096 个有效行，固定分给两卡。蓝色为前 3584 行，橙色为后 512 行。')
    for i,(name,s) in enumerate([('有效行占比',512/4096),('各卡均值占比',float(r['weight_max'])*512/4096)]):
        y=102+64*i
        label(32,y+28,name)
        for a,b,c in [(0,1-s,'#2856aa'),(1-s,1,'#b74c17')]:
            rect(176+800*a,y,800*(b-a)-2,43,c)
            label(176+400*(a+b),y+28,f'{(b-a)*100:g}%',18,'white','bold','middle')
    label(32,252,'后 512 行的合计权重从 12.5% 增至 50%，每行变成目标权重的 4 倍。',20,weight='bold')
    label(32,292,'实测 16 步累计更新相对误差 · ZW-M890P 双机 A 轮 · 与各自完整均分参考比较',16)
    for j,(name,key) in enumerate([('原始目标','prior_rel'),('后 512 行目标加 3','max_rel')]):
        x=32+j*482
        rect(x,314,458,69,'#e8eef6')
        label(x+18,355,name,18)
        label(x+438,358,f"{float(r[key])*100:.2f}%",25,'#933b14','bold','end')
    ET.indent(svg)
    return ET.tostring(svg,encoding='unicode')+'\n'


if __name__=='__main__':
    (ROOT/'weights-20261222.svg').write_text(render())
