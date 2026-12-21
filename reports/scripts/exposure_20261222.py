"""Render both independent trials. No smoothing or clipping."""
from pathlib import Path
import csv
from xml.etree import ElementTree as ET

ROOT=Path(__file__).resolve().parents[1]


def render():
    with (ROOT.parent/'experiments/02.353-ddp-stream-fence/reports/paired.csv').open() as f:
        rows=[r for r in csv.DictReader(f) if r['cap']=='25']
    svg=ET.Element('svg',xmlns='http://www.w3.org/2000/svg',viewBox='0 0 1100 553',
                   width='1100',height='553',role='img')
    ET.SubElement(svg,'title').text='同步计算流对主机迟到暴露比例的影响'
    ink='#17304a'
    blue,orange='#2655b3','#b94613'

    def label(x,y,s,size=16,color=ink,anchor='start',weight='normal'):
        ET.SubElement(svg,'text',x=str(x),y=str(y),fill=color,
                      style=f'font:{weight} {size}px sans-serif',
                      **{'text-anchor':anchor}).text=s

    def line(points,color,width=1,dash=False):
        ET.SubElement(svg,'polyline',points=' '.join(f'{x:.2f},{y:.2f}' for x,y in points),
                      stroke=color,fill='none',**{'stroke-width':str(width),
                      'stroke-dasharray':'7 5' if dash else 'none'})

    ET.SubElement(svg,'rect',width='1100',height='553',fill='#f8fafc')
    label(30,40,'同样的主机暂停，有多少反映在整步耗时上？',26,weight='bold')
    label(30,74,'双机 16 卡 · 25 MiB 桶上限 · rank 0 最后一个参数梯度回调 · 实线 A 轮，虚线 B 轮')
    label(725,40,'● 直接等待',18,blue,weight='bold')
    label(877,40,'● 排空当前流后等待',18,orange,weight='bold')
    for p,left,name in [('p',86,'ZW-M890P'),('h',630,'H200')]:
        label(left,118,name,21,weight='bold')
        def y(v):
            return 380-v*225
        for pct in [-25,0,25,50,75,100]:
            h=y(pct/100)
            line([(left,h),(left+425,h)],'#849cb3' if pct==0 else '#d7e3eb')
            label(left-10,h+5,f'{pct}%',15,anchor='end')
        for i,dose in enumerate([250,500,1000,2000,4000,8000]):
            label(left+85*i,464,f'{dose/1000:g}',16,anchor='middle')
        for trial in 'AB':
            sub=sorted([r for r in rows if (r['platform'],r['trial'])==(p,trial)],key=lambda r:int(r['dose']))
            if len(sub)!=6:
                raise ValueError('incomplete curve')
            for mode,color in [('queued',blue),('fenced',orange)]:
                points=[(left+85*i,y(float(r[mode+'_exposure']))) for i,r in enumerate(sub)]
                line(points,color,2.6,trial=='B')
                for x,h in points:
                    ET.SubElement(svg,'circle',cx=str(x),cy=f'{h:.2f}',r='4',stroke=color,
                                  fill=color if trial=='A' else 'white',**{'stroke-width':'1.8'})
    label(550,498,'请求暂停时长（ms，横轴每格翻倍）',17,anchor='middle')
    label(30,535,'暴露比例 = 最慢进程整步配对增量的中位数 ÷ 实际暂停时长中位数。每点 11 个配对块，保留负值与超过 100% 的测量波动。',15)
    ET.indent(svg)
    return ET.tostring(svg,encoding='unicode')+'\n'


if __name__=='__main__':
    (ROOT/'exposure-20261222.svg').write_text(render())
