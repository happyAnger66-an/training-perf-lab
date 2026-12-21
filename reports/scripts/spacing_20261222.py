"""Create a step-by-step view from archived injection schedules and paired timings."""
import csv
from pathlib import Path
from runpy import run_path
from xml.etree import ElementTree as ET

REPORTS=Path(__file__).resolve().parents[1]
STAGE=REPORTS.parent/'experiments/02.359-ddp-shock-spacing'


def render():
    mod=run_path(str(STAGE/'scripts/analyze.py'))
    with (STAGE/'reports/summary.csv').open() as f:
        data={(r['trial'],r['mode'],r['case']):float(r['delta'])/1000
              for r in csv.DictReader(f) if r['platform']=='p'}
    svg=ET.Element('svg',xmlns='http://www.w3.org/2000/svg',viewBox='0 0 1140 515',
                   width='1140',height='515',role='img')
    ET.SubElement(svg,'title').text='PPU 在不同等待位置下的训练窗口额外耗时'
    def box(x,y,w,h,color):
        ET.SubElement(svg,'rect',x=str(x),y=str(y),width=str(w),height=str(h),rx='3',fill=color)

    def label(x,y,s,size=16,color='#142e4d',align='start',weight='normal'):
        ET.SubElement(svg,'text',x=str(x),y=str(y),fill=color,
                      style=f'font:{weight} {size}px sans-serif',
                      **{'text-anchor':align}).text=s

    box(0,0,1140,515,'#f7fafc')
    label(24,42,'同样四次 8 ms 暂停，发生在哪一步很重要',26,weight='bold')
    label(24,76,'ZW-M890P 双机 16 卡 · rank 0 在橙色步的前向前等待 · 表中为相对各自无等待基线的整窗增量，单位 ms')
    label(24,123,'位置')
    for i in [1,4,8,12,16,20,24,28,32]:
        label(112+16*(i-1),123,str(i),14,align='middle')
    cols=[('one','限 1 步'),('four','限 4 步'),('free','不设上限')]
    for i,(_,title) in enumerate(cols):
        label(712+i*163,123,title+' · A / B',16,align='middle',weight='bold')
    names=[('first','开头'),('cluster','中间'),('late','末尾'),('even','等距 1'),('last','等距 2')]
    for j,(case,name) in enumerate(names):
        y=148+j*56
        key='before_'+case
        label(24,y+22,name,17)
        for i in range(32):
            wait=mod['schedule'](key,i,0)
            box(105+16*i,y,13,30,'#d35718' if wait else '#dce5f0')
        for i,(mode,_) in enumerate(cols):
            a,b=[data[t,mode,key] for t in 'AB']
            label(712+i*163,y+22,f'{a:.2f} / {b:.2f}',17,'#2457a1' if i else '#142e4d','middle')
    label(24,454,'窗口开始前已排空设备。开头没有旧工作可与主机暂停重叠，靠后的暂停有机会被已提交工作掩盖。',17)
    label(24,486,'每轮 7 个配对块，各块先取 16 卡最慢总时长，再减同限制下的基线，最后取中位数。',15,'#49617d')
    ET.indent(svg)
    return ET.tostring(svg,encoding='unicode')+'\n'


if __name__=='__main__':
    (REPORTS/'spacing-20261222.svg').write_text(render())
