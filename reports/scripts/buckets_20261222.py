"""Render one complete paired block without combining clocks or medians."""
import json
from pathlib import Path
from runpy import run_path
from xml.etree import ElementTree as ET

REPORTS = Path(__file__).resolve().parents[1]
STAGE = REPORTS.parent / 'experiments/02.348-ddp-late-layer'
union = run_path(str(STAGE / 'scripts/analyze.py'))['union']


def render():
    path = STAGE / 'data/h/28A/rank-01.jsonl'
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    samples = {r['delay']: r for r in rows if r['rep'] == 0}
    svg = ET.Element('svg', xmlns='http://www.w3.org/2000/svg', viewBox='0 0 1080 602',
                     width='1080', height='602', role='img')
    ET.SubElement(svg, 'title').text = '同一次迟到可计入多个梯度桶。各行共用本步的设备时间轴。'

    def rect(x,y,w,h,fill):
        ET.SubElement(svg,'rect',x=str(x),y=str(y),width=str(w),height=str(h),rx='3',fill=fill)

    def label(x,y,value,size=16,color='#152c45',anchor='start',bold=False):
        ET.SubElement(svg,'text',x=str(x),y=str(y),fill=color,
                      style=f'font: {"bold" if bold else "normal"} {size}px sans-serif',
                      **{'text-anchor':anchor}).text = value

    rect(0,0,1080,602,'#f7fafc')
    label(24,39,'同一次 12 ms 迟到，会被几个桶计入？',26,bold=True)
    label(24,70,'H200 双机 16 卡 · rank 0 在反向中暂停 · 观察 rank 1 的就绪至回调区间 · A 轮第一个配对块',17)
    left,scale = 167,34
    for i in range(0,19,3):
        x = left+i*scale
        rect(x,118,1,418,'#d4e1eb')
        label(x,108,f'{i}',15,anchor='middle')
    label(25,108,'设备时间 (ms)',15)
    for i,name in enumerate(['区间和','并集','整步']):
        label(850+86*i,108,name,16,anchor='middle',bold=True)
    for j,(key,title) in enumerate(zip(['clean','first','second','last'],['无暂停','桶一末','桶二末','桶三末'])):
        r = samples[key]
        spans = [(a/1000,b/1000) for _,_,a,b in r['buckets']]
        device = r['device']/1000
        if not 0 < device < 18:
            raise ValueError('unexpected time range')
        y = 128+j*105
        label(24,y+43,title,18,bold=True)
        for i,(a,b) in enumerate(spans):
            label(151,y+14+i*25,f'桶 {i+1}',14,anchor='end')
            rect(left+scale*a,y+i*25,scale*(b-a),17,['#2c55b4','#008672','#bc521b'][i])
        rect(left+device*scale,y-4,2,77,'#1b334e')
        for i,value in enumerate([sum(b-a for a,b in spans),union(spans),device]):
            label(850+86*i,y+43,f'{value:.2f}',18,anchor='middle',bold=True)
        rect(24,y+87,1032,1,'#d4e1eb')
    label(24,573,'竖线为本步结束。彩条重叠处在并集中只算一次。单个样本用于读图，结论请看两轮完整统计。',17)
    ET.indent(svg)
    return ET.tostring(svg,encoding='unicode')+'\n'


if __name__ == '__main__':
    (REPORTS/'buckets-20261222.svg').write_text(render())
