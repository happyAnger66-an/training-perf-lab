"""Show one long, fully anchored update. CPU and device times share the same origin."""
import json
from pathlib import Path


def draw(data, dest):
    def select(suffix):
        return map(json.loads,(data/('onA'+suffix+'.jsonl')).read_text().splitlines())
    eligible = [(r,y) for r,y in zip(select(''),select('.records'),strict=True)
                if r['case']=='v25_e001' and r['step']>1
                and r['bounds'][0]<=r['sgd_start'] and r['kernels'][-1][3]<y[6]
                and y[7]<=r['bounds'][1]]
    if not eligible:
        return
    row,record = max(eligible,key=lambda pair:pair[0]['bounds'][1]-pair[0]['bounds'][0])
    rep,rank,step = row['rep'],row['rank'],row['step']
    zero,end = row['bounds']
    jobs = row['kernels']
    first,last = jobs[0][2],jobs[-1][3]
    busy = sum(d-c for _,_,c,d,_ in jobs)
    def us(ns):
        return f'{ns/1000:.1f}'
    def x(ns):
        return 165+880*(ns-zero)/(end-zero)
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" width="1100" height="474" viewBox="0 0 1100 474">',
           '<rect width="1100" height="474" rx="15" fill="#f6f8fc"/>',
           '<g font-family="Noto Sans CJK SC, sans-serif" fill="#172c45">']
    def text(pos,y,label,size=17,anchor='start',bold=400,color='#172c45'):
        svg.append(f'<text x="{pos:.2f}" y="{y}" font-weight="{bold}" text-anchor="{anchor}" font-size="{size}" fill="{color}">{label}</text>')
    def rect(a,b,y,h,color):
        svg.append(f'<rect x="{x(a):.2f}" y="{y}" width="{x(b)-x(a):.2f}" height="{h}" fill="{color}"/>')
    text(32,44,f'一次 {us(end-zero)} μs 的更新，16 个 SGD 内核合计运行 {us(busy)} μs',26,bold=700)
    text(32,80,f'单机 8 卡  /  完整追踪 A 轮  /  块 {rep}  /  rank {rank}  /  第 {step} 步  /  三桶  ·  以 GPU 反向结束事件为零点',16)
    for ns,label in [(zero,'0'),(first,us(first-zero)),(last,us(last-zero)),(end,us(end-zero)+' μs')]:
        text(x(ns),124,label,16,'middle',600)
        svg.append(f'<path d="M{x(ns):.2f} 135 v181" stroke="#92a3b8" stroke-dasharray="4 3"/>')
    text(30,177,'CPU 调用',18,bold=600)
    text(30,248,'GPU 更新流',18,bold=600)
    rect(row['sgd_start'],row['sgd_end'],150,40,'#d2e0fb')
    rect(record[6],record[7],150,40,'#aa452a')
    rect(zero,end,220,40,'#f5e0b9')
    rect(first,last,220,40,'#d3e6e4')
    for a,b,c,d,_ in jobs:
        rect(a,b,150,40,'#3e61a5')
        rect(c,d,220,40,'#007569')
    text((x(first)+x(zero))/2,246,'首核前',16,'middle')
    text((x(end)+x(last))/2,246,'末核后',16,'middle')
    for a,b,label in [(zero,first,us(first-zero)+' μs'),(first,last,'执行 '+us(busy)+'  +  间隔 '+us(last-first-busy)+' μs'),(last,end,us(end-last)+' μs')]:
        text((x(a)+x(b))/2,296,label,18,'middle',600)
    for pos,color,label in [(32,'#d2e0fb','opt.step()'),(202,'#3e61a5','启动内核的 API'),(425,'#007569','SGD 内核'),(602,'#aa452a','记录结束事件的 API')]:
        svg.append(f'<rect x="{pos}" y="332" width="16" height="16" fill="{color}"/>')
        text(pos+25,346,label,16)
    text(32,399,f'末核结束后又过了 {us(record[6]-last)} μs，CPU 才开始记录结束事件。随后 {us(end-record[6])} μs，GPU 到达结束标记。',19,bold=600)
    text(32,441,'两行共享时间轴。相同横坐标表示同时发生。浅色区间内可能有其他工作，不能据此判断整张卡空闲。',16)
    dest.write_text('\n'.join(svg+['</g></svg>','']))
