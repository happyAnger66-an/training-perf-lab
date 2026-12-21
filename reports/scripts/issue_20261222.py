"""Recreate the mean steady intervals in 02.460, CPU group 001."""
import csv
from pathlib import Path
from statistics import mean

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'reports/issue-20261222.svg'
PARTS=[('gap','等本批可读','#b34837'),('launch','可读至前向前','#edaa3d'),
       ('forward','前向及损失','#147976'),('backward','反传区段','#3154a0'),
       ('update','更新区段','#795698')]


def render():
    with (ROOT/'experiments/02.460-ddp-issue-trace/reports/path.csv').open() as f:
        rows=list(csv.DictReader(f))
    lines=['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 980 650" role="img">',
           '<title>下一批请求时机对更新间隔各段的影响</title>',
           '<rect width="980" height="650" fill="#fafbfd"/>',
           '<g font-family="sans-serif" fill="#182f42" font-size="15">']
    def label(x,y,title,extra=''):
        lines.append(f'<text x="{x}" y="{y}" {extra}>{title}</text>')
    label(34,41,'改变下一批请求时机，等待去了哪里？','font-size="25" font-weight="bold"')
    label(34,73,'同一进程的计算流时间分解  /  CPU 组 001  /  第 2–12 步平均  /  单位 ms')
    for j,(_,name,color) in enumerate(PARTS):
        x=[34,210,412,590,767][j]
        lines.append(f'<rect x="{x}" y="96" width="17" height="17" fill="{color}"/>')
        label(x+25,110,name)
    for j in range(9):
        x=170+88*j
        lines.append(f'<path d="M{x} 149V569" stroke="#c8d3dd" stroke-dasharray="3 4"/>')
        label(x,142,j,'text-anchor="middle"')
    for section,(p,hw) in enumerate([('h','H200'),('p','ZW-M890P')]):
        y=173+218*section
        label(34,y,hw,'font-size="19" font-weight="bold"')
        for i,(mode,title) in enumerate(zip('abcd',['前向前','前向后','反传后','更新后'])):
            block=[r for r in rows if r['platform']==p and r['case']=='fixed_'+mode+'001']
            assert len(block)==2 and {x['trial'] for x in block}==set('AB')
            row_y=y+14+43*i
            label(34,row_y+20,mode+'  '+title)
            x=170
            for k,name,color in PARTS:
                v=mean(float(r[k]) for r in block)/1000
                width=88*v
                lines.append(f'<rect x="{x:.3f}" y="{row_y}" width="{width:.3f}" height="29" fill="{color}"><title>{name} {v:.3f} ms</title></rect>')
                if width>=56:
                    fg='#182f42' if k=='launch' else '#ffffff'
                    label(round(x+width/2,2),row_y+20,f'{v:.2f}',f'text-anchor="middle" fill="{fg}"')
                x+=width
            label(round(x+8,2),row_y+20,f'{(x-170)/88:.2f}','font-weight="bold"')
    label(34,600,'每块取 16 卡中整窗最慢进程的事件，两个种子各 7 块等权。右侧为相邻更新间隔，未含首步。')
    label(34,626,'各段可能包含主机提交延迟和通信等待。不同段的长度不能直接解读为算子执行时间。')
    return '\n'.join(lines+['</g></svg>',''])


if __name__=='__main__':
    OUT.write_text(render())
