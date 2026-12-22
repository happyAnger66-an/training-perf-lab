"""Render the selected counterexample at full scale and magnified near the update."""
from pathlib import Path
import csv
import sys


def draw(folder):
    with (folder/'example.csv').open() as f:
        data = list(csv.DictReader(f))
    out = ['<svg xmlns="http://www.w3.org/2000/svg" width="1040" height="604" viewBox="0 0 1040 604">',
           '<title>H200 双机 16 卡，同一 rank 从前向结束到参数更新结束</title>',
           '<rect width="1040" height="604" fill="#f5f8fc" rx="14"/>',
           '<g font-family="Noto Sans CJK SC,Microsoft YaHei,sans-serif" font-size="16" fill="#17334e">']

    def text(x,y,s,extra=''):
        out.append(f'<text x="{x}" y="{y}" {extra}>{s}</text>')

    def rect(x,y,w,h,c):
        out.append(f'<rect x="{x:.3f}" y="{y}" width="{w:.3f}" height="{h}" fill="{c}"/>')

    def axis(start, step, n, y, height, scale):
        for i in range(n):
            v = start + i*step
            x = scale(v)
            rect(x,y,1,height,'#d6dfed')
            text(x,y-8,str(v),'text-anchor="middle" font-size="14"')

    blue,green,orange,navy = '#486bb5','#06796f','#efa749','#213e64'
    text(32,40,'最后回调更早，参数更新却更晚结束','font-size="25" font-weight="bold"')
    text(32,70,'H200  ·  2 × 8 卡  /  A 轮  /  块 0  /  rank 1  /  第 3 步      时间从各自前向结束算起，单位 μs')
    for x,c,label in [(32,blue,'桶就绪至回调'),(236,orange,'回调至反向结束'),(458,green,'更新区间'),(645,navy,'更新结束标记')]:
        rect(x,94,18,13,c)
        text(x+26,107,label)
    full = lambda t: 162+t*0.23
    zoom = lambda t: 162+(t-3000)*1.8
    axis(0,500,8,155,127,full)
    text(32,148,'完整区间','font-weight="bold"')
    text(32,330,'放大最后 450 μs  ·  同一时间原点','font-size="19" font-weight="bold"')
    axis(3000,50,10,376,144,zoom)
    for i,cap in enumerate(['25','64']):
        rows = [r for r in data if r['cap']==cap]
        c,b,e = [float(rows[0][k]) for k in ('callback','backward','end')]
        y,z = 174+62*i,397+73*i
        label = '三桶' if i==0 else '单桶'
        text(32,y+20,label)
        text(32,z+20,label)
        rect(full(0),y+12,full(e)-full(0),2,'#8ca1bb')
        for r in rows:
            a,d = full(float(r['ready'])),full(float(r['done']))
            rect(a,y,d-a,27,blue)
            text((a+d)/2,y+19,r['MiB']+' MiB','text-anchor="middle" fill="white" font-size="14"')
        for scale,top in [(full,y),(zoom,z)]:
            rect(scale(c),top,scale(b)-scale(c),27,orange)
            rect(scale(b),top,scale(e)-scale(b),27,green)
            rect(scale(e),top-5,2,37,navy)
        rect(zoom(3000),z,zoom(c)-zoom(3000),27,blue)
        text(zoom(c),z-6,f'{c:.1f}','text-anchor="middle" font-size="14"')
        text(zoom(e),z+48,f'{e:.1f}','text-anchor="middle" font-size="14"')
        if i==0:
            text((zoom(c)+zoom(b))/2,z+19,f'{b-c:.1f} μs','text-anchor="middle"')
        else:
            text(zoom(b)-15,z+48,f'反向结束前还剩 {b-c:.1f} μs','text-anchor="end" font-size="14"')
        text((zoom(b)+zoom(e))/2,z+19,f'{e-b:.1f} μs','text-anchor="middle" fill="white"')
    text(32,571,'空白处可能在做反向计算。蓝条含等待，绿色区间含提交等开销。图中没有单独测量 SGD 内核时长。')
    out.append('</g></svg>')
    (folder/'timeline.svg').write_text('\n'.join(out)+'\n')


if __name__=='__main__':
    draw(Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).resolve().parents[1]/'reports')
