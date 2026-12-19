"""Small dependency-free SVG plots for the sustained GEMM report."""
from statistics import median
from math import floor, ceil
from html import escape

SIZES = (4096,8192,16384)
COLORS = ('#00766c','#3155ae','#c04a18')


def text(x,y,s,size=15,fill='#355266',align='start',bold=False):
    return (f'<text x="{x}" y="{y}" font-size="{size}" fill="{fill}" '
            f'text-anchor="{align}" font-weight="{600 if bold else 400}">{escape(str(s))}</text>')


def line(x,y,u,v):
    return f'<path d="M{x},{y} L{u},{v}" fill="none" stroke="#dae5e8"/>'


def page(title,desc,h):
    return [f'<svg xmlns="http://www.w3.org/2000/svg" width="960" height="{h}" viewBox="0 0 960 {h}" font-family="sans-serif">',
            f'<title>{escape(title)}</title><rect width="100%" height="100%" fill="#fbfcfa"/>',
            text(36,40,title,24,'#152c40',bold=True),text(36,69,desc)]


def draw(path,rows,plots):
    series={n:[[median(plots[r,n][i][j] for r in (1,2,3)) for i in range(120)]
               for j in range(4)] for n in SIZES}
    for file,title,indices in [
        ('throughput','01   BF16 GEMM · 持续吞吐',[0]),
        ('power-clock','02   功耗与 SM 频率',[1,2]),
        ('temperature-throughput','03   温度与吞吐变化',[3,0])]:
        h=176+242*len(indices)
        svg=page(title,'每秒一个点 · 三轮逐秒中位数 · 横轴从各次 GEMM 计时起点对齐',h)
        for i,n in enumerate(SIZES):
            svg.append(text(36+145*i,101,f'●  {n}³',17,COLORS[i],bold=True))
        for plot,j in enumerate(indices):
            unit=['TFLOP/s','W','MHz','°C'][j]
            values=[v for n in SIZES for v in series[n][j]]
            step=[25,25,100,5][j]
            lo=floor(min(values)/step)*step
            hi=ceil(max(values)/step)*step
            if hi==lo:
                hi+=step
            top=146+242*plot
            def x(i):
                return 85+830*i/120
            def y(v):
                return top+175*(hi-v)/(hi-lo)
            svg.append(text(36,top-12,unit,14,bold=True))
            for t in range(0,121,20):
                svg.extend([line(x(t),top,x(t),top+175),text(x(t),top+196,t,14,align='middle')])
            for k in range(5):
                val=lo+k*(hi-lo)/4
                svg.extend([line(85,y(val),915,y(val)),text(74,y(val)+5,f'{val:g}',14,align='end')])
            for n,color in zip(SIZES,COLORS):
                pts=' '.join(f'{x(i+.5):.1f},{y(v):.2f}' for i,v in enumerate(series[n][j]))
                svg.append(f'<polyline points="{pts}" fill="none" stroke="{color}" stroke-linejoin="round" stroke-width="2.3"/>')
        svg.append(text(915,h-25,'相对时间（秒）',14,align='end'))
        (path/(file+'.svg')).write_text('\n'.join(svg+['</svg>']))
    svg=page('04   持续吞吐对比','计时第 10–120 秒 · 横条为三轮中位数，圆点为每轮结果 · TFLOP/s',363)
    xmax=ceil(max(row['steady'] for row in rows)/100)*100
    for v in range(0,xmax+1,100):
        x=130+700*v/xmax
        svg.extend([line(x,96,x,303),text(x,326,v,14,align='middle')])
    for i,n in enumerate(SIZES):
        values=[r['steady'] for r in rows if r['n']==n]
        mid=median(values)
        y=131+69*i
        svg.extend([text(35,y+6,str(n)+'³',18,bold=True),
                    f'<rect x="130" y="{y-16}" width="{700*mid/xmax}" height="32" fill="{COLORS[i]}" opacity=".78"/>',
                    text(924,y+6,f'{mid:.1f}',19,COLORS[i],align='end',bold=True)])
        for j,v in enumerate(values):
            svg.append(f'<circle cx="{130+700*v/xmax}" cy="{y+(j-1)*10}" r="4" fill="#132938" stroke="white"/>')
    (path/'comparison.svg').write_text('\n'.join(svg+['</svg>']))
