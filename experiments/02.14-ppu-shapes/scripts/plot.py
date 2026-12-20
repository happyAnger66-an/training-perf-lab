"""Draw paired log2 sweeps with aligned axes. Only Python 3 is needed."""
import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def plot(table, dest):
    with table.open() as f:
        rows = {(int(r["m"]),int(r["k"])):r for r in csv.DictReader(f)}
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1152 588" width="1152" height="588">',
           '<title>五级模板与默认库的吞吐，按 M 和 K 分组</title>',
           '<rect width="1152" height="588" fill="#f4f8fb"/>',
           '<g font-family="Noto Sans CJK SC, Microsoft YaHei, sans-serif">']
    navy, dim, teal, blue = "#153750", "#425f73", "#00776b", "#355db5"

    def text(x,y,value,size=15,color=navy,weight=500,anchor="start"):
        svg.append(f'<text x="{x}" y="{y}" fill="{color}" text-anchor="{anchor}" '
                   f'font-size="{size}" font-weight="{weight}">{value}</text>')

    text(30,42,"五级流水线和默认库的差距如何随形状变化？",26,navy,750)
    text(30,75,"ZW-M890P   /   BF16 输入，FP32 输出   /   N = 4096   /   吞吐 TFLOP/s",16,dim)
    text(818,75,"●  p5 通用模板",16,teal,700)
    text(989,75,"●  默认库",16,blue,700)
    for panel in (0,1):
        x0 = 26+panel*568
        svg.append(f'<rect x="{x0}" y="97" width="532" height="421" rx="8" fill="white"/>')
        text(x0+18,130,("改变 M，固定 K = 4096","改变 K，固定 M = 4096")[panel],18,navy,700)
        for yval in (0,100,200,300):
            y = 400-yval*0.70
            text(x0+50,y+5,yval,14,dim,500,"end")
            svg.append(f'<path d="M{x0+59} {y} h450" stroke="#d3e2ef"/>')
        series = [(x0+68+71*j,2**(7+j)) for j in range(7)]
        items = [(x, v, rows[(4096,v) if panel else (v,4096)]) for x,v in series]
        for name,color in (("p5",teal),("blas",blue)):
            pts = [(x,400-float(r[name])*0.70) for x,_,r in items]
            points = " ".join(f"{x},{y:.2f}" for x,y in pts)
            svg.append(f'<polyline points="{points}" fill="none" stroke="{color}" stroke-width="3"/>')
            for (x,y),(_,_,r) in zip(pts,items):
                svg.append(f'<circle cx="{x}" cy="{y:.2f}" r="4" fill="{color}"/>')
                text(x,round(y)+(-10 if name=="blas" else 22),round(float(r[name])),14,color,600,"middle")
        text(x0+18,427,"K" if panel else "M",14,dim)
        text(x0+18,465,"p5 相对 s5 的吞吐增幅",14,dim,600)
        for x,v,r in items:
            text(x,427,v,14,dim,500,"middle")
            color = teal if r["outcome"]=="faster" else dim
            text(x,493,f'{float(r["ratio"])-1:+.1%}',14,color,700,"middle")
    text(30,557,"两次独立构建，四个输入种子。增幅标绿表示两次构建各超过 2% 且四个种子同向。",16,dim)
    svg.append("</g></svg>")
    dest.write_text("\n".join(svg)+"\n")


if __name__ == "__main__":
    plot(ROOT/"reports/comparison.csv", ROOT/"figures/shapes.svg")
