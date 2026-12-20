"""Plot the eight-level replication and its in-process 02.9 baseline."""
import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def plot(reports, dest):
    with (reports/"extend.csv").open() as f:
        rows = {r["case"]:r for r in csv.DictReader(f)}
    navy, dim, blue, green, rust = "#13334d","#4f667b","#275db0","#007466","#a74016"
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1040 698" width="1040" height="698">',
           '<title>流水线深度与 BF16 矩阵乘吞吐</title>',
           '<g font-family="Noto Sans CJK SC, Microsoft YaHei, sans-serif">']

    def box(x,y,w,h,col):
        svg.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="5" fill="{col}"/>')

    def text(x,y,s,size=17,color=navy,weight=500,align="start"):
        svg.append(f'<text x="{x}" y="{y}" font-size="{size}" fill="{color}" '
                   f'font-weight="{weight}" text-anchor="{align}">{s}</text>')

    box(0,0,1040,698,"#f4f8fb")
    text(32,46,"流水线加深到第几级，计算最快？",28,navy,750)
    text(32,80,"ZW-M890P    /    4096³ GEMM    /    BF16 输入，FP32 输出    /    每块 128 个线程",16,dim)
    for x,label in [(32,"环形缓冲"),(169,"实测吞吐  TFLOP/s"),(652,"耗时 ms"),(783,"共享 KiB"),(913,"驻留上限")]:
        text(x,129,label,16,dim,650)
    best = max((f"s{s}" for s in range(1,9)),key=lambda k:float(rows[k]["tflops"]))
    for i in range(1,9):
        key = f"s{i}"
        r = rows[key]
        y = 170+48*(i-1)
        color = green if key == best else blue
        box(18,y-26,1004,43,"#d9f3eb" if key == best else "white")
        text(48,y+2,str(i)+" 级",18,color,700)
        speed = float(r["tflops"])
        w = round(speed*2.6)
        box(169,y-14,w,21,color)
        text(max(496,180+w),y+2,f"{speed:.2f}",17,color,700)
        for x,s in [(685,f'{float(r["ms"]):.3f}'),(819,f'{int(r["shared_B"])/1024:.2f}'),
                    (949,f'{float(r["limit_pct"]):g}%')]:
            text(x,y+2,s,17,navy,500,"middle")
    base = rows["bound"]
    x = 169+round(float(base["tflops"])*2.6)
    svg.append(f'<path d="M{x} 141 V528" stroke="{rust}" stroke-dasharray="5 5" stroke-width="2"/>')
    text(32,567,"虚线为 02.9 原双缓冲的同轮复测，达到 "+f'{float(base["tflops"]):.2f}'+" TFLOP/s。",17,rust,600)
    text(32,606,"从 6 级到 7 级，每个计算单元最多驻留的线程块从 4 个降到 3 个，实测吞吐下降 19.4%。",17,navy)
    text(32,651,"共享内存为每个线程块的运行时报告值。驻留上限按可驻留块数换算，实际活跃比例未测。",15,dim)
    svg.append("</g></svg>")
    dest.write_text("\n".join(svg)+"\n")


if __name__ == "__main__":
    plot(ROOT/"reports",ROOT/"figures/stages.svg")
