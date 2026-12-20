"""Compare throughputs and show the filtered instruction sequence for vec/early."""
import csv
from itertools import groupby
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def plot(reports, data, dest):
    with (reports/"extra.csv").open() as f:
        rows = {r["case"]:r for r in csv.DictReader(f)}
    navy, dim, blue, green, rust = "#13334d","#4f667b","#275db0","#007466","#a74016"
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1040 650" width="1040" height="650">',
           '<title>共享内存搬运方式与第二道屏障</title>',
           '<g font-family="Noto Sans CJK SC, Microsoft YaHei, sans-serif">']

    def box(x,y,w,h,col):
        svg.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="5" fill="{col}"/>')

    def text(x,y,s,size=17,color=navy,weight=500,align="start"):
        svg.append(f'<text x="{x}" y="{y}" font-size="{size}" fill="{color}" '
                   f'font-weight="{weight}" text-anchor="{align}">{s}</text>')

    box(0,0,1040,650,"#f4f8fb")
    text(32,46,"同样算 4×4 块，数据怎么搬更快？",28,navy,750)
    text(32,79,"ZW-M890P  /  BF16 输入，FP32 累加与输出  /  4096³ GEMM  /  每个线程块 128 线程",17,dim)
    for x,name in [(32,"扩展组实现"),(295,"实测吞吐  TFLOP/s"),(770,"耗时 ms"),(906,"相对基线")]:
        text(x,123,name,16,dim,650)
    cases = [("direct","直接加载到寄存器"),("scalar","共享内存 · 标量展开"),
             ("scalar_loop","共享内存 · 标量不展开"),("vec","向量加载 · 无填充"),
             ("a8","向量加载 · 仅 A 加 8"),("b8","向量加载 · 仅 B 加 8"),
             ("pad8","向量加载 · A、B 各加 8"),("pad16","向量加载 · A、B 各加 16")]
    for i,(k,name) in enumerate(cases):
        r = rows[k]
        y = 158+40*i
        color = green if k=="pad8" else rust if k.startswith("scalar") else blue
        box(18,y-24,1004,37,"#dbf2eb" if k=="pad8" else "white")
        text(32,y+2,name,17,navy,600)
        speed = float(r["tflops"])
        w = round(speed*4.6)
        box(295,y-14,w,21,color)
        text(306+w,y+2,f"{speed:.2f}",17,color,650)
        text(802,y+2,f"{float(r['ms']):.3f}",17,navy,500,"middle")
        text(939,y+2,f"{float(r['vs_direct']):.2f}×",18,color,650,"middle")

    text(32,491,"第二道屏障提前到 MMA 前，为什么速度几乎不变？",21,navy,700)
    text(32,524,"无填充两版的指令字节完全相同。下图只保留两道同步指令之间及之后的共享读取和矩阵乘加。",16,dim)
    order = [line.split() for line in (data/"extra/order.txt").read_text().splitlines()]
    ops = [op for name,op in order if name.startswith("_Z6stagedILi8ELi0ELb0ELi0E") and not op.startswith("tsm.st")]
    groups = [(op,len(list(g))) for op,g in groupby(ops)]
    for i,(op,n) in enumerate(groups):
        label,color = ("同步",navy) if op.startswith("s.") else (f"读 ×{n}",blue) if op.startswith("tsm") else (f"乘加 ×{n}",green)
        x = 30+i*109
        box(x,548,101,40,color)
        text(x+50,574,label,16,"white",650,"middle")
    text(32,622,"静态指令顺序，方块宽度不代表耗时。第二道同步指令之前已出现全部 32 条共享读取。",16,dim)
    svg.append("</g></svg>")
    dest.write_text("\n".join(svg)+"\n")


if __name__ == "__main__":
    plot(ROOT/"reports",ROOT/"data",ROOT/"figures/shared.svg")
