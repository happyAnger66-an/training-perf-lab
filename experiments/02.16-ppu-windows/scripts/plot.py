"""Show the contiguous 24–48 block sweep on a linear axis."""
import csv
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]


def plot(src, dest):
    with src.open() as f:
        rows=[r for r in csv.DictReader(f) if 24<=int(r["blocks"])<=48]
    svg=['<svg xmlns="http://www.w3.org/2000/svg" width="1120" height="535" viewBox="0 0 1120 535">',
         '<title>不同计时窗口下 p5 相对 s5 的吞吐变化</title>',
         '<rect width="1120" height="535" fill="#f5f8fb"/>',
         '<g font-family="Noto Sans CJK SC, Microsoft YaHei, sans-serif">']
    navy,dim,blue,rust="#163952","#446074","#275ab1","#ac4716"
    def text(x,y,t,size=15,color=navy,weight=500,align="start"):
        svg.append(f'<text x="{x}" y="{y}" font-size="{size}" fill="{color}" '
                   f'font-weight="{weight}" text-anchor="{align}">{t}</text>')
    text(28,43,"同一对内核，改变计时窗口会影响比较吗？",26,navy,700)
    text(28,77,"ZW-M890P   /   M = 128，K = 4096，N = 128 × 块数   /   p5 相对 s5 的吞吐变化",16,dim)
    text(816,76,"●  每窗 1 次",16,blue,700)
    text(957,76,"●  每窗 16 次",16,rust,700)
    svg.append('<rect x="20" y="100" width="1080" height="353" rx="8" fill="white"/>')
    def pos(i):
        return 90+(i-24)*40.4
    for v in (-5,0,5,10,15,20,25,30):
        y=365-v*8
        col="#8196aa" if v==0 else "#d7e2eb"
        svg.append(f'<path d="M78 {y} H1075" stroke="{col}"/>')
        text(68,y+5,f"{v}%",14,dim,500,"end")
    for r in rows:
        i=int(r["blocks"])
        text(pos(i),438,str(i),14,navy,700 if i==32 else 500,"middle")
    for field,color,offset in [("ratio_1",blue,-13),("ratio_16",rust,24)]:
        pts=[(pos(int(r["blocks"])),365-800*(float(r[field])-1)) for r in rows]
        vertices=" ".join(f"{x:.1f},{y:.2f}" for x,y in pts)
        svg.append(f'<polyline points="{vertices}" stroke="{color}" stroke-width="2.5" fill="none"/>')
        for (x,y),r in zip(pts,rows):
            svg.append(f'<circle cx="{x:.1f}" cy="{y:.2f}" r="4" fill="{color}"/>')
            if field=="ratio_1" and int(r["blocks"]) in (24,28,32,36):
                text(x,round(y)+offset, f'{float(r[field])-1:+.1%}',14,color,650,"middle")
    sample=next(r for r in rows if r["blocks"]=="32")
    svg.append('<rect x="772" y="151" width="279" height="101" rx="8" fill="#f4f7fb"/>')
    text(790,178,"32 块的吞吐变化",16,navy,650)
    text(790,206,f'每窗 1 次      {float(sample["ratio_1"])-1:+.2%}',15,blue,600)
    text(790,233,f'每窗 16 次    {float(sample["ratio_16"])-1:+.2%}',15,rust,600)
    text(556,478,"输出块数",15,navy,600,"middle")
    text(28,513,"仅展示逐块扫描区间。每个点都使用四个种子，首轮与复验交换两种窗口的测量次序。",15,dim)
    svg.append("</g></svg>")
    dest.write_text("\n".join(svg)+"\n")


if __name__=="__main__":
    plot(ROOT/"reports/windows.csv", ROOT/"figures/windows.svg")
