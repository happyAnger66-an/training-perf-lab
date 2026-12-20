"""One measured four-microbatch example. Bar widths are device kernel durations."""
import csv
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]


def plot(src,dest):
    with src.open() as f:
        rows=[r for r in csv.DictReader(f) if r["t"]=="128" and r["o"]=="8192"]
    ink,dim,blue,rust,teal="#17344e","#465e70","#275ba8","#a94818","#006f64"
    svg=['<svg xmlns="http://www.w3.org/2000/svg" width="1140" height="548" viewBox="0 0 1140 548">',
         '<title>四微批权重梯度的设备内核时长</title>',
         '<rect width="1140" height="548" fill="#f4f8fb"/>',
         '<g font-family="Noto Sans CJK SC, Microsoft YaHei, sans-serif">']
    def rect(x,y,w,h,color):
        svg.append(f'<rect x="{x:.2f}" y="{y}" width="{w:.2f}" height="{h}" rx="4" fill="{color}"/>')
    def text(x,y,s,size=16,color=ink,weight=500,align="start"):
        svg.append(f'<text x="{x:.1f}" y="{y}" font-size="{size}" fill="{color}" '
                   f'font-weight="{weight}" text-anchor="{align}">{s}</text>')
    text(30,43,"为什么少发 3 个内核，四个微批的累加耗时仍然相近？",26,ink,750)
    text(30,79,"ZW-M890P   /   每批 128 行，H = 4096，O = 8192   /   BF16 输入，FP32 权重梯度",16,dim)
    for x,c,label in [(31,blue,"GEMM 覆盖写入"),(284,rust,"单独相加"),(465,teal,"GEMM 累加到已有梯度")]:
        rect(x,104,18,18,c)
        text(x+27,119,label)
    text(1104,119,"设备事件耗时  μs",15,dim,500,"end")
    for i,(mode,label) in enumerate([("separate","逐批另加"),("beta","逐批累加"),("joined","合并四批")]):
        top=150+92*i
        rect(20,top,1100,81,"white")
        e=[r for r in rows if r["mode"]==mode]
        text(36,top+34,label,18,ink,700)
        text(36,top+58,f"{len(e)} 个内核",14,dim)
        x=162
        for r in e:
            us=float(r["device_us"])
            width=us*0.89
            c=rust if r["kind"]=="A" else teal if mode=="beta" and int(r["position"])>1 else blue
            rect(x,top+14,width-2,53,c)
            text(x+(width-2)/2,top+47,f"{us:.1f}",17,"white",650,"middle")
            x+=width
        if mode=="joined":
            text(x+25,top+47,"四批需同时就绪并沿归约维度连续存放。",16,dim)
    text(30,459,"后三个微批中，累加 GEMM 比覆盖写入多用约 154 μs，与一次单独相加接近。",18,ink,650)
    text(30,499,"每段为对应位置的设备事件时长中位数。省略发射间隔，整组性能以无追踪器的设备计时为准。",15,dim)
    svg.append("</g></svg>")
    dest.write_text("\n".join(svg)+"\n")


if __name__=="__main__":
    plot(ROOT/"reports/events.csv",ROOT/"figures/trace.svg")
