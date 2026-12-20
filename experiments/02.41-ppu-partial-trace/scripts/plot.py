"""Illustrate measured device-stage medians for T=128 without smoothing."""
import csv
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]


def render(path):
    with path.open() as f:
        rows={r["mode"]:r for r in csv.DictReader(f)
              if r["tag"]=="both" and r["t"]=="128" and r["o"]=="8192"}
    assert len(rows)==8
    svg=['<svg xmlns="http://www.w3.org/2000/svg" width="1100" height="625" viewBox="0 0 1100 625" role="img">',
         '<title>四微批 dW 的覆盖写、累加和尾部时间</title>',
         '<rect width="1100" height="625" fill="#f8fafc"/>',
         '<g font-family="system-ui, sans-serif" font-size="15" fill="#182d44">']
    def label(x,y,text,size=15,anchor="start",color="#182d44"):
        svg.append(f'<text x="{x}" y="{y}" font-size="{size}" fill="{color}" text-anchor="{anchor}">{text}</text>')
    label(38,39,"四个微批的 dW 计算，时间花在哪里？",24)
    label(38,67,"ZW-M890P  ·  T = 128  ·  H = 4096  ·  O = 8192  ·  设备内核时间（μs）",16)
    colors=("#245a9b","#08786e","#a64c1c")
    for i,name in enumerate(("覆盖写 GEMM","累加 GEMM","末尾归约或转换")):
        x=40+200*i
        svg.append(f'<rect x="{x}" y="85" width="18" height="14" fill="{colors[i]}"/>')
        label(x+25,98,name)
    scale=.61
    for tick in range(0,1201,200):
        x=113+scale*tick
        svg.append(f'<path d="M{x} 138 V564" stroke="#d4dce5"/>')
        label(x,129,tick,14,"middle")
    label(924,129,"合计 μs",14,"end")
    label(1058,129,"相对单槽",14,"end")
    for i,fmt in enumerate(("fp32","bf16")):
        y=159+i*212
        label(38,y,fmt.upper()+" 输出",18)
        base=float(rows[fmt+"_p1"]["sum_us"])
        for p in range(1,5):
            cy=y+29+(p-1)*44
            row=rows[f"{fmt}_p{p}"]
            label(38,cy+5,f"{p} 槽")
            total=float(row["sum_us"])
            x=113.
            for j,key in enumerate(("g1_us","g2_us","g3_us","g4_us","tail_us")):
                us=float(row[key])
                if not us:
                    continue
                w=us*scale
                color=colors[2 if j==4 else int(0<j<=4-p)]
                svg.append(f'<rect x="{x:.2f}" y="{cy-15}" width="{w:.2f}" height="30" fill="{color}" stroke="#fff"/>')
                label(round(x+w/2,2),cy+5,f"{us:.0f}",14,"middle","#ffffff")
                x+=w
            assert x<=848 and abs((x-113)/scale-total)<5
            label(924,cy+5,f"{total:.1f}",16,"end")
            label(1058,cy+5,f"{base/total:.3f}×",16,"end")
    label(38,598,"各段独立取中位数，合计按每次调用的内核时间求和后取中位数。图中省略启动间隔，上下两组各用自己的单槽基线。",14)
    return "\n".join([*svg,"</g></svg>",""])


if __name__=="__main__":
    reports=ROOT/"reports"
    (reports/"stages.svg").write_text(render(reports/"summary.csv"))
