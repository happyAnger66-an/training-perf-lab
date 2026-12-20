"""Show measured rates and illustrative scheduling for one K step."""
import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def plot(reports, dest):
    with (reports/"matched.csv").open() as f:
        rows = {r["case"]:r for r in csv.DictReader(f)}
    navy, dim, blue, green, rust = "#13334d","#4f667b","#275db0","#007466","#a74016"
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1040 602" width="1040" height="602">',
           '<title>双缓冲与异步拷贝</title>',
           '<g font-family="Noto Sans CJK SC, Microsoft YaHei, sans-serif">']

    def box(x,y,w,h,col):
        svg.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="5" fill="{col}"/>')

    def text(x,y,s,size=17,color=navy,weight=500,align="start"):
        svg.append(f'<text x="{x}" y="{y}" font-size="{size}" fill="{color}" '
                   f'font-weight="{weight}" text-anchor="{align}">{s}</text>')

    box(0,0,1040,602,"#f4f8fb")
    text(32,45,"同样的异步拷贝，什么时候等？",28,navy,750)
    text(32,77,"ZW-M890P  /  BF16 × BF16 → FP32  /  4096³ GEMM  /  同轮实测，单缓冲为基线",16,dim)
    for x,label in [(32,"实现"),(306,"吞吐  TFLOP/s"),(780,"耗时 ms"),(912,"相对基线")]:
        text(x,118,label,16,dim,650)
    choices = [("single","单缓冲 · 02.8 基线"),("late","双缓冲 · 计算后搬运"),
               ("wait","异步提交后立即等"),("async","异步提交后先计算"),
               ("bound_wait","声明 128 线程上限 · 立即等"),("bound","声明 128 线程上限 · 先计算")]
    for i,(k,label) in enumerate(choices):
        r = rows[k]
        y = 155+42*i
        color = green if k in ("async","bound") else rust if k in ("wait","bound_wait") else blue
        box(18,y-24,1004,38,"#dff4eb" if k=="bound" else "white")
        text(32,y+2,label,17,navy,600)
        speed=float(r["tflops"])
        w=round(speed*3)
        box(306,y-14,w,21,color)
        text(316+w,y+2,f"{speed:.2f}",17,color,650)
        text(811,y+2,f"{float(r['ms']):.3f}",17,navy,500,"middle")
        text(946,y+2,f"{float(r['vs_single']):.2f}×",17,color,650,"middle")
    text(32,424,"稳态步骤示意    ·    两种写法都要在切换缓冲区前完成同步",20,navy,700)
    for i,(label,seq) in enumerate([
        ("立即等", [("提交下一块",blue,160),("等待拷贝",rust,204),("计算当前块",green,248),("同步",navy,100)]),
        ("先计算", [("提交下一块",blue,160),("计算当前块",green,248),("等剩余",rust,110),("同步",navy,100)])]):
        x,y=162,446+53*i
        text(32,y+26,label,18,navy,650)
        for s,col,w in seq:
            box(x,y,w,38,col)
            text(x+w/2,y+25,s,16,"white",600,"middle")
            x+=w+6
    text(32,575,"色块只说明程序顺序。实测为整个 GEMM 的设备事件耗时，未单独测量各阶段的重叠时间。",16,dim)
    svg.append("</g></svg>")
    dest.write_text("\n".join(svg)+"\n")


if __name__ == "__main__":
    plot(ROOT/"reports",ROOT/"figures/pipeline.svg")
