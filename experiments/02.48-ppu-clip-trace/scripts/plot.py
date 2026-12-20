"""Compare direct, split and fused gradient delivery with independent baselines."""
import csv
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]


def render(parent):
    svg=['<svg xmlns="http://www.w3.org/2000/svg" width="1100" height="600" viewBox="0 0 1100 600" role="img">',
         '<title>定比缩放和范数裁剪的分步实测</title>',
         '<rect width="1100" height="600" fill="#f9fafb"/>',
         '<g font-family="system-ui, sans-serif" fill="#19304b">']
    def label(x,y,text,size=15,anchor="start",color="#19304b"):
        svg.append(f'<text x="{x}" y="{y}" font-size="{size}" fill="{color}" text-anchor="{anchor}">{text}</text>')
    label(36,40,"梯度副本输出，定比缩放与按本张量范数裁剪",24)
    label(36,70,"ZW-M890P  ·  T = 256  ·  H = 4096  ·  O = 8192  ·  标准分布  ·  两次追踪的中位数（μs）",16)
    colors=("#36578c","#14746c","#8548a2","#b1501f")
    for i,(x,s) in enumerate(zip((36,225,466,755),("dW 矩阵乘","范数首段或融合写出","归约末段和独立标量操作","另起副本写出"))):
        svg.append(f'<rect x="{x}" y="91" width="17" height="14" fill="{colors[i]}"/>')
        label(x+25,104,s)
    for i in range(8):
        x=154+100*i
        svg.append(f'<path d="M{x} 143V503" stroke="#d7e0ec"/>')
        label(x,134,i*100,14,"middle")
    label(965,134,"内核合计",14,"end")
    label(1062,134,"组内倍数",14,"end")
    for i,(lesson,title) in enumerate((("02.46-ppu-norm-trace","固定比例 1/128"),("02.48-ppu-clip-trace","当次范数裁剪"))):
        with (parent/lesson/"reports/summary.csv").open() as f:
            rows={r["mode"]:r for r in csv.DictReader(f) if r["o"]=="8192" and r["tag"]=="both"}
        y=161+i*186
        label(36,y,title,18)
        base=float(rows["torch"]["total_us"])
        for j,m in enumerate(("torch","split","fused")):
            r=rows[m]
            cy=y+32+46*j
            x=154.
            label(36,cy+5,m,16)
            for k,name in enumerate(("gemm_us","first_us","final_us","copy_us")):
                us=float(r[name])+(float(r.get("scalar_us",0)) if k==2 else 0.)
                if not us:
                    continue
                svg.append(f'<rect x="{x:.2f}" y="{cy-15}" width="{us:.2f}" height="30" fill="{colors[k]}" stroke="white"/>')
                if us>48:
                    label(round(x+us/2,2),cy+5,f"{us:.1f}",14,"middle","#ffffff")
                x+=us
            total=float(r["total_us"])
            assert x<=854 and abs(x-154-total)<5
            label(965,cy+5,f"{total:.1f}",16,"end")
            label(1062,cy+5,f"{base/total:.3f}×",16,"end")
    label(36,545,"定比缩放可以在首遍归约时输出副本。当前范数决定系数时，两次访问之间必须传递归约结果。",16)
    label(36,575,"内核合计不含启动间隔。各阶段独立取中位数，倍数分别以本组 torch 为基线。两组输出的数学含义不同。",14)
    return "\n".join([*svg,"</g></svg>",""])


if __name__=="__main__":
    (ROOT/"reports/delivery.svg").write_text(render(ROOT.parent))
