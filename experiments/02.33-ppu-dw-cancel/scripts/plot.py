"""Compare relative Frobenius errors on a shared logarithmic scale."""
from analyze import ROOT
import csv
from math import log10

def render():
    svg=['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 980 480" width="980" height="480">',
         '<title>Gradient accumulation error under cancellation</title>',
         '<rect width="980" height="480" fill="#f8fafc"/>',
         '<g font-family="sans-serif" fill="#172b4d">']
    def label(x,y,s,size=15,color="#172b4d"):
        svg.append(f'<text x="{x}" y="{y}" font-size="{size}" fill="{color}">{s}</text>')
    label(27,36,"When microbatch gradients cancel",25)
    label(27,65,"Relative Frobenius error vs. reg4 FP32 · T = 1024 · O = 8192 · H = 4096 · logarithmic scale")
    label(27,105,"Independent inputs",16,"#0369a1")
    label(250,105,"Near cancellation",16,"#b45309")
    def read(folder):
        with (folder/"reports/comparison.csv").open() as f:
            return {x["mode"]:float(x["full_rel"]) for x in csv.DictReader(f) if x["t"]=="1024"}
    random=read(ROOT.parent/"02.32-ppu-dw-rounding")
    stress=read(ROOT)
    def pos(v):
        return 155+(6.5+log10(v))*93
    for i in range(-6,1):
        x=pos(10**i)
        label(round(x-13),142,f"1e{i}",13)
        svg.append(f'<path d="M{x} 154 v275" stroke="#cbd5e1"/>')
    for i,m in enumerate(("beta32","join32","final16","join16","pair16","beta16")):
        y=179+46*i
        label(27,y+5,m,16)
        a,b=pos(random[m]),pos(stress[m])
        svg.append(f'<path d="M{a} {y} L{b} {y}" stroke="#94a3b8" stroke-width="3"/>')
        svg.append(f'<circle cx="{a}" cy="{y-4}" r="5" fill="#0369a1"/>')
        svg.append(f'<circle cx="{b}" cy="{y+4}" r="5" fill="#b45309"/>')
        label(813,y+5,f"{stress[m]*100:.4f}%",15,"#b45309")
    label(27,459,"Right column shows the stress case. Each method uses FP32 computation inside the GEMM.",14)
    return "\n".join(svg+["</g></svg>"])+"\n"

if __name__=="__main__":
    (ROOT/"reports/cancellation.svg").write_text(render())
