"""Plot every observed first launch rather than just group medians."""
import csv
from analyze import ROOT


def render(rows):
    svg=['<svg xmlns="http://www.w3.org/2000/svg" width="990" height="540" viewBox="0 0 990 540">',
         '<title>Order of first ReLU and G2 on identical tensors</title>',
         '<rect width="990" height="540" fill="#f8fafc"/>',
         '<g font-family="sans-serif" fill="#142b46">']
    def label(x,y,s,size=14,fill="#142b46"):
        svg.append(f'<text x="{x}" y="{y}" font-size="{size}" fill="{fill}">{s}</text>')
    label(25,34,"Which kernel starts first?",23)
    label(25,61,"T = 1024, L = 2048 · identical tensors within each row · 32 successive calls per capture")
    label(25,93,"ReLU first",16,"#047857")
    label(150,93,"G2 first",16,"#b45309")
    label(25,124,"Policy / build / seed")
    label(893,124,"G2 first")
    for i in (1,4,8,12,16,20,24,28,32):
        label(184+21*(i-1),124,i,12)
    for i,m in enumerate(("wait","late","same","fence")):
        for j,(tag,s) in enumerate((("a","42"),("a","142"),("b","42"),("b","142"))):
            y=137+100*i+22*j
            values=[r["order"] for r in rows if r["l"]=="2048" and r["mode"]==m and r["tag"]==tag and r["seed"]==s]
            assert len(values)==32
            label(25,y+13,f"{m} / {tag.upper()} / {s}")
            for k,v in enumerate(values):
                color={"relu":"#047857","g2":"#c46506","tie":"#94a3b8"}[v]
                svg.append(f'<rect x="{182+21*k}" y="{y}" width="17" height="16" rx="2" fill="{color}"/>')
            label(895,y+13,f'{values.count("g2")}/32')
    return "\n".join(svg+["</g></svg>"])+"\n"

if __name__=="__main__":
    with (ROOT/"reports/calls.csv").open() as f:
        (ROOT/"reports/order.svg").write_text(render(list(csv.DictReader(f))))
