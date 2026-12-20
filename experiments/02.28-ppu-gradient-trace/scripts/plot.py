"""Render selected observed kernel intervals relative to G4 completion."""
from analyze import ROOT,parse,assign,end


def render(data):
    svg=['<svg xmlns="http://www.w3.org/2000/svg" width="990" height="510" viewBox="0 0 990 510">',
         '<title>Measured intervals of the last two gradient kernels</title>',
         '<rect width="990" height="510" fill="#f8fafc"/>',
         '<g font-family="sans-serif" fill="#172b4d">']
    def label(x,y,s,size=15):
        svg.append(f'<text x="{x}" y="{y}" font-size="{size}">{s}</text>')
    label(24,34,"Can overlapping the last two GEMMs shorten the tail?",22)
    label(24,60,"Split X · seed 42, call 2 · measured intervals in µs after G4 completion")
    for j,(t,l,limit) in enumerate(((256,2048,600),(1024,8192,1650))):
        top=94+206*j
        scale=700/limit
        label(24,top,f"T = {t}, L = {l}",18)
        for tick in range(6):
            x=175+140*tick
            label(x-7,top+23,int(limit*tick/5),13)
            svg.append(f'<path d="M{x} {top+30} v135" stroke="#cbd5e1"/>')
        for k,mode in enumerate(("front","front_fork")):
            p,d,w,_=assign(data[t,l,mode][1],t,mode)
            start=end(p[-1][-1])
            y=top+37+69*k
            label(24,y+30,mode,16)
            for i,(name,group,color) in enumerate((("dX",d[-1],"#0369a1"),("dW",w,"#0f766e"))):
                yy=y+26*i
                label(130,yy+16,name)
                for e in group:
                    x=175+(e["start"]-start)*scale
                    svg.append(f'<rect x="{x:.2f}" y="{yy}" width="{e["us"]*scale:.2f}" height="21" rx="3" fill="{color}"/>')
            label(897,y+30,f"{max(end(d[-1][-1]),end(w[-1]))-start:.1f}",15)
    label(24,490,"Rows share a scale within each panel. Values at right show time until both gradients are ready.",14)
    return "\n".join(svg+["</g></svg>"])+"\n"


if __name__=="__main__":
    (ROOT/"reports/tail.svg").write_text(render(parse(ROOT/"data/measure",42)))
