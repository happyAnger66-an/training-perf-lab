"""Plot paired first-dX and both-ready times for two split-X cases."""
from analyze import ROOT, load, MODES


def render(runs):
    svg=['<svg xmlns="http://www.w3.org/2000/svg" width="990" height="630" viewBox="0 0 990 630">',
         '<title>First input gradient versus completion of both gradients</title>',
         '<rect width="990" height="630" fill="#f8fafc"/>',
         '<g font-family="sans-serif" fill="#172b4d">']
    def label(x,y,txt,size=14,color="#172b4d"):
        svg.append(f'<text x="{x}" y="{y}" font-size="{size}" fill="{color}">{txt}</text>')
    label(26,34,"Earlier input gradient, or earlier completion?",23)
    label(26,60,"Four microbatches · split X · H = 4096 · O = 8192 · measured device time in µs")
    label(768,60,"First dX",14,"#9a3412")
    label(880,60,"Both ready",14,"#0f766e")
    for j,(t,l,limit) in enumerate(((128,2048,1500),(1024,8192,4500))):
        top=101+265*j
        label(26,top,f"T = {t}, L = {l}",17)
        for i in range(6):
            x=131+120*i
            label(x-6,top+24,i*limit//5,13)
            svg.append(f'<path d="M{x} {top+30} v197" stroke="#cbd5e1"/>')
        for i,mode in enumerate(MODES):
            first,_,_,total=runs["both",(t,4096,8192,l),"split",mode][4:]
            y=top+48+33*i
            label(26,y+5,mode,15)
            svg.append(f'<rect x="131" y="{y-7}" width="{600*total/limit:.2f}" height="14" rx="3" fill="#0f766e"/>')
            svg.append(f'<circle cx="{131+600*first/limit:.2f}" cy="{y}" r="6" fill="#ea580c" stroke="white"/>')
            label(768,y+5,f"{first:.1f}",15,"#9a3412")
            label(880,y+5,f"{total:.1f}",15,"#0f766e")
    return "\n".join(svg+["</g></svg>"])+"\n"


if __name__=="__main__":
    (ROOT/"reports/delivery.svg").write_text(render(load(ROOT/"data")))
