"""Draw real device intervals for one explicitly identified trace sample."""
from analyze import ROOT, parse, kind

def render(data):
    out = ['<svg xmlns="http://www.w3.org/2000/svg" width="1100" height="580" viewBox="0 0 1100 580">',
           '<title>Producer and consumer device intervals, seed 42, call 2</title>',
           '<rect width="1100" height="580" fill="#f8fafc"/>',
           '<g font-family="sans-serif" fill="#14273c">']

    def label(x,y,s,size=14,color="#14273c"):
        out.append(f'<text x="{x}" y="{y}" font-size="{size}" fill="{color}">{s}</text>')

    label(24,32,"Where is the next microbatch waiting?",24)
    label(24,59,"Measured device trace · T = 1024, L = 8192 · seed 42, call 2 · time in µs")
    scale = .25
    for tick in range(0,3600,500):
        x=143+tick*scale
        label(x-6,92,tick)
        out.append(f'<path stroke="#cbd5e1" d="M{x} 101 v390"/>')
    for j,mode in enumerate(("serial","beta","pairs","pack","early")):
        top=112+j*79
        producer, consumer, _ = data[1024,8192,mode][1]
        start=producer[0]["start"]
        label(22,top+31,mode,17)
        label(103,top+14,"G")
        label(103,top+39,"dW")
        for lane,events in enumerate((producer,consumer)):
            for e in events:
                x=143+(e["start"]-start)*scale
                w=e["us"]*scale
                color="#0369a1" if lane==0 else "#ef9500" if kind(e)=="C" else "#0f766e"
                out.append(f'<rect x="{x:.3f}" y="{top+25*lane}" width="{w:.3f}" height="18" fill="{color}">'
                           f'<title>{e["us"]:.1f} µs</title></rect>')
        label(150+(consumer[-1]["start"]+consumer[-1]["us"]-start)*scale,top+40,
              round(consumer[-1]["start"]+consumer[-1]["us"]-start))
    label(24,532,"Upstream G",16,"#0369a1")
    label(170,532,"Gradient dW",16,"#0f766e")
    label(325,532,"Device copy",16,"#a85c00")
    label(24,561,"Blank intervals indicate gaps on this stream. They do not imply an idle device.")
    return "\n".join(out+["</g></svg>"])+"\n"

if __name__=="__main__":
    (ROOT/"reports/trace.svg").write_text(render(parse(ROOT/"data/measure",42)))
