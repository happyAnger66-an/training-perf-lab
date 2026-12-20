"""Draw one preselected pair of recorded calls aligned at their respective ends."""
import csv
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]


def render(path):
    with path.open() as f:
        data={r["mode"]:r for r in csv.DictReader(f)
              if (r["t"],r["l"],r["tag"],r["call"])==("256","2048","a","1")}
    svg=['<svg xmlns="http://www.w3.org/2000/svg" width="1060" height="565" viewBox="0 0 1060 565" role="img">',
         '<title>交付前的尾部，按内核或事件边界配对</title>',
         '<rect width="1060" height="565" fill="#f8fafc"/>',
         '<g font-family="system-ui, sans-serif" font-size="16" fill="#1e304c">']
    def label(x,y,text,size=16,anchor="start",color="#1e304c"):
        svg.append(f'<text x="{x}" y="{y}" font-size="{size}" fill="{color}" text-anchor="{anchor}">{text}</text>')
    label(36,41,"同样的四槽优化，为什么尾部一会儿变长，一会儿变短？",25)
    label(36,72,"ZW-M890P  ·  T = 256  ·  L = 2048  ·  构建 A  ·  两条路径各取追踪内第一次调用",16)
    label(36,104,"每条横线的右端为各自记录的交付终点。向左回看，到第四批 G 结束还隔了多久？",16)
    for i in range(8):
        x=987-i*105
        svg.append(f'<path d="M{x} 156V450" stroke="#d3dce9"/>')
        label(x,145,"终点" if not i else f"−{i*100}",14,"middle")
    label(36,145,"相对终点时间（μs）",14)
    for i,mode in enumerate(("p1","p4")):
        r=data[mode]
        y=192+i*148
        gap=float(r["paired"])
        label(36,y,("单槽 p1","四槽 p4")[i],19)
        for j,(key,name,color) in enumerate((("k_tail","内核","#19678b"),("tail","事件","#ae5022"))):
            v=float(r[key])
            assert 0<v<700
            left=987-v*1.05
            cy=y+42*j
            label(165,cy+5,name)
            svg.append(f'<rect x="{left:.2f}" y="{cy-14}" width="{v*1.05:.2f}" height="28" fill="{color}"/>')
            label(975,cy+5,f"{v:.2f} μs",15,"end","#fff")
        a,b=(987-1.05*float(r[k]) for k in ("k_tail","tail"))
        assert abs((b-a)/1.05-gap)<1e-5
        svg.append(f'<path d="M{a:.2f} {y+16}V{y+78}H{b:.2f}V{y+58}" stroke="#354764" fill="none" stroke-dasharray="4 3"/>')
        label((a+b)/2,y+99,f"差 {gap:.2f} μs",15,"middle")
    def delta(key):
        return float(data["p4"][key])-float(data["p1"][key])
    label(36,491,f'内核尾部变化   {delta("k_tail"):+.2f} μs',20,"start","#19678b")
    label(532,491,f'事件尾部变化   {delta("tail"):+.2f} μs',20,"start","#ae5022")
    label(36,536,"两段长度来自同一次调用。右端对齐仅为比较区间，不假设事件时钟和追踪时钟共享原点。",15)
    return "\n".join([*svg,"</g></svg>",""])


if __name__=="__main__":
    base=ROOT/"reports"
    (base/"paired.svg").write_text(render(base/"calls.csv"))
