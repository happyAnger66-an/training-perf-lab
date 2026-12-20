"""Render the measured speedup and the two-build decision separately."""
import csv
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]


def render(path):
    with path.open() as f:
        data={(r["stage"],int(r["t"]),int(r["p"])):r for r in csv.DictReader(f)}
    assert len(data)==40
    svg=['<svg xmlns="http://www.w3.org/2000/svg" width="1110" height="514" viewBox="0 0 1110 514" role="img">',
         '<title>沿列拼接 G 相对分开计算的加速比</title>',
         '<rect width="1110" height="514" fill="#f8fafc"/>',
         '<g font-family="system-ui, sans-serif" fill="#1d344b">']
    def label(x,y,text,size=16,anchor="middle",color="#1d344b"):
        svg.append(f'<text x="{x}" y="{y}" font-size="{size}" fill="{color}" text-anchor="{anchor}">{text}</text>')
    label(38,39,"多投影共享 X，什么时候值得拼接 G？",25,"start")
    label(38,70,"ZW-M890P  ·  H = 4096  ·  总 O = 8192  ·  格内倍数为分开计算时间 ÷ 计入拼接的合并计算时间",16,"start")
    colors={"faster":"#096b61","slower":"#a7441e","inconclusive":"#dfe6ee"}
    for side,(stage,title) in enumerate((("projection","仅拼接和投影计算"),("full","加入梯度联合裁剪后的整段"))):
        x=32+side*536
        label(x,117,title,19,"start")
        label(x+28,151,"T / P",14)
        for j,p in enumerate((4,8,16,32,64)):
            left=x+64+90*j
            label(left+42,151,p)
            for i,t in enumerate((128,256,512,1024)):
                top=163+60*i
                if not j:
                    label(x+28,top+33,t)
                row=data[stage,t,p]
                gate=row["split_gate"]
                svg.append(f'<rect x="{left}" y="{top}" width="84" height="54" rx="5" fill="{colors[gate]}"/>')
                label(left+42,top+33,f'{float(row["split_speed"]):.3f}×',16,
                      color="#1d344b" if gate=="inconclusive" else "#fff")
    for i,(k,txt) in enumerate(zip(colors,("拼接后加速","拼接后减速","未过稳定性门槛"))):
        x=38+200*i
        svg.append(f'<rect x="{x}" y="425" width="18" height="15" fill="{colors[k]}"/>')
        label(x+26,439,txt,15,"start")
    label(38,481,"行 T 是单批行数，列 P 是等宽投影个数。颜色要求两次构建均超过 3% 门槛且四种子同向。仅覆盖输入全部就绪的情况。",15,"start")
    return "\n".join([*svg,"</g></svg>",""])


if __name__=="__main__":
    folder=ROOT/"reports"
    (folder/"sweep.svg").write_text(render(folder/"comparison.csv"))
