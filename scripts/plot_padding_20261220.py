"""Draw a same-run speed comparison and the bounded 513-row view from measured CSV."""
import csv
from pathlib import Path
from xml.sax.saxutils import escape
import xml.etree.ElementTree as ET

ROOT=Path(__file__).resolve().parents[1]
items=[(127,"p1024","静态补到 1024"),(127,"d1024","每步复制两次到 1024"),
       (135,"p513","静态补到 513"),(133,"d544","每步复制两次到 544"),
       (133,"f544","单个核复制到 544"),(137,"v544","使用连续数据的 544 行视图"),
       (141,"v513","513 行视图，计算 dX"),(143,"v513","513 行视图，保留八份 dX")]
svg=['<svg xmlns="http://www.w3.org/2000/svg" width="1024" height="704" viewBox="0 0 1024 704">',
     '<rect width="1024" height="704" fill="#fafbfd"/>',
     '<g font-family="system-ui,sans-serif" fill="#142d48">']


def label(x,y,s,size=16,color="#142d48",anchor="start"):
    svg.append(f'<text x="{x}" y="{y}" font-size="{size}" fill="{color}" text-anchor="{anchor}">{escape(s)}</text>')


def rect(x,y,w,h,c):
    svg.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="{c}"/>')


label(32,40,"512 个有效样本，如何减少单步时间？",25)
label(32,72,"ZW-M890P  ·  BF16 线性层 512 → 256  ·  各行相对同轮 t512，点为两次独立构建",16)
for speed in (.90,.95,1.,1.05,1.10,1.15,1.20):
    x=540+(speed-1)*1900
    rect(x,112,1.5,315,"#354d66" if speed==1. else "#d8e1eb")
    label(x,105,f"{speed:.2f}×",14,anchor="middle")
for j,(n,c,s) in enumerate(items):
    path,=(ROOT/"experiments").glob(f"02.{n}-*/reports/comparison.csv")
    with path.open() as f:
        row,=[r for r in csv.DictReader(f) if r["clock"]=="event" and r["case"]==c]
    v=float(row["speed"])
    y=131+j*39
    label(32,y+5,f"02.{n}",14,"#60728a")
    label(100,y+5,s,15)
    end=540+(v-1)*1900
    color={"faster":"#047967","slower":"#b54524","inconclusive":"#897140"}[row["gate"]]
    rect(min(540,end),y-6,abs(end-540),12,color)
    for k,off in (("a",-4),("b",4)):
        x=540+(float(row[k])-1)*1900
        svg.append(f'<circle cx="{x}" cy="{y+off}" r="4" fill="#153454" stroke="#fff"/>')
    label(992,y+6,f"{v:.4f}×",17,color,"end")
rect(32,442,960,1,"#bbcbdc")
label(32,479,"连续八批的末批如何借一行？",21)
label(32,508,"同一任务的 X 和标签各有 4096 行。末批前向向前借一行，反向丢弃第一个残差。",16)
rect(226,530,92,44,"#ffddaa")
rect(318,530,674,44,"#bae7df")
label(32,557,"前向 513 行")
label(272,557,"3583",16,anchor="middle")
label(655,557,"有效行 [3584, 4096)",16,anchor="middle")
rect(318,591,674,44,"#175c72")
label(32,618,"反向 512 行")
label(272,618,"丢弃",16,"#a04729","middle")
label(655,618,"只取残差 [1, 513)，与原始 512 行一一对应",16,"white","middle")
label(32,674,"示意图未按比例绘制。相邻行须已就绪且可合法读取，运算须逐行独立。",15,"#556b83")
svg.append("</g></svg>")
data="\n".join(svg)+"\n"
ET.fromstring(data)
(ROOT/"reports/padding-20261220.svg").write_text(data)
