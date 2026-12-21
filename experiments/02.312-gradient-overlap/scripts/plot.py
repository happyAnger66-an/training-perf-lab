"""Render the 33rd step from a fixed rank and seed, using actual kernel intervals."""
import csv
import json
from pathlib import Path
from xml.etree import ElementTree as ET

ROOT = Path(__file__).resolve().parents[1]


def plot():
    with (ROOT/"reports/traces.csv").open() as f:
        biases = {r["mode"]:float(r["bias"]) for r in csv.DictReader(f)
                  if r["rows"]=="2048" and r["seed"]=="42" and r["rank"]=="0"}
    rows = {r["mode"]: r for r in map(json.loads, (ROOT/"data/measure/rank-0.jsonl").read_text().splitlines())
            if r["rows"] == 2048 and r["round"] == 5}
    svg = ET.Element("svg", xmlns="http://www.w3.org/2000/svg", width="1030", height="485",
                     viewBox="0 0 1030 485", style="font:14px sans-serif")
    def box(x,y,w,h,color):
        return ET.SubElement(svg, "rect", x=str(x), y=str(y), width=str(w), height=str(h), fill=color)
    def label(x,y,txt,size=14,weight=400,color="#22334e"):
        e = ET.SubElement(svg, "text", x=str(x), y=str(y), fill=color,
                          style=f"font-size:{size}px;font-weight:{weight}")
        e.text=txt
    box(0,0,1030,485,"#f7f9fc")
    label(24,34,"When can the first AllReduce start?",24,700)
    label(24,58,"ZW-M890P  /  2 ranks  /  2,048 rows per rank  /  rank 0, seed 42, step 33",14)
    colors = ["#246595","#86acc4","#bf5213"]
    for i,txt in enumerate(["GEMM","Other compute","PCCL AllReduce"]):
        box(24+205*i,77,16,13,colors[i])
        label(47+205*i,89,txt)
    x = lambda us: 156+3*us
    for j,(mode,title) in enumerate([("flat","One bucket"),("late","Two, late"),("wait","Two, wait"),("early","Two, overlap")]):
        r=rows[mode]
        assert abs(biases[mode]) < .05
        y = 108+79*j
        box(16,y,998,71,"#ffffff")
        label(26,y+26,title,15,700)
        label(26,y+50,mode,13,400,"#62738d")
        for t in range(0,281,40):
            box(x(t),y+5,1,62,"#e1e8ee")
        events = [(r["labels"][k],t,d) for k,_,t,d in r["events"]]
        kernels = [t for name,t,_ in events if "allreduce" not in name.lower()]
        assert len(kernels)%64 == 0
        n=len(kernels)//64
        start, end = kernels[32*n], kernels[33*n]
        assert end-start < 280
        count=0
        for name,t,d in events:
            if not start <= t < end:
                continue
            ar="allreduce" in name.lower()
            count+=int(ar)
            color=colors[2 if ar else 0 if "gemm" in name else 1]
            rect=box(x(t-start),y+(39 if ar else 10),3*d,22,color)
            ET.SubElement(rect,"title").text=f"{name[:55]}  {t-start:.2f}–{t+d-start:.2f} us"
        assert count==(1 if mode=="flat" else 2)
    for t in range(0,281,40):
        label(x(t)-8,442,str(t),13)
    label(24,442,"Time (µs)",13)
    label(24,469,"Each row starts at its first compute kernel. Vertical alignment within a row indicates overlap. Timings for ranking use separate runs.",13)
    return ET.tostring(svg,encoding="unicode")+"\n"


if __name__ == "__main__":
    (ROOT/"reports/timeline.svg").write_text(plot())
