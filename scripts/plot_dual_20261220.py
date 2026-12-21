"""Draw the actual transfer and kernel intervals on one shared time scale."""
import csv
import json
from pathlib import Path
import xml.etree.ElementTree as ET

ROOT=Path(__file__).resolve().parents[1]
SERIES=[(300,2,"D2D / one stream"),(300,3,"D2D / two streams"),
        (304,2,"Pinned H2D / one stream"),(304,3,"Pinned H2D / two streams")]


def sample(n,case,tag):
    trace,=(ROOT/"experiments").glob(f"02.{n}-*")
    name=f"t540_{case}"
    with (trace/"reports"/"summary.csv").open() as f:
        metric,=[r for r in csv.DictReader(f) if r["case"]==name and r["tag"]==tag]
    run="measure" if tag=="a" else "replicate"
    data=trace/"data"/run/"events.jsonl"
    row,=[x for x in map(json.loads,data.read_text().splitlines()) if x["case"]==name]
    kernels,transfers=[],[]
    for idx,t,d in row["events"]:
        bucket=transfers if row["labels"][idx][0]=="memcpy" else kernels
        bucket.append((t,d))
    assert len(kernels)==6912 and len(transfers)==96
    return kernels,transfers,metric


def plot():
    svg=ET.Element("svg",xmlns="http://www.w3.org/2000/svg",width="1100",height="696",
                   viewBox="0 0 1100 696",style="font:14px sans-serif")
    def rect(x,y,w,h,c):
        ET.SubElement(svg,"rect",x=str(x),y=str(y),width=str(w),height=str(h),fill=c)
    def label(x,y,value,size=14,color="#192f47",weight="400",anchor="start"):
        e=ET.SubElement(svg,"text",x=str(x),y=str(y),fill=color,
                        style=f"font-size:{size}px;font-weight:{weight};text-anchor:{anchor}")
        e.text=str(value)
    def line(x1,y1,x2,y2,color,width=1):
        ET.SubElement(svg,"line",x1=str(x1),y1=str(y1),x2=str(x2),y2=str(y2),
                      stroke=color,**{"stroke-width":str(width)})

    color="#145993"
    mint="#00776b"
    amber="#cf621e"
    rect(0,0,1100,696,"#f4f7fb")
    label(28,40,"How much transfer time overlaps training?",26,weight="700")
    label(28,67,"ZW-M890P   /   2 buffers   /   6.33 MiB per transfer   /   8 training steps per group   /   steady-state trace",15)
    label(28,94,"Zero marks the first kernel of group 41. All rows use the same scale. Empty space means no event on that track.",13)
    left,right=-200,1400
    def axis(t):
        return 153+(t-left)*.56
    for i,(lesson,case,title) in enumerate(SERIES):
        tag="a"
        kernels,copies,m=sample(lesson,case,tag)
        base=kernels[40*72][0]
        y=116+126*i
        rect(25,y,1050,116,"white")
        label(42,y+25,title,16,weight="700")
        ratio=float(m["overlap_us"])/float(m["copy_us"])
        assert int(m["flag"])==0
        label(1050,y+25,f"{ratio:.1%} of transfer time overlaps kernels across the full trace",14,mint,"600","end")
        for k in range(left,right+1,200):
            x=axis(k)
            line(x,y+38,x,y+103,"#a3b4c6" if k==0 else "#dbe4ee")
        for j,(desc,events) in enumerate((("Compute",kernels),("Copy",copies))):
            yy=y+43+34*j
            label(42,yy+17,desc,14)
            rect(axis(left),yy,axis(right)-axis(left),23,"#edf3fa")
            for q,(t,duration) in enumerate(events):
                start=max(left,t-base)
                end=min(right,t+duration-base)
                if end>start:
                    fill=amber if j else (color if (q//72)%2==0 else mint)
                    rect(axis(start),yy,axis(end)-axis(start),23,fill)
    for k in range(left,right+1,200):
        label(axis(k),637,k,13,anchor="middle")
    label(46,637,"Time (μs)",13)
    label(28,674,"Blue and green alternate by compute group. Orange marks a transfer. Data from 02.300 and 02.304, build A.",13)
    ET.indent(svg)
    return ET.tostring(svg,encoding="unicode")+"\n"


if __name__=="__main__":
    (ROOT/"reports"/"dual-20261220.svg").write_text(plot())
