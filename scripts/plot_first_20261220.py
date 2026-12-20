"""First useful training window, paired seed results for the initial sweep."""
import csv
from pathlib import Path
import xml.etree.ElementTree as ET

ROOT=Path(__file__).resolve().parents[1]


def plot():
    with (ROOT/"reports"/"first-summary-20261220.csv").open() as f:
        rows=list(csv.DictReader(f))
    with (ROOT/"reports"/"first-pairs-20261220.csv").open() as f:
        pairs=list(csv.DictReader(f))
    svg=ET.Element("svg",xmlns="http://www.w3.org/2000/svg",width="1100",height="532",
                   viewBox="0 0 1100 532",style="font:14px sans-serif")
    def rect(x,y,w,h,c):
        ET.SubElement(svg,"rect",x=str(x),y=str(y),width=str(w),height=str(h),fill=c)
    def label(x,y,value,size=14,color="#192f47",weight="400",anchor="start"):
        e=ET.SubElement(svg,"text",x=str(x),y=str(y),fill=color,
                        style=f"font-size:{size}px;font-weight:{weight};text-anchor:{anchor}")
        e.text=str(value)
    def line(x1,y1,x2,y2,color,width=1):
        ET.SubElement(svg,"line",x1=str(x1),y1=str(y1),x2=str(x2),y2=str(y2),
                      stroke=color,**{"stroke-width":str(width)})
    teal,blue,orange="#007466","#335cbe","#b34615"
    rect(0,0,1100,532,"#f4f7fc")
    label(27,38,"When is one reusable graph worth the extra copy?",25,weight="700")
    label(27,65,"ZW-M890P   /   768 useful training steps   /   8 steps per group   /   4 paired seeds   /   data already on device")
    for x in (25,560):
        rect(x,90,515,390,"white")
    label(45,122,"Graph preparation + first training window",18,weight="700")
    label(45,146,"Median elapsed time in ms, including the first graph replay",13)
    label(580,122,"Time saved with one graph",18,weight="700")
    label(580,146,"All four seeds must exceed 3% to pass. Right is faster.",13)
    for x,name,c in [(102,"One graph per group",blue),(308,"One graph + copy",teal)]:
        rect(x,164,12,12,c)
        label(x+19,175,name,13)
    label(48,178,"Groups",12)
    label(580,178,"Groups",12)
    initial=[r for r in rows if int(r["lesson"])<=293 and r["case"]!="t540_1"]
    seq=sorted((int(r["banks"]),r["lesson"]) for r in initial if r["case"]=="t540_0")
    assert [n for n,_ in seq]==[1,2,4,8,16,96]
    largest=max(float(r["total_ms"]) for r in initial)
    dots={lesson:[float(p["paired_drop"])*100 for p in pairs
                  if p["case"]=="t540_2" and p["lesson"]==lesson] for _,lesson in seq}
    left=min(-5,min(min(v) for v in dots.values())-1)
    right=max(5,max(max(v) for v in dots.values())+1)
    def pos(v):
        return 654+(v-left)/(right-left)*331
    line(pos(0),194,pos(0),451,"#92a7c2")
    line(pos(3),194,pos(3),451,orange,2)
    label(pos(3),184,"3%",13,orange,"600","middle")
    label(pos(0),467,"0%",12,anchor="middle")
    label(pos(right),467,f"{right:.0f}%",12,anchor="middle")
    label(1008,178,"Pass",12)
    for i,(groups,lesson) in enumerate(seq):
        y=207+i*45
        label(68,y+7,groups,15,weight="600",anchor="middle")
        label(603,y+7,groups,15,weight="600",anchor="middle")
        for j,r in enumerate(sorted((r for r in initial if r["lesson"]==lesson),key=lambda r:r["case"])):
            value=float(r["total_ms"])
            w=value*356/largest
            rect(100,y-14+17*j,w,14,[blue,teal][j])
            label(107+w,y-2+17*j,f"{value:.2f}",12,weight="600")
        values=dots[lesson]
        assert len(values)==4
        passed=min(values)>3
        line(pos(min(values)),y+2,pos(max(values)),y+2,"#9cb2c9",2)
        for j,v in enumerate(values):
            ET.SubElement(svg,"circle",cx=str(pos(v)),cy=str(y-8.5+7*j),
                          r="3.7",fill=teal if v>3 else orange,stroke="white")
        label(1020,y+6,"Yes" if passed else "No",13,teal if passed else orange,"600","middle")
    label(27,510,"Lessons 02.283–293. One device copy per eight steps. Timings exclude setup of the training data and the three eager warm-up groups.",13)
    ET.indent(svg)
    return ET.tostring(svg,encoding="unicode")+"\n"


if __name__=="__main__":
    (ROOT/"reports"/"first-20261220.svg").write_text(plot())
