"""Show paired speedups and rounded holdout errors. Standard library only."""
import csv
from pathlib import Path
from statistics import median
from xml.etree import ElementTree as ET

REPORTS=Path(__file__).resolve().parents[1]/"reports"


def plot():
    with (REPORTS/"two-layer-20261220.csv").open() as f:
        data=list(csv.DictReader(f))
    svg=ET.Element("svg",xmlns="http://www.w3.org/2000/svg",viewBox="0 0 1040 462",
                   width="1040",height="462",style="font:15px sans-serif")
    def rect(x,y,w,h,fill):
        ET.SubElement(svg,"rect",x=str(x),y=str(y),width=str(w),height=str(h),fill=fill)
    def label(x,y,s,size=15,color="#17314c",weight="400"):
        e=ET.SubElement(svg,"text",x=str(x),y=str(y),fill=color,
                        style=f"font-size:{size}px;font-weight:{weight}")
        e.text=s
    def dot(x,y,color):
        ET.SubElement(svg,"circle",cx=str(x),cy=str(y),r="4.5",fill=color)
    rect(0,0,1040,462,"#f6f8fb")
    label(24,38,"Two-layer BF16 training    /    ZW-M890P",24,weight="700")
    label(24,67,"Full gradients vs. fused tail correction   ·   768 steps   ·   4 paired seeds per row")
    label(24,110,"Learning rate / rows",16,weight="700")
    label(245,110,"Speedup: full / fused",16,weight="700")
    label(618,110,"Rounded holdout MSE   (× 10⁻⁵)",16,weight="700")
    def sx(v):
        return 250+1280*(v-.95)
    def ex(v):
        return 626+27*v
    for fn,ticks in ((sx,[1,1.05,1.1,1.15,1.2]),(ex,[0,2,4,6,8,10,12,14])):
        for v in ticks:
            x=fn(v)
            rect(x,125,1,232,"#cedae6")
            label(x-9,378,f"{v:g}",13)
    rect(sx(1.03),125,2,232,"#9eb7bb")
    cases=["Constant / 540","Drop at 513 / 540","Drop at 257 / 540",
           "New seeds / 540","New seeds / 524","New seeds / 556"]
    for j,n in enumerate([227,225,223,229,231,233]):
        rows=[r for r in data if int(r["lesson"])==n]
        assert len(rows)==4
        y=146+38*j
        label(24,y+5,cases[j])
        for i,r in enumerate(rows):
            v=float(r["speed"])
            dot(sx(v),y+(i-1.5)*6,"#127765")
            for key,color,dy in [("full","#3359ac",-6),("joint","#b34a1e",6)]:
                dot(ex(float(r["delivery_"+key])*1e5),y+dy,color)
        label(522,y+5,f'{median(float(r["speed"]) for r in rows):.3f}×',14,"#127765","700")
    label(24,416,"New seeds use the 257 schedule. Speed labels show the median of the four per-seed ratios.",14)
    label(24,441,"MSE uses BF16 rounding at hidden and output boundaries on the CPU. Lower is better.",14)
    dot(795,415,"#3359ac")
    label(808,420,"Full",14)
    dot(877,415,"#b34a1e")
    label(890,420,"Fused tail",14)
    ET.indent(svg)
    return ET.tostring(svg,encoding="unicode")+"\n"


if __name__=="__main__":
    (REPORTS/"two-layer-20261220.svg").write_text(plot())
