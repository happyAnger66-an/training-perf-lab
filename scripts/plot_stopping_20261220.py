"""Plot validation trajectories and the cost of confirmation using archived raw data."""
import csv
from pathlib import Path
from statistics import median
import xml.etree.ElementTree as ET

ROOT=Path(__file__).resolve().parents[1]


def read(n,table):
    directory,=(ROOT/"experiments").glob(f"02.{n}-*")
    with (directory/"reports"/(table+".csv")).open() as f:
        return list(csv.DictReader(f))


def plot():
    svg=ET.Element("svg",xmlns="http://www.w3.org/2000/svg",width="1060",height="490",
                   viewBox="0 0 1060 490",style="font:14px sans-serif")
    def rect(x,y,w,h,c):
        ET.SubElement(svg,"rect",x=str(x),y=str(y),width=str(w),height=str(h),fill=c)
    def label(x,y,value,size=14,color="#192f47",weight="400"):
        e=ET.SubElement(svg,"text",x=str(x),y=str(y),fill=color,
                        style=f"font-size:{size}px;font-weight:{weight}")
        e.text=value
    def line(x1,y1,x2,y2,color,width=1,dash="none"):
        ET.SubElement(svg,"line",x1=str(x1),y1=str(y1),x2=str(x2),y2=str(y2),
                      stroke=color,**{"stroke-width":str(width),"stroke-dasharray":dash})
    rect(0,0,1060,490,"#f6f9fc")
    label(26,37,"When is training good enough?",25,weight="700")
    label(26,63,"ZW-M890P   /   BF16 two-layer ReLU   /   540 rows per step on average")
    label(26,105,"Validation MSE across 32 teachers",18,weight="700")
    label(616,105,"Online stopping time with validation",18,weight="700")
    label(616,132,"Drop at 65, check every 8 steps, 8 teachers")
    steps=[64,80,96,112,128,144,160,192,256,384,512,768]
    by_step={(i,t):[] for i in (0,1) for t in steps}
    for n in range(253,268,2):
        for v in read(n,"windows"):
            if int(v["steps"]) in steps:
                by_step[int(v["case"][-1]),int(v["steps"])].append(float(v["valid"]))
    def sx(t):
        import math
        return round(87+469*math.log(t/64,12),3)
    def sy(v):
        return round(384-7250*(v-.22),3)
    for v in (.22,.23,.24,.25):
        line(87,sy(v),556,sy(v),"#a45020" if v==.23 else "#cfdbe7",1,"5 3" if v==.23 else "none")
        label(37,sy(v)+5,f"{v:.2f}")
    for t in (64,80,96,128,192,256,384,512,768):
        label(sx(t)-11,407,str(t),13)
    label(232,430,"Training steps (log scale)")
    for i,color in enumerate(("#2958a6","#127760")):
        label(90+185*i,135,("Drop at 257","Drop at 65")[i],15,color,"600")
        points=[]
        for t in steps:
            assert len(by_step[i,t])==32
            x,y=sx(t),sy(median(by_step[i,t]))
            points.append(f"{x},{y}")
            ET.SubElement(svg,"circle",cx=str(x),cy=str(y),r="3.5",fill=color)
        ET.SubElement(svg,"polyline",points=" ".join(points),stroke=color,
                      fill="none",**{"stroke-width":"2.5"})
    label(420,sy(.23)-7,"target 0.23",13,"#a45020")
    live=[x for n in (259,261) for x in read(n,"online") if x["case"]=="t540_1" and x["grid"]=="0"]
    for i,(mode,name) in enumerate([("first","First hit"),("twice","Two in a row"),("margin","Threshold 0.228")]):
        a=[x for x in live if x["mode"]==mode]
        assert len(a)==8
        ms=median(float(x["wall_us"]) for x in a)/1000
        confirmed=sum(int(x["confirmed"]) for x in a)
        y=182+i*81
        label(616,y,name,15,weight="600")
        label(812,y,f"{confirmed}/8 confirmed on test",14)
        rect(616,y+10,320,20,"#dae5ed")
        rect(616,y+10,round(32*ms,2),20,"#127760")
        label(948,y+26,f"{ms:.3f} ms",15)
    label(616,411,"Time includes synchronous stopping decisions.")
    label(26,465,"Medians at sampled steps. The independent test set is never used to choose a stopping step.",14,"#47607a")
    ET.indent(svg)
    return ET.tostring(svg,encoding="unicode")+"\n"


if __name__=="__main__":
    (ROOT/"reports/stopping-20261220.svg").write_text(plot())
