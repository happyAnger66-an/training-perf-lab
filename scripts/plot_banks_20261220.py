"""Compare error and estimated one-window costs using the bank summaries."""
import csv
from pathlib import Path
import xml.etree.ElementTree as ET

ROOT=Path(__file__).resolve().parents[1]


def plot():
    with (ROOT/"reports"/"banks-endpoints-20261220.csv").open() as f:
        rows=list(csv.DictReader(f))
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
    teal,blue,orange="#007466","#335cbe","#ae461d"
    rect(0,0,1100,532,"#f4f7fc")
    label(27,38,"How much training data should stay on the device?",25,weight="700")
    label(27,65,"ZW-M890P   /   512 → 512 → 256 ReLU   /   768 steps   /   4,320 rows per group   /   four paired seeds")
    for x in (25,560):
        rect(x,90,515,392,"white")
    label(45,122,"Final MSE as sample diversity increases",18,weight="700")
    label(45,146,"Median over the last five checkpoints, then over seeds",13)
    label(580,122,"Estimated cost for one training window",18,weight="700")
    label(580,146,"Preparation includes one first replay per graph. No upload.",13)
    for x,name,c in [(75,"Rounded validation",blue),(290,"First training group",orange),
                     (608,"Preparation",teal),(790,"Training incl. copies",blue)]:
        rect(x,166,12,12,c)
        label(x+19,177,name,13)
    groups={}
    for row in rows:
        if int(row["lesson"])<=273 and row["banks"]==row["graphs"]:
            groups[int(row["banks"])]=row
    assert sorted(groups)==[1,2,4,8,16,32,96]
    def y(v):
        return 409-(v-.07)*1080
    for i in range(8,27,3):
        line(82,y(i/100),502,y(i/100),"#e1e8ef")
        label(40,y(i/100)+5,f"{i/100:.2f}",13)
    for key,c,dy in (("rounded_validation",blue,-12),("common_train",orange,22)):
        prev=None
        for i,(b,row) in enumerate(sorted(groups.items())):
            value=float(row[key])
            x,h=95+65*i,y(value)
            if prev:
                line(*prev,x,h,c,2)
            ET.SubElement(svg,"circle",cx=str(x),cy=str(h),r="4.5",fill=c)
            label(x,h+dy,f"{value:.3f}",12,c,"600","middle")
            if key=="common_train":
                label(x,437,b,14,anchor="middle")
            prev=x,h
    label(289,464,"Distinct groups (categorical)",13,anchor="middle")
    for idx,n in enumerate((277,279)):
        subset=[row for row in rows if int(row["lesson"])==n]
        assert len(subset)==3
        yy=204+137*idx
        label(580,yy,subset[0]["banks"]+" groups",14,weight="700")
        for j,row in enumerate(subset):
            a=float(row["setup_ms"])
            b=float(row["wall_us"])*.768
            scale=2.08
            assert (a+b)*scale<325
            y0=yy+12+j*32
            label(580,y0+15,["Direct","2 copies","1 copy"][j],13)
            rect(660,y0,a*scale,20,teal)
            rect(660+a*scale,y0,b*scale,20,blue)
            label(670+(a+b)*scale,y0+15,f"{a+b:.1f} ms",13,weight="600")
    label(580,464,"Direct uses one graph per group. Copies reuse one graph.",13)
    label(27,513,"Left: lessons 02.269–273, shared seeds.   Right: 02.277 and 02.279, preparation median + 768 × host time per step.",13)
    ET.indent(svg)
    return ET.tostring(svg,encoding="unicode")+"\n"


if __name__=="__main__":
    (ROOT/"reports"/"banks-20261220.svg").write_text(plot())
