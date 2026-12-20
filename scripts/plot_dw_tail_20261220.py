"""Render the 511-row transfer model and the four held-out shapes as standalone SVG."""
from pathlib import Path
from xml.etree import ElementTree as ET

from dw_tail_prediction_20261220 import model, predict

ROOT=Path(__file__).resolve().parents[1]


def render():
    rows=list(predict())
    assert len(rows)==11
    a,b,m,_=model()
    svg=ET.Element("svg",xmlns="http://www.w3.org/2000/svg",viewBox="0 0 1080 465",
                   width="1080",height="465",role="img")
    ET.SubElement(svg,"title").text="固定 K=511 的训练加速比与四个留出点"
    ET.SubElement(svg,"desc").text="555 行预测 1.0322 倍，实测 1.0260 倍，落在 1.03 倍门槛下方。"
    ink,gray,teal,orange,blue="#182c40","#526680","#00766c","#a84111","#3453ad"
    ET.SubElement(svg,"rect",width="1080",height="465",fill="#f8fafc")
    def label(x,y,text,size=14,color=ink,align="start",weight="400"):
        ET.SubElement(svg,"text",x=str(x),y=str(y),fill=color,
                      **{"font-size":str(size),"text-anchor":align,"font-weight":weight,
                         "font-family":"Noto Sans CJK SC,Microsoft YaHei,PingFang SC,sans-serif"}).text=text
    def line(x,y,r,t,color="#d2dbe5",dash="none"):
        ET.SubElement(svg,"line",x1=str(x),y1=str(y),x2=str(r),y2=str(t),stroke=color,
                      **{"stroke-dasharray":dash})
    def dot(x,y,color):
        ET.SubElement(svg,"circle",cx=str(x),cy=str(y),r="5",fill=color,stroke="#fff")
    label(32,39,"回补行数如何影响训练整步加速",24,ink,weight="700")
    label(32,67,"ZW-M890P   ·   H = 512，O = 256   ·   主 GEMM 固定 511 行   ·   有效行数 T = 511 + R",15,gray)
    label(32,109,"完整 dW 耗时 / 回补后耗时",15,ink,weight="600")
    dot(312,104,blue)
    label(324,109,"拟合点")
    dot(403,104,teal)
    label(415,109,"留出点")
    line(493,104,525,104,gray)
    label(535,109,"模型")
    x=lambda r:78+8.25*r
    y=lambda s:372-1200*(s-.97)
    for v in (.98,1,1.03,1.06,1.09,1.12,1.15):
        col=orange if v==1.03 else gray
        line(x(0),y(v),x(66),y(v),orange if v==1.03 else "#d2dbe5","6 4" if v==1.03 else "none")
        label(68,y(v)+5,f"{v:.2f}×",13,col,"end")
    for r in range(0,65,8):
        label(x(r),393,str(r),13,gray,"middle")
    label(346,422,"回补行数 R",14,gray,"middle")
    points=" ".join(f"{x(r):.2f},{y(m/(m-a*r-b)):.2f}" for r in range(4,65))
    ET.SubElement(svg,"polyline",points=points,fill="none",stroke=gray,**{"stroke-width":"2"})
    for v in rows:
        dot(x(v["r"]),y(v["speed"]),blue if v["split"]=="fit" else teal)
    line(649,98,649,417)
    label(680,109,"留出形状的预测与实测",17,ink,weight="600")
    for px,title in zip((699,758,851,957),("T","R","预测","实测")):
        label(px,151,title,14,gray,"middle")
    for i,v in enumerate(rows[-4:]):
        yy=190+42*i
        miss=v["pred_pass"]!=v["observed_pass"]
        line(676,yy-26,1045,yy-26)
        for px,value in zip((699,758,851,957),(str(v["t"]),str(v["r"]),
                           f'{v["pred_speed"]:.4f}×',f'{v["speed"]:.4f}×')):
            label(px,yy,value,16,orange if miss else ink,"middle","700" if miss else "400")
    miss,=[r for r in rows if r["split"]=="heldout" and r["pred_pass"]!=r["observed_pass"]]
    assert miss["error_us"]<0
    label(680,363,f'{miss["t"]} 行是唯一误判的形状',17,orange,weight="700")
    label(680,392,f'节省量高估 {-miss["error_us"]:.3f} μs，预测值与实测值',15,gray)
    label(680,415,"分处 1.03× 门槛的两侧。",15,gray)
    ET.indent(svg)
    return ET.tostring(svg,encoding="unicode")+"\n"


if __name__=="__main__":
    (ROOT/"reports/dw-tail-prediction-20261220.svg").write_text(render())
