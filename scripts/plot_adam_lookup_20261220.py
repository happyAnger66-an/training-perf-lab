"""Render measured combination effects and accepted phase times for 02.213."""
import csv
from pathlib import Path
from xml.etree import ElementTree as ET

ROOT=Path(__file__).resolve().parents[1]/"reports"


def render():
    with (ROOT/"adam-factorial-20261220.csv").open() as f:
        rows=[x for x in csv.DictReader(f) if x["clock"]=="event" and x["tag"]=="both"]
    with (ROOT/"adam-lookup-20261220.csv").open() as f:
        phase={x["case"]:x for x in csv.DictReader(f) if x["lesson"]=="213"}
    assert len(rows)==2
    svg=ET.Element("svg",xmlns="http://www.w3.org/2000/svg",width="1120",height="490",
                   viewBox="0 0 1120 490",role="img")
    ET.SubElement(svg,"title").text="双行回补与校正表联合优化的整步收益及第 256 步回退"
    dark,soft,teal,blue,red="#172f45","#4a6479","#00776d","#4165ae","#ad4b17"
    def rect(x,y,w,h,color):
        ET.SubElement(svg,"rect",x=str(x),y=str(y),width=str(w),height=str(h),fill=color,rx="3")
    def label(x,y,text,size=15,color=dark,weight="400",align="start"):
        ET.SubElement(svg,"text",x=str(x),y=str(y),fill=color,**{"font-size":str(size),
                      "font-weight":weight,"text-anchor":align,
                      "font-family":"Noto Sans CJK SC,Microsoft YaHei,PingFang SC,sans-serif"}).text=text
    rect(0,0,1120,490,"#f6f9fc")
    label(31,42,"两项改动能同时缩短训练步吗？",25,dark,"700")
    label(31,72,"ZW-M890P  ·  BF16 线性层  ·  输入宽 512，输出宽 256  ·  八种行数循环，768 步实测",15,soft)
    rect(22,97,570,315,"#fff")
    rect(605,97,493,315,"#fff")
    label(44,132,"整步耗时  /  μs",18,dark,"700")
    label(626,132,"最终归约与偏差校正核  /  μs",18,dark,"700")
    label(44,159,"02.213  ·  同轮四种配置，横条从零开始",14,soft)
    label(626,159,"02.213  ·  保持双行回补，比较两个表长",14,soft)
    r=rows[0]
    for j,(title,key,col) in enumerate([("完整基线","baseline_us",soft),("仅扩表","table_us",blue),
                                       ("仅双行回补","pair_us",blue),("两项合用","joint_us",teal)]):
        y=185+j*53
        v=float(r[key])
        label(44,y+20,title)
        rect(147,y,10*v,26,col)
        label(160+10*v,y+20,f"{v:.3f}",16,col,"700")
    for j,(key,name) in enumerate([("finish_1_255","1–255 步"),("finish_256_511","256–511 步"),
                                    ("finish_512_767","512–767 步")]):
        x=704+143*j
        for i,col in enumerate((red,teal)):
            row=phase["t540_"+str(i+2)]
            assert row["valid_builds"]=="2"
            v=float(row[key])
            rect(x-42+48*i,346-31*v,36,31*v,col)
            label(x-24+48*i,339-31*v,f"{v:.2f}",14,col,"700","middle")
        label(x,370,name,14,soft,"400","middle")
    for i,(title,col) in enumerate([("256 项表",red),("1024 项表",teal)]):
        rect(728+i*125,387,12,12,col)
        label(747+i*125,399,title,14,soft)
    label(33,452,"组合加速",17,dark,"700")
    for j,row in enumerate(rows):
        label(130+j*239,452,f'02.{row["lesson"]}   {float(row["speed"]):.4f}×',18,teal,"700")
    label(624,452,"256 项表在第 256 步起改用双精度幂函数。",16,red,"700")
    ET.indent(svg)
    return ET.tostring(svg,encoding="unicode")+"\n"


if __name__=="__main__":
    (ROOT/"adam-factorial-20261220.svg").write_text(render())
