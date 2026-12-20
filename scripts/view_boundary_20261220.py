"""Recompute the shape sweep and 2x2 effects from unprofiled samples, offline."""
import csv
from pathlib import Path
from xml.etree import ElementTree

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/"reports"


def rows(n,f):
    home,=(ROOT/"experiments").glob(f"02.{n}-*")
    with (home/"reports"/(f+".csv")).open() as fp:
        return list(csv.DictReader(fp))


def save(name,items):
    with (OUT/name).open("w") as fp:
        writer=csv.DictWriter(fp,fieldnames=items[0],lineterminator="\n")
        writer.writeheader()
        writer.writerows(items)


def effects():
    result=[]
    for n in (155,159):
        sample=rows(n,"runs")+rows(n,"comparison")
        for clock in ("event","wall"):
            for tag in ("42","43","142","143","a","b","both"):
                us={r["case"]:float(r["us"]) for r in sample if r["tag"]==tag and r["clock"]==clock}
                x,y,z,w=[us[k] for k in ("t_full","v_full","t_norm","v_norm")]
                diff=(x-w)-(x-y)-(x-z)
                result.append(dict(lesson=n,clock=clock,tag=tag,baseline=x,view=y,outer=z,both=w,
                                   view_saved=round(x-y,6),outer_saved=round(x-z,6),total_saved=round(x-w,6),
                                   extra_us=round(diff,6),extra_fraction=round(diff/x,6),
                                   close=int(abs(diff/x)<=.03),speed=round(x/w,6)))
    return result


def boundary():
    result=[]
    for n in (145,147,149,151,157):
        configs=rows(n+1,"grids")
        for x in rows(n,"comparison"):
            c=x["case"]
            if x["clock"]!="event" or c[0]!="v":
                continue
            t,p=map(int,c[1:].split("_"))
            def grid(case):
                a,b=[r for r in configs if r["case"]==case]
                assert all(a[k]==b[k] for k in a if k!="tag")
                return a
            base=grid(f"t{t}_{t}")
            candidate=grid(c)
            removed=int(base["fwd_reduce"])-int(candidate["fwd_reduce"])
            result.append(dict(t=t,p=p,lesson=n,old_grid=base["fwd"],new_grid=candidate["fwd"],
                               removed=removed,ratio=x["speed"],a=x["a"],b=x["b"],worst=x["worst"],
                               speed_gate=x["gate"],quality_close=x["close"]))
    return sorted(result,key=lambda x:x["t"])


def chart(scan,combined):
    svg=['<svg xmlns="http://www.w3.org/2000/svg" width="1060" height="770" viewBox="0 0 1060 770">',
         '<rect width="1060" height="770" fill="#f7fafc"/>',
         '<g font-family="system-ui,sans-serif" fill="#16334b">']
    def text(x,y,s,size=16,anchor="start",color="#16334b"):
        svg.append(f'<text x="{x}" y="{y}" fill="{color}" text-anchor="{anchor}" font-size="{size}">{s}</text>')
    def rect(x,y,w,h,c):
        svg.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="{c}"/>')
    text(35,42,"前向借行在哪些形状下有效？",26)
    text(35,75,"ZW-M890P  ·  BF16 单层训练 512 → 256  ·  每列对比相同有效行数  ·  等距列仅表示测点",17)
    def y(ratio):
        return 300-(ratio-1)*900
    for s in (.95,1.,1.05,1.10,1.15,1.2):
        rect(95,y(s),935,1,"#708598" if s==1 else "#d5e0e7")
        text(84,y(s)+5,f"{s:.2f}×",14,"end")
    for i,r in enumerate(scan):
        x=119+i*889/(len(scan)-1)
        speed=float(r["ratio"])
        color="#087564" if r["removed"] else "#b15329"
        rect(x-10,min(y(speed),300),20,max(1,abs(300-y(speed))),color)
        svg.append(f'<circle cx="{x}" cy="{y(speed)}" r="4" fill="{color}"/>')
        text(x,370,str(r["t"]),14,"middle")
    text(96,405,"绿点表示少一次前向归约，橙点表示归约数不变。横轴为有效行数。",16)
    text(96,430,"低于 513 行的输入扩到 513 行，513 行及以上的输入只多借一行。",16)
    rect(35,453,990,1,"#d5e0e7")
    text(35,495,"固定 512 个有效样本，比较四种组合",24)
    text(35,524,"整步设备耗时（μs），越短越好。深色为首次，浅色为倒序复验。",16)
    values=[r for r in combined if r["tag"]=="both" and r["clock"]=="event"]
    for i,(k,name) in enumerate(zip(("baseline","view","outer","both"),
                                    ("原始基线","仅前向借一行","仅反向补外积","同时启用两项"))):
        pos=555+i*48
        text(35,pos+8,name,16)
        for j,r in enumerate(values):
            us=r[k]
            rect(206,pos-10+j*16,us*17,13,"#175978" if not j else "#79b7c9")
            text(218+us*17,pos+1+j*16,f"{us:.3f}",13)
        text(1015,pos+8," / ".join(f'{r["baseline"]/r[k]:.3f}×' for r in values),15,"end")
    text(35,750,"同一任务内已就绪的连续输入，反向仅使用有效行。未计上传、上一层消费和多卡通信。",15)
    svg.append("</g></svg>")
    data="\n".join(svg)+"\n"
    ElementTree.fromstring(data)
    (OUT/"view-boundary-20261220.svg").write_text(data)


if __name__=="__main__":
    sweep=boundary()
    result=effects()
    save("view-boundary-20261220.csv",sweep)
    save("view-factorial-20261220.csv",result)
    chart(sweep,result)
