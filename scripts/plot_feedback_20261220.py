"""Build the feedback training figure from verified lesson CSVs, using stdlib only."""
import csv
import math
from pathlib import Path
from xml.sax.saxutils import escape

ROOT = Path(__file__).resolve().parents[1]
BLUE, TEAL, INK, GRAY = "#2c57b4", "#007c70", "#162d45", "#4f6379"


def read(lesson, table):
    file, = (ROOT / "experiments").glob(f"02.{lesson}-*/reports/{table}.csv")
    with file.open() as stream:
        return list(csv.DictReader(stream))


def figure():
    out = ['<svg xmlns="http://www.w3.org/2000/svg" width="1120" height="534" viewBox="0 0 1120 534" role="img">',
           '<title>Holdout loss by learning rate and static padding speedups</title>',
           '<rect width="1120" height="534" fill="#f5f8fb"/>',
           '<g font-family="DejaVu Sans, sans-serif">']
    add = out.append

    def label(x, y, value, size=13, color=INK, bold=False, anchor="start"):
        add(f'<text x="{x:.2f}" y="{y:.2f}" text-anchor="{anchor}" font-size="{size}" '
            f'font-weight="{700 if bold else 400}" fill="{color}">{escape(str(value))}</text>')

    def line(x1, y1, x2, y2, color="#d4dfe9", width=1):
        add(f'<path d="M{x1:.2f} {y1:.2f} L{x2:.2f} {y2:.2f}" stroke="{color}" stroke-width="{width}"/>')

    label(29,36,"Training feedback   /   One teacher, three batch sizes",23,bold=True)
    label(29,60,"ZW-M890P    •    256 × 512 weights    •    4 seeds    •    2,048 shared holdout rows    •    Lt forward",13,GRAY)
    label(29,89,"Median holdout MSE   /   log scale",14,INK,True)
    for j,(color,title) in enumerate(((BLUE,"Fixed 0.001"),(TEAL,"0.001 → 0.0001 at step 257"))):
        x=600+j*177
        line(x,84,x+22,84,color,4)
        label(x+30,89,title,13,color,True)
    for j,t in enumerate((128,512,1024)):
        x=23+361*j
        add(f'<rect x="{x}" y="106" width="350" height="273" rx="10" fill="white"/>')
        label(x+16,135,f"{t} rows per batch",17,INK,True)
        px=lambda i: x+53+275*i/768
        py=lambda v: 156+(1-math.log10(v))*25
        for power in (0,-2,-4,-6):
            y=py(10**power)
            line(px(0),y,px(768),y)
            label(x+46,y+4,f"1e{power}",11,GRAY,anchor="end")
        for i in (0,256,512,768):
            label(px(i),354,i,11,GRAY,anchor="middle")
        line(px(256),156,px(256),331,"#dc8138",1.5)
        for lesson,color in ((121,BLUE),(123,TEAL)):
            rows=[r for r in read(lesson,"trajectory") if r["mode"]=="lt" and r["case"]==f"t{t}"]
            pts=[(px(int(r["i"])),py(float(r["test"]))) for r in rows]
            assert len(pts)==10 and all(156<=y<=331 for _,y in pts)
            for a,b in zip(pts,pts[1:]):
                line(*a,*b,color,2.2)
            for cx,cy in pts:
                add(f'<circle cx="{cx:.2f}" cy="{cy:.2f}" r="3" fill="{color}"/>')
        label(x+17,354,"Step",11,GRAY)
    label(29,406,"Static padding   /   512 useful rows → 1,024 physical rows",17,INK,True)
    for j,r in enumerate(row for row in read(125,"padding") if row["clock"]=="event"):
        a,b,q=(float(r[k]) for k in ("base","padded","speed"))
        label(29+j*535,445,f"{r['mode']}     {a:.2f} → {b:.2f} µs per step     {q:.3f}×",18,(BLUE,TEAL)[j],True)
    label(29,483,"Top: 02.121 and 02.123, sampled checkpoints. The vertical line marks the last step before the learning rate changes.",13,GRAY)
    label(29,507,"Bottom: 02.125, static inputs and labels already on device. Dynamic packing and transfer costs are excluded.",13,GRAY)
    return "\n".join(out+["</g></svg>"])+"\n"


if __name__ == "__main__":
    (ROOT/"reports/feedback-20261220.svg").write_text(figure())
