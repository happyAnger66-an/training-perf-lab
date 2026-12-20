"""Build the AdamW overnight figure from verified lesson CSVs, using stdlib only."""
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
           '<title>AdamW update accuracy, feedback and measured speedups</title>',
           '<rect width="1120" height="534" fill="#f5f8fb"/>',
           '<g font-family="DejaVu Sans, sans-serif">']
    add = out.append

    def label(x, y, value, size=13, color=INK, bold=False, anchor="start"):
        add(f'<text x="{x:.2f}" y="{y:.2f}" text-anchor="{anchor}" font-size="{size}" '
            f'font-weight="{700 if bold else 400}" fill="{color}">{escape(str(value))}</text>')

    def line(x1, y1, x2, y2, color="#d4dfe9", width=1):
        add(f'<path d="M{x1:.2f} {y1:.2f} L{x2:.2f} {y2:.2f}" stroke="{color}" stroke-width="{width}"/>')

    def draw(x, title, subtitle, rows, ticks, low, high, steps, series):
        add(f'<rect x="{x}" y="78" width="524" height="276" rx="12" fill="white"/>')
        label(x+22, 107, title, 17, bold=True)
        label(x+22, 128, subtitle, 12, GRAY)
        left = x+76
        px = lambda i: left+416*math.log2(i)/math.log2(steps[-1])
        py = lambda v: 292-136*math.log(v/low)/math.log(high/low)
        for v in ticks:
            line(left, py(v), left+416, py(v))
            label(left-11, py(v)+4, f"{v:g}", 11, GRAY, anchor="end")
        for i in steps:
            label(px(i), 310, i, 11, GRAY, anchor="middle")
        label(x+21, 310, "Step", 11, GRAY)
        for j, (name, mode, key, color) in enumerate(series):
            values = {int(r["i"]): float(r[key]) for r in rows if r["mode"] == mode}
            points = [(px(i),py(values[i])) for i in steps]
            assert all(155 <= y <= 293 for _, y in points)
            for a,b in zip(points,points[1:]):
                line(*a,*b,color,2.5)
            for cx,cy in points:
                add(f'<circle cx="{cx:.2f}" cy="{cy:.2f}" r="4" fill="{color}"/>')
            label(left+181*j, 336, name, 12, color, True)

    label(28, 35, "AdamW   /   Precision and training feedback", 24, bold=True)
    label(29, 59, "ZW-M890P    •    BF16 inputs and published weights    •    FP32 master weights and moments    •    4 seeds", 13, GRAY)
    draw(26, "Open loop   /   Weight error vs. FP64",
         "Zero moments at start. Median relative L2. Both axes logarithmic.",
         [r for r in read(93,"trajectory") if r["case"] == "cold"],
         [1e-8,1e-7,1e-6,1e-5],1e-8,1e-5,[1,2,8,32,128],
         [("Original FP32","base","w_rel",BLUE),("Revised update","both","w_rel",TEAL)])
    draw(570, "Closed loop   /   Linear regression",
         "Merged lookup update. Median MSE. Both axes logarithmic.",
         read(99,"trajectory"),[.001,.01,.1,1,10],.001,10,[1,8,32,128,256],
         [("Held out","combo","test",BLUE),("Training","combo","train",TEAL)])
    label(28,386,"Time ratio   /   Separate FP64 correction divided by merged lookup",17,bold=True)
    label(29,409,"Above 1.00x means faster. The 4096 x 4096 case did not meet the 3% threshold.",13,GRAY)
    small = read(95,"comparison")[0]
    large = next(r for r in read(97,"comparison") if r["case"]=="gauss" and r["stage"]=="chain")
    feedback = read(99,"comparison")[0]
    for i,(name,row) in enumerate([("Open loop, 256 x 512, cold",small),
                                    ("Single step, 4096 x 4096, Gaussian",large),
                                    ("Closed loop, 256 x 512",feedback)]):
        y = 437+32*i
        ratio = float(row["both_us"])/float(row["combo_us"])
        start = 328
        end = start+2200*(ratio-1)
        assert start < end < 950
        label(29,y+4,name,13)
        line(start,y,952,y,"#dce5ec",9)
        line(start,y,end,y,TEAL if ratio>1.03 else GRAY,9)
        label(1045,y+5,f"{ratio:.3f}x",15,INK,True,"end")
    out.append("</g></svg>")
    return "\n".join(out)+"\n"


if __name__ == "__main__":
    print(figure(),end="")
