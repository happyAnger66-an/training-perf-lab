"""Build the Lt transfer figure from verified lesson CSVs, using stdlib only."""
import csv
import math
from statistics import median
from pathlib import Path
from xml.sax.saxutils import escape

ROOT = Path(__file__).resolve().parents[1]
BLUE, TEAL, INK, GRAY = "#2c57b4", "#007c70", "#162d45", "#4f6379"


def read(lesson, table):
    file, = (ROOT / "experiments").glob(f"02.{lesson}-*/reports/{table}.csv")
    with file.open() as stream:
        return list(csv.DictReader(stream))


def bounds():
    # a = ||A||, e = ||A - R|| / ||R||. Bound ||R|| by the triangle inequality.
    # Use unrounded JSON records, pairing all errors before taking medians.
    import json
    folder, = (ROOT / "experiments").glob("02.111-*/data")
    points = []
    for file in sorted(folder.glob("*/run-*.jsonl")):
        for row in map(json.loads, file.read_text().splitlines()):
            if row["mode"] != "addmm" or row["round"] != 1:
                continue
            for check in row["checks"]:
                i, a = check["i"], check["ref"]
                err = {x["mode"]: x["dw_rel"] for x in row["matched"] if x["i"] == i}
                assert err["addmm"] == err["lt"] and 0 <= err["lt"] < 1
                low, high = a / (1 + err["lt"]), a / (1 - err["lt"])
                item = dict(t=int(row["case"][1:]), seed=row["seed"], step=i,
                            reference_min=low, reference_max=high)
                for key in ("separate", "lt"):
                    item[key+"_min"] = low * err[key]
                    item[key+"_max"] = high * err[key]
                    item[key+"_rel"] = err[key]
                points.append(item)
    assert len(points) == len({(p["t"],p["seed"],p["step"]) for p in points}) == 80
    return sorted(points, key=lambda p: (p["t"],p["step"],p["seed"]))


def figure(points):
    out = ['<svg xmlns="http://www.w3.org/2000/svg" width="1120" height="534" viewBox="0 0 1120 534" role="img">',
           '<title>Training speed ratios and absolute gradient error bounds</title>',
           '<rect width="1120" height="534" fill="#f5f8fb"/>',
           '<g font-family="DejaVu Sans, sans-serif">']
    add = out.append

    def label(x, y, value, size=13, color=INK, bold=False, anchor="start"):
        add(f'<text x="{x:.2f}" y="{y:.2f}" text-anchor="{anchor}" font-size="{size}" '
            f'font-weight="{700 if bold else 400}" fill="{color}">{escape(str(value))}</text>')

    def line(x1, y1, x2, y2, color="#d4dfe9", width=1):
        add(f'<path d="M{x1:.2f} {y1:.2f} L{x2:.2f} {y2:.2f}" stroke="{color}" stroke-width="{width}"/>')

    label(29, 36, "Where does the time go?   /   Training a linear layer", 23, bold=True)
    label(30, 60, "ZW-M890P   •   Eager execution   •   Same-run time ratios   •   Four seeds, two builds", 13, GRAY)
    for x in (26,570):
        add(f'<rect x="{x}" y="80" width="524" height="365" rx="12" fill="white"/>')
    label(48, 111, "Step time ratio   /   baseline ÷ candidate", 17, bold=True)
    label(48, 136, "Left edge = 1.00×     •     Marker = 1.03× threshold", 12, GRAY)
    for j, (n, name, color) in enumerate(((111,"Lt, small",BLUE), (113,"Lt, wide",BLUE),
                                          (115,"Skip store, wide",TEAL))):
        for r in read(n,"comparison"):
            if r["clock"] != "event":
                continue
            i = {111:0,113:4,115:6}[n]+[32,128,512,1024].index(int(r["case"][1:]))-(1 if j else 0)
            y = 172 + 34*i
            value = float(r["eager_speed"])
            label(48,y+4,name,13,color,True)
            label(224,y+4,r["case"][1:],13,GRAY,anchor="end")
            end = 242 + 2310*(value-1)
            assert 242 < end < 454
            line(242,y,end,y,color,11)
            label(end+7,y+4,f"{value:.3f}×",12)
    line(311.3,151,311.3,426,"#dc8138",1.6)
    label(224,153,"T",11,GRAY,anchor="end")
    label(591,111,"Late-step gradient error   /   small matrix",17,bold=True)
    label(592,136,"Step 256   •   Absolute L2 error bounds, median by seed",12,GRAY)
    for x,name in [(608,"T"),(682,"Round first"),(848,"Direct Lt"),(984,"Ratio")]:
        label(x,172,name,13,GRAY,True)
    for j,t in enumerate((32,128,512,1024)):
        y=211+48*j
        p=[x for x in points if x["t"]==t and x["step"]==256]
        assert len(p)==4
        line(592,y+14,1070,y+14)
        label(608,y,t,14,INK,True)
        for x,key,col in [(682,"separate",BLUE),(848,"lt",TEAL)]:
            lo,hi=[median(v[key+"_"+tag] for v in p) for tag in ("min","max")]
            lo,hi=math.floor(lo*1000)/1000,math.ceil(hi*1000)/1000
            label(x,y,f"{lo:.3f}–{hi:.3f}",13,col,True)
        ratio=median(v["separate_rel"]/v["lt_rel"] for v in p)
        label(984,y,f"{ratio:.1f}×",14,INK,True)
    label(592,397,"Ratio = median of paired errors, before clipping.",12,GRAY)
    label(592,419,"Reference uses identical BF16 inputs in FP64.",12,GRAY)
    label(29,478,"Small: 256 × 512 weights, 256 steps.   Wide: 4096 × 4096 weights, 32 steps.   T = rows per batch.",14)
    label(29,504,"Lt replaces addmm. Skip store uses Lt in both paths and requires that no one reads the clipped gradient.",13,GRAY)
    return "\n".join(out+["</g></svg>"])+"\n"


if __name__ == "__main__":
    rows = bounds()
    with (ROOT/"reports/gradient-bounds-20261220.csv").open("w") as stream:
        writer=csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    (ROOT/"reports/lt-transfer-20261220.svg").write_text(figure(rows))
