"""Build the feedback training figure from verified lesson CSVs, using stdlib only."""
import csv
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
           '<title>Feedback training costs, graph replay and residual accuracy</title>',
           '<rect width="1120" height="534" fill="#f5f8fb"/>',
           '<g font-family="DejaVu Sans, sans-serif">']
    add = out.append

    def label(x, y, value, size=13, color=INK, bold=False, anchor="start"):
        add(f'<text x="{x:.2f}" y="{y:.2f}" text-anchor="{anchor}" font-size="{size}" '
            f'font-weight="{700 if bold else 400}" fill="{color}">{escape(str(value))}</text>')

    def line(x1, y1, x2, y2, color="#d4dfe9", width=1):
        add(f'<path d="M{x1:.2f} {y1:.2f} L{x2:.2f} {y2:.2f}" stroke="{color}" stroke-width="{width}"/>')

    label(28, 35, "Training a linear layer   /   Baselines, replay and rounding", 24, bold=True)
    label(29, 58, "ZW-M890P   •   128 × 512 × 256   •   256 steps   •   BF16 activations   •   FP32 master weights   •   4 seeds", 13, GRAY)
    for x in (26, 570):
        add(f'<rect x="{x}" y="79" width="524" height="306" rx="12" fill="white"/>')
    label(48, 110, "Closed-loop time per step", 18, bold=True)
    label(48, 132, "02.101   /   Unprofiled device events, µs", 13, GRAY)
    event, = [r for r in read(101, "comparison") if r["clock"] == "event"]
    for j, mode in enumerate(("native", "single", "manual", "scalar", "tensor", "clip", "split", "base", "combo")):
        y = 159+25*j
        value = float(event[mode+"_us"])
        color = BLUE if j < 5 else TEAL
        label(48, y+4, mode, 13, color, True)
        end = 116+value*.94
        assert 116 < end < 460
        line(116, y, end, y, color, 11)
        label(end+8, y+4, f"{value:.2f}", 12, INK)
    label(592, 110, "Residual error vs. FP64 reference", 18, bold=True)
    label(592, 132, "02.107   /   Relative L2, median at each checkpoint", 13, GRAY)
    for tick in range(5):
        y = 310-tick*36
        line(660, y, 1058, y)
        label(647, y+4, f"{tick}%", 12, GRAY, anchor="end")
    steps = (8, 32, 128, 248, 256)
    for j, step in enumerate(steps):
        label(660+99*j, 332, step, 12, GRAY, anchor="middle")
    label(592, 332, "Step", 12, GRAY)
    for j, (mode, color) in enumerate((("separate", BLUE), ("addmm", TEAL))):
        rows = {int(r["i"]): float(r["residual_rel"]) for r in read(107, "trajectory") if r["mode"] == mode}
        points = [(660+99*i, 310-3600*rows[s]) for i,s in enumerate(steps)]
        assert all(166 <= y <= 310 for _, y in points)
        for a,b in zip(points,points[1:]):
            line(*a,*b,color,2.5)
        for x,y in points:
            add(f'<circle cx="{x:.2f}" cy="{y:.2f}" r="4" fill="{color}"/>')
        label(640+j*208, 365, f"{mode}   {rows[256]:.3%} at step 256", 13, color, True)
    label(29, 419, "02.105   /   Eight-step graph replay", 18, bold=True)
    r, = [v for v in read(105, "comparison") if v["clock"] == "event"]
    for j,(mode,color) in enumerate((("tensor",BLUE),("combo",TEAL))):
        x = 30+544*j
        eager, graph, ratio = (float(r[mode+s]) for s in ("_us", "_graph_us", "_speed"))
        label(x, 454, f"{mode}     {eager:.2f} → {graph:.2f} µs     {ratio:.3f}×", 19, color, True)
    label(30, 488, "Replay excludes setup. Compare eager and graph times within 02.105. The chart above uses a separate run.", 13, GRAY)
    label(30, 510, "Residuals are checked at each path’s own weights. Checkpoints are evenly spaced on the chart.", 13, GRAY)
    return "\n".join(out+["</g></svg>"])+"\n"


if __name__ == "__main__":
    (ROOT/"reports/training-loop-20261220.svg").write_text(figure())
