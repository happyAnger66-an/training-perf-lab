"""Compare equal-work grids and mirrored aspect ratios for the same two kernels."""
from pathlib import Path
from runpy import run_path
from statistics import median

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT.parent/"02.14-ppu-shapes"
SHAPE = run_path(str(BASE/"scripts/analyze.py"))
AXIS = [8,16,24,31,32,33,36,38,39,40,41,44,48,56,64]
PAIRS = [(1,v) for v in AXIS]+[(2,16),(4,8),(2,20),(5,8),(2,32),(4,16),(8,8)]
SHAPES = sorted({(128*y,128*x,4096) for a,b in PAIRS for y,x in ((a,b),(b,a))},
                key=lambda t:(t[0]*t[1],t[0]))
LABELS = ("s5","p5")
SEEDS = SHAPE["SEEDS"]


def metrics(shape, times):
    m,n,k = shape
    s,p = times
    return dict(m=m,n=n,k=k,blocks=m*n//16384,s5_us=s,p5_us=p,
                s5=2*m*n*k/s/1e6,p5=2*m*n*k/p/1e6,ratio=s/p)


def analyze(data, out):
    if not __debug__:
        raise RuntimeError("Run without -O")
    seeds, summary, points, spread = [], [], {}, []
    for group, pair in [("measure",SEEDS[:2]),("replicate",SEEDS[2:])]:
        path = data/group
        for name in ("sdk.txt","compiler.txt","resources.csv","isa.txt"):
            assert (path/name).read_bytes()==(BASE/"data/measure"/name).read_bytes(),name
        runs=SHAPE["parse"](path,pair,shapes=SHAPES,labels=LABELS,fixed_batch=16)
        for shape in SHAPES:
            for seed in pair:
                seeds.append(dict(seed=seed,**metrics(shape,[runs[seed,shape,v] for v in LABELS])))
            points[group,shape]=metrics(shape,[median(runs[s,shape,v] for s in pair) for v in LABELS])
    for shape in SHAPES:
        a,b=[points[group,shape] for group in ("measure","replicate")]
        combined=metrics(shape, [median([a[v+"_us"],b[v+"_us"]]) for v in LABELS])
        summary.append(dict(**combined,first=a["ratio"],repeat=b["ratio"],
                            first_s5_us=a["s5_us"],repeat_s5_us=b["s5_us"],
                            first_p5_us=a["p5_us"],repeat_p5_us=b["p5_us"]))
    for blocks in AXIS:
        rows=[r for r in summary if r["blocks"]==blocks]
        def width(col):
            vals=[r[col] for r in rows]
            return (max(vals)-min(vals))*100
        spread.append(dict(blocks=blocks,shapes=len(rows),first_pp=width("first"),
                           repeat_pp=width("repeat"),combined_pp=width("ratio")))
    for name, rows in [("grid",summary),("seeds",seeds),("spread",spread)]:
        SHAPE["ISA"]["write"](out/(name+".csv"),rows)


if __name__ == "__main__":
    analyze(ROOT/"data",ROOT/"reports")
