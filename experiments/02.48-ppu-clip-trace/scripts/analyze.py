"""Check whether the interval containing the clip coefficient explains the savings."""
import csv
import json
from pathlib import Path
from runpy import run_path

ROOT=Path(__file__).resolve().parents[1]
TARGET=ROOT.parent/"02.47-ppu-dw-clip"
M=run_path(str(ROOT.parent/"02.46-ppu-norm-trace/scripts/analyze.py"))
validate=run_path(str(TARGET/"scripts/analyze.py"))["validate"]
SCALARS=("CUDAFunctorOnSelf_add","reciprocal_kernel","AUnaryFunctor","launch_clamp")
PATTERN={"torch":("gemm_","reduce_kernel",*SCALARS,"elementwise_kernel"),
         "split":("gemm_","partial_norm<true, false>","finish_norm(",*SCALARS,"scaled_copy("),
         "fused":("gemm_","partial_norm<true, false>","finish_clip(","scaled_copy(")}


def stages(mode,g):
    return dict(first_us=g[1]["us"],final_us=g[2]["us"] if mode!="torch" else 0,
                scalar_us=sum(e["us"] for e in g[-5:-1]) if mode!="fused" else 0,
                control_us=g[-1]["start"]-g[1]["start"]-g[1]["us"],copy_us=g[-1]["us"])


def analyze(data,dest):
    M["analyze"](data,dest,TARGET,PATTERN,stages)
    for folder in ("measure","replicate"):
        for line in (data/folder/"events.jsonl").read_text().splitlines():
            validate(dict(json.loads(line),dist="standard"))
    with (dest/"summary.csv").open() as f:
        points={(int(x["o"]),x["tag"],x["mode"]):x for x in csv.DictReader(f)}
    with (TARGET/"reports/runs.csv").open() as f:
        events={(int(x["o"]),x["tag"]):x for x in csv.DictReader(f)
                if x["stage"]=="full" and x["dist"]=="standard"}
    with (TARGET/"reports/comparison.csv").open() as f:
        events.update({(int(x["o"]),"both"):x for x in csv.DictReader(f)
                       if x["stage"]=="full" and x["dist"]=="standard"})
    rows=[]
    for o in M["M"]["SIZES"]:
        for tag in ("a","b","both"):
            def saving(k):
                return float(points[o,tag,"split"][k])-float(points[o,tag,"fused"][k])
            diff=saving("span_us")
            fraction=saving("control_us")/diff if diff>0 else None
            bias=max(abs(float(points[o,tag,m]["span_us"])/float(events[o,tag][m+"_us"])-1)
                     for m in PATTERN)
            rows.append(dict(o=o,tag=tag,span_saved=diff,control_saved=saving("control_us"),
                             share=fraction,max_bias=bias,passes=diff>0 and fraction>.7 and bias<=.05))
    M["M"]["write"](dest/"control.csv",rows)


if __name__=="__main__":
    analyze(ROOT/"data",ROOT/"reports")
