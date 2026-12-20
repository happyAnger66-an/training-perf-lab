"""Confirm the complete broadcast output kernels, including any intermediate FP32 tensor."""
import csv
import json
from pathlib import Path
from runpy import run_path

ROOT=Path(__file__).resolve().parents[1]
TARGET=ROOT.parent/"02.49-ppu-dw-broadcast"
M=run_path(str(ROOT.parent/"02.46-ppu-norm-trace/scripts/analyze.py"))
validate=run_path(str(ROOT.parent/"02.47-ppu-dw-clip/scripts/analyze.py"))["validate"]
PREFIX=("gemm_","reduce_kernel","CUDAFunctorOnSelf_add","reciprocal_kernel","AUnaryFunctor","launch_clamp")
PATTERN={"torch":(*PREFIX,"gpu_kernel_impl<"),"stage":(*PREFIX,"gpu_kernel_impl_nocast","bfloat16_copy_kernel"),
         "vec":(*PREFIX,"scaled_copy(")}


def stages(mode,g):
    return dict(reduction_us=g[1]["us"],scalar_us=sum(x["us"] for x in g[2:6]),
                mul_us=g[6]["us"],copy_us=g[7]["us"] if len(g)==8 else 0,
                output_us=sum(x["us"] for x in g[6:]))


def analyze(data,dest):
    M["analyze"](data,dest,TARGET,PATTERN,stages)
    for name in ("measure","replicate"):
        for line in (data/name/"events.jsonl").read_text().splitlines():
            validate(dict(json.loads(line),dist="standard"))
    with (dest/"summary.csv").open() as f:
        points={(int(x["o"]),x["tag"],x["mode"]):x for x in csv.DictReader(f)}
    events={}
    for file in ("runs","comparison"):
        with (TARGET/f"reports/{file}.csv").open() as f:
            events.update({(int(x["o"]),x["tag"]):x for x in csv.DictReader(f)
                           if x["stage"]=="full" and x["dist"]=="standard"})
    rows=[]
    for o in M["M"]["SIZES"]:
        for tag in ("a","b","both"):
            for mode in ("stage","vec"):
                def saving(k):
                    return float(points[o,tag,"torch"][k])-float(points[o,tag,mode][k])
                diff=saving("span_us")
                fraction=saving("output_us")/diff if diff>0 else None
                bias=max(abs(float(points[o,tag,m]["span_us"])/float(events[o,tag][m+"_us"])-1)
                         for m in ("torch",mode))
                rows.append(dict(o=o,tag=tag,mode=mode,span_saved=diff,output_saved=saving("output_us"),
                                 share=fraction,max_bias=bias,passes=diff>0 and fraction>.8 and bias<.05))
    M["M"]["write"](dest/"output.csv",rows)


if __name__=="__main__":
    analyze(ROOT/"data",ROOT/"reports")
