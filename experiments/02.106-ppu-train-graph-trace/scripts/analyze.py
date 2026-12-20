"""Check the independent traces against fixed inputs and unprofiled paired builds."""
import csv
from pathlib import Path
import json
from runpy import run_path

ROOT=Path(__file__).resolve().parents[1]
TARGET=ROOT.parent/"02.105-ppu-train-graph"
M=run_path(str(TARGET/"scripts/analyze.py"))
NATIVE=["FillFunctor","multi_tensor_apply_kernel","lpnorm_cleanup","memcpy","AbsFunctor",
        "CUDAFunctorOnSelf_add","reciprocal_kernel_cuda","AUnaryFunctor","launch_clamp_scalar",
        "multi_tensor_apply_kernel"]
BF="bfloat16_copy_kernel_cuda"
PART="partial_norm<true, false>"
END="finish_clip("
APPLY="apply_inplace<false>"
LIB=["BinaryOpScalarFunctor","FusedAdamMathFunctor"]
MANUAL=["NormTwoOps",*NATIVE[5:-1],"BinaryFunctor"]
SINGLE=["NormTwoOps",*NATIVE[3:-1],"BinaryFunctor"]
POST=[PART,END,APPLY]
KERNELS={"native":(NATIVE,LIB),"manual":(MANUAL,LIB),"single":(SINGLE,LIB),
         "tensor":(MANUAL,["CUDAFunctorOnSelf_add","lerp_scalar","AUnaryFunctor","addcmul"]+
                   ["FillFunctor","pow_tensor","CUDAFunctorOnOther","reciprocal","AUnaryFunctor",
                    "sqrt_kernel","FillFunctor","pow_tensor","CUDAFunctorOnOther","sqrt_kernel",
                    "BinaryFunctor","CUDAFunctorOnSelf","AUnaryFunctor","BinaryFunctor","BinaryFunctor","CUDAFunctor_add"]),
         "scalar":(MANUAL,["CUDAFunctorOnSelf","AUnaryFunctor","lerp_scalar","AUnaryFunctor","addcmul"]+
                   ["FillFunctor","pow_tensor","CUDAFunctorOnOther"]*2+
                   ["reciprocal","AUnaryFunctor","neg_kernel","sqrt_kernel","sqrt_kernel","BinaryFunctor",
                    "BinaryFunctor","reciprocal","AUnaryFunctor","CUDAFunctor_add","addcdiv"]),
         "clip":(POST,LIB),"split":(POST,["bias_step","adam_step<false>"]),
         "base":([PART,END],["bias_step","publish_weights"]),
         "combo":([PART,"finish_step<true>"],["decay_weights"])}


def analyze(data,dest):
    if not __debug__:
        raise RuntimeError("assertions required")
    with (TARGET/"reports/runs.csv").open() as f:
        event={(x["case"],x["tag"]):x for x in csv.DictReader(f) if x["clock"]=="event"}
    raw,summary,totals=[],[],[]
    points={}
    for tag,name,seed in (("a","measure",42),("b","replicate",142)):
        path=data/name
        M["BASE"]["VERIFY"](path,"SHA256SUMS",{"before.csv","after.csv","pre-trace.csv","sdk.txt","compiler.txt","events.jsonl"})
        for f in ("sdk.txt","compiler.txt"):
            assert (path/f).read_bytes()==(TARGET/"data"/name/f).read_bytes()
        for snap in ("before","pre-trace","after"):
            row=(path/(snap+".csv")).read_text().splitlines()[7].split(",")
            assert int(row[0])==7 and row[1].strip()=="ZW-M890P" and int(row[2])<1024 and float(row[4])==950
        rows=map(json.loads,(TARGET/"data"/name/f"run-{seed}.jsonl").read_text().splitlines())
        ref={(v["case"],v["mode"]):M["check"](v["case"],256,v["checks"][-1]) for v in rows if v["round"]==1}
        for line in (path/"events.jsonl").read_text().splitlines():
            x=json.loads(line)
            c,m=x["case"],x["mode"]
            assert x["seed"]==seed and x["calls"]==256 and (c,m,tag) not in points
            assert all(x[k]==ref[c,m][k] for k in ("step","train","test"))
            key=m.removesuffix("_graph")
            first,last=KERNELS[key]
            separate=key not in ("base","combo")
            seq=["dtypeBF16xBF16xFP32xBF16xBF16","CUDAFunctor_add","dtypeBF16xBF16xFP32xFP32xFP32"]+first+last+([BF] if separate else [])
            n=len(seq)
            events=x["events"]
            assert len(events)==256*n and all(dt>0 for _,_,dt in events)
            assert all(a[1]+a[2]<=b[1] for a,b in zip(events,events[1:]))
            calls=[]
            for i in range(256):
                g=events[i*n:(i+1)*n]
                labels=[x["labels"][idx] for idx,_,_ in g]
                assert all(k in v[0] for k,v in zip(seq,labels))
                times=[r[2] for r in g]
                end=events[(i+1)*n][1] if i<255 else g[-1][1]+g[-1][2]
                span=end-g[0][1]
                cut=3+len(first)
                v=dict(events=n,fwd_us=times[0],residual_us=times[1],gemm_us=times[2],
                       reduction_us=sum(times[3:cut]),adam_us=sum(times[cut:cut+len(last)]),
                       copy_us=times[-1] if separate else 0,
                       gap_us=span-sum(times),span_us=span)
                raw.append(dict(case=c,mode=m,tag=tag,call=i+1,**v))
                calls.append(v)
            v={k:sum(y[k] for y in calls)/256 for k in calls[0]}
            assert abs(v["span_us"]*256-(events[-1][1]+events[-1][2]-events[0][1]))<1e-5
            points[c,m,tag]=dict(**v,bias=v["span_us"]/float(event[c,str(seed)][m+"_us"])-1)
    for c in M["CASES"]:
        for m in M["MODES"]:
            a,b=(points[c,m,tag] for tag in ("a","b"))
            points[c,m,"both"]={k:(a[k]+b[k])/2 for k in a}
            for tag in ("a","b","both"):
                summary.append(dict(case=c,mode=m,tag=tag,flag=int(abs(points[c,m,tag]["bias"])>.05),**points[c,m,tag]))
        for tag in ("a","b","both"):
            base=points[c,M["MODES"][0],tag]
            for m in M["MODES"][1:]:
                v=points[c,m,tag]
                totals.append(dict(case=c,mode=m,tag=tag,
                                   **{k:v[k]-base[k] for k in v if k!="bias"},
                                   max_bias=max(abs(base["bias"]),abs(v["bias"]))))
    for name,rows in (("calls",raw),("summary",summary),("attribution",totals)):
        M["write"](dest/(name+".csv"),rows)


if __name__=="__main__":
    analyze(ROOT/"data",ROOT/"reports")
