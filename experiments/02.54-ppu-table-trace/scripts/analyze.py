"""Attribute the gains from changing only the last multi-gradient kernel."""
import json
from pathlib import Path
from runpy import run_path

ROOT=Path(__file__).resolve().parents[1]
TARGET=ROOT.parent/"02.53-ppu-dw-table-copy"
M=run_path(str(ROOT.parent/"02.52-ppu-global-trace/scripts/analyze.py"))
MODES=("table","args","u1","u2","u4")


def stages(p,m):
    label={"table":"table_copy(","args":"argument_copy("}.get(m,f"unrolled_copy<{m[1:]}>")
    return ["table_partial("],["finish_clip("],[label]


def analyze(data,dest):
    if not __debug__:
        raise RuntimeError("assertions required")
    raw,summary,points=M["collect"](data,TARGET,MODES,stages)
    for name in ("measure","replicate"):
        for line in (data/name/"events.jsonl").read_text().splitlines():
            r=json.loads(line)
            p,m=r["p"],r["mode"]
            factor=int(m[1]) if m.startswith("u") else 1
            for idx,_,_ in r["events"][p+2::p+3]:
                _,grid,block=r["labels"][idx]
                assert grid==[32768//(p*factor),p,1] and block==[256,1,1]
    attr=[]
    for p in M["M"]["PARTS"]:
        for tag in ("a","b","both"):
            v={m:points[p,m,tag] for m in MODES}
            def saved(m,k):
                return v["table"][k]-v[m][k]
            diff=saved("u4","span_us")
            tail=saved("u4","copy_us")
            bias=max(abs(x["bias"]) for x in v.values())
            row=dict(p=p,tag=tag,**{m+"_us":v[m]["copy_us"] for m in MODES})
            attr.append(dict(**row,args_gap_extra=-saved("args","gap_us"),u1_change=-saved("u1","copy_us")/v["table"]["copy_us"],
                             span_saved=diff,copy_saved=tail,share=tail/diff if diff>0 else None,max_bias=bias,
                             passes=diff>0 and tail>.8*diff and bias<=.05))
    for name,rows in (("calls",raw),("summary",summary),("attribution",attr)):
        M["M"]["write"](dest/(name+".csv"),rows)


if __name__=="__main__":
    analyze(ROOT/"data",ROOT/"reports")
