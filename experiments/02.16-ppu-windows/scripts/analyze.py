"""Pair every sample across window sizes and compare each independent build."""
import json
from pathlib import Path
from runpy import run_path
from statistics import median

ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT.parent/"02.14-ppu-shapes"
SHAPE=run_path(str(BASE/"scripts/analyze.py"))
BLOCKS=[8,16,*range(24,49),56,64]
SHAPES=[(128,128*b,4096) for b in BLOCKS]
LABELS=("s5","p5")


def order(path):
    for line in path.read_text().splitlines():
        r=json.loads(line)
        yield tuple(r[k] for k in ("seed","m","n","k","round","kernel","checked","cpu"))


def analyze(data,dest):
    if not __debug__:
        raise RuntimeError("Run without -O")
    summary,details,stats=[],[],{}
    for tag,seeds in [("a",(42,43)),("b",(142,143))]:
        for b in (1,16):
            path=data/f"{tag}{b}"
            for name in ("sdk.txt","compiler.txt","resources.csv","isa.txt"):
                assert (path/name).read_bytes()==(BASE/"data/measure"/name).read_bytes(),name
            t=SHAPE["parse"](path,seeds,shapes=SHAPES,labels=LABELS,fixed_batch=b)
            for blocks,shape in zip(BLOCKS,SHAPES):
                for seed in seeds:
                    s,p=[t[seed,shape,v] for v in LABELS]
                    details.append(dict(blocks=blocks,seed=seed,batch=b,s5_us=s,p5_us=p,ratio=s/p))
                stats[tag,b,blocks]=[median(t[seed,shape,v] for seed in seeds) for v in LABELS]
        for seed in seeds:
            name=f"run-{seed}.jsonl"
            assert list(order(data/(tag+"1")/name)) == list(order(data/(tag+"16")/name))

    for blocks in BLOCKS:
        row=dict(blocks=blocks,m=128,n=128*blocks,k=4096)
        for b in (1,16):
            a,z=[stats[tag,b,blocks] for tag in ("a","b")]
            s,p=map(median, zip(a,z))
            row.update({f"s5_{b}":s,f"p5_{b}":p,f"ratio_{b}":s/p,
                        f"first_{b}":a[0]/a[1],f"repeat_{b}":z[0]/z[1]})
        row["gap_pp"]=100*(row["ratio_1"]-row["ratio_16"])
        summary.append(row)
    SHAPE["ISA"]["write"](dest/"pairs.csv",details)
    SHAPE["ISA"]["write"](dest/"windows.csv",summary)
    return summary


if __name__=="__main__":
    rows={r["blocks"]:r for r in analyze(ROOT/"data",ROOT/"reports")}
    for metric in ("first_1","repeat_1","first_16","repeat_16"):
        gains=[rows[i][metric]-1 for i in (31,32,33)]
        passes=gains[1]>.15 and gains[1]-max(gains[0],gains[2])>.05
        print(metric, " ".join(f"{g:+.2%}" for g in gains), passes)
    print("Over 5 pp:", [i for i,r in rows.items() if abs(r["gap_pp"])>5])
