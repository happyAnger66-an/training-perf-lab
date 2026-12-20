"""Pair device events and kernel endings inside each profiled call."""
import json
from pathlib import Path
from runpy import run_path
from statistics import median

ROOT=Path(__file__).resolve().parents[1]
M=run_path(str(ROOT.parent/"02.43-ppu-partial-overlap/scripts/analyze.py"))
write=run_path(str(ROOT.parent/"02.32-ppu-dw-rounding/scripts/analyze.py"))["write"]
timing=M["MODEL"]["M"]["timing"]


def paired(markers,group):
    a,b,n=group
    end=M["end"]
    *_,g4,done,tail=timing(markers)
    prod=end(a[-1])-a[0]["start"]
    ktail=end(b[-1])-end(a[-1])
    span=prod+ktail
    return dict(g4=g4,done=done,tail=tail,k_prod=prod,k_tail=ktail,k_done=span,
                paired=ktail-tail,envelope=done-span,
                dw3_end_delta=end(b[2])-end(a[-1]) if M["kind"](b[2])=="G" else 0.)


def analyze(data,dest):
    if not __debug__:
        raise RuntimeError("assertions required")
    points,raw,summary,delta={},[],[],[]
    for name in ("sdk.txt","compiler.txt"):
        assert (data/"measure"/name).read_bytes()==(data/"replicate"/name).read_bytes()
    for tag,folder,seed in (("a","measure",42),("b","replicate",142)):
        path=data/folder
        groups=M["parse"](path,seed)
        for line in (path/"events.jsonl").read_text().splitlines():
            r=json.loads(line)
            t,l,m=r["t"],r["l"],r["mode"]
            rows=[]
            assert all(len(r[k])==8 for k in ("before","markers","after"))
            for i,(v,g) in enumerate(zip(r["markers"],groups[t,l,m],strict=True)):
                x=paired(v,g)
                raw.append(dict(t=t,l=l,mode=m,tag=tag,call=i+1,**x))
                rows.append(x)
            point=M["center"](rows)
            around=[timing(v) for v in r["before"]+r["after"]]
            point["other_g4"]=median(v[3] for v in around)
            point["other_done"]=median(v[4] for v in around)
            point["g4_shift"]=point["g4"]-point["other_g4"]
            point["done_shift_pct"]=100*(point["done"]/point["other_done"]-1)
            points[t,l,m,tag]=point
    for t,l in M["SHAPES"]:
        for m in M["MODES"]:
            points[t,l,m,"both"]=M["center"]([points[t,l,m,s] for s in ("a","b")])
            for tag in ("a","b","both"):
                v=points[t,l,m,tag]
                summary.append(dict(t=t,l=l,mode=m,tag=tag,**v,
                                    flagged=abs(v["g4_shift"])>50 or abs(v["done_shift_pct"])>5))
        for tag in ("a","b","both"):
            p,q=(points[t,l,m,tag] for m in ("p1","p4"))
            gap=p["paired"]-q["paired"]
            delta.append(dict(t=t,l=l,tag=tag,p1_offset=p["paired"],p4_offset=q["paired"],
                              offset_diff=gap,event_g4_saved=p["g4"]-q["g4"],
                              kernel_prod_saved=p["k_prod"]-q["k_prod"],
                              event_tail_extra=q["tail"]-p["tail"],kernel_tail_extra=q["k_tail"]-p["k_tail"],
                              strong=gap>100))
    # Post-hoc sensitivity only. All primary medians above retain every call.
    outliers=[]
    for r in raw:
        if r["envelope"]<=50:
            continue
        group=[x for x in raw if all(x[k]==r[k] for k in ("tag","mode","t","l"))]
        keep=[x for x in group if x["envelope"]<=50]
        assert keep
        row={k:r[k] for k in ("t","l","mode","tag","call","done","k_done","envelope")}
        row["retained"]=len(keep)
        for k in ("done","g4","paired"):
            row[k+"_all"]=median(x[k] for x in group)
            row[k+"_trimmed"]=median(x[k] for x in keep)
        outliers.append(row)
    fields=("calls","summary","attribution")
    if outliers:
        write(dest/"sensitivity.csv",outliers)
    for name,rows in zip(fields,(raw,summary,delta),strict=True):
        write(dest/(name+".csv"),rows)


if __name__=="__main__":
    analyze(ROOT/"data",ROOT/"reports")
