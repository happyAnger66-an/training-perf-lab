"""Check the independent traces against fixed inputs and unprofiled paired builds."""
import csv
from pathlib import Path
import json
from runpy import run_path

ROOT=Path(__file__).resolve().parents[1]
TARGET=ROOT.parent/"02.301-ppu-train-relu-async-301"
M=run_path(str(TARGET/"scripts/analyze.py"))
FWD="dtypeBF16xBF16xFP32xBF16xBF16"
DW="dtypeBF16xBF16xFP32xFP32xFP32"


def analyze(data,dest,target=TARGET):
    M=run_path(str(target/"scripts/analyze.py"))
    signatures={}
    grids=[]
    if not __debug__:
        raise RuntimeError("assertions required")
    with (target/"reports/runs.csv").open() as f:
        event={(x["case"],x["tag"]):x for x in csv.DictReader(f) if x["clock"]=="event"}
    raw,summary,totals=[],[],[]
    points={}
    for tag,name,seed in (("a","measure",42),("b","replicate",142)):
        path=data/name
        M["BASE"]["VERIFY"](path,"SHA256SUMS",{"before.csv","after.csv","pre-trace.csv","sdk.txt","compiler.txt","events.jsonl"})
        for f in ("sdk.txt","compiler.txt"):
            assert (path/f).read_bytes()==(target/"data"/name/f).read_bytes()
        for snap in ("before","pre-trace","after"):
            row=(path/(snap+".csv")).read_text().splitlines()[7].split(",")
            assert int(row[0])==7 and row[1].strip()=="ZW-M890P" and int(row[2])<1024 and float(row[4])==950
        rows=map(json.loads,(target/"data"/name/f"run-{seed}.jsonl").read_text().splitlines())
        rows=list(rows)
        uses={(v["case"],j):p["use"] for v in rows if v["round"]==1
              for j,p in enumerate(v["probe"]["slots"])}
        ref={(v["case"],v["mode"]):M["check"](v["case"],M["LAST"],v["checks"][-1]) for v in rows if v["round"]==1}
        for line in (path/"events.jsonl").read_text().splitlines():
            x=json.loads(line)
            c,m=x["case"],x["mode"]
            assert x["seed"]==seed and x["calls"]==M["LAST"] and (c,m,tag) not in points
            assert all(x[k]==ref[c,m][k] for k in ("step","train","test"))
            assert m=="lt"
            events=x["events"]
            assert all(dt>0 for _,_,dt in events)
            calls=[]
            copies=[]
            kernels=[]
            lanes=set()
            side=set()
            for ev,lane in zip(events,x["lanes"],strict=True):
                label=x["labels"][ev[0]]
                if label[0]=="memcpy":
                    assert label[1:]==[[6635520],[]]
                    copies.append(ev)
                    side.add(lane)
                else:
                    kernels.append(ev)
                    lanes.add(lane)
            assert len(lanes)==1 and len(side)<=1
            policy=M["shape"](c)[1]
            depth=M["DEPTH"][policy]
            assert len(copies)==(96 if depth else 0)
            if depth and not M["AUX"][policy]:
                assert lanes==side
            for group in (copies,kernels):
                assert all(a[1]+a[2]<=b[1]+1e-4 for a,b in zip(group,group[1:]))
            assert len(kernels)==6912
            for j,(_,at,dt) in enumerate(copies):
                assert at+dt<=kernels[72*j][1]+1e-4
                if j>=depth:
                    prev=kernels[(j-depth+1)*72-1]
                    assert at+1e-4>=prev[1]+prev[2]
            start=events[0][1]
            events=kernels
            pos=0
            cursor=0
            for i in range(M["LAST"]):
                j=i%8
                t=M["TIMES"][j]
                r,kind=M["routing"](t,policy)
                first=[x["labels"][idx] for idx,_,_ in events[pos:pos+16]]
                offsets=[]
                seq=[]
                reductions=[]
                for op,typ in enumerate((FWD,FWD,DW,FWD,DW)):
                    offsets.append(len(seq))
                    seq.append(typ)
                    reduction="reduction_dtypeFP32xBF16xBF16" if typ==FWD else "reduction_dtypeFP32xFP32xFP32"
                    reductions.append(int(reduction in first[len(seq)][0]))
                    if reductions[-1]:
                        seq.append(reduction)
                    if op==0 and not uses[c,j]:
                        seq.append("launch_clamp_scalar")
                    if op==3:
                        width=M.get("WIDTHS",[0]*len(M["CASES"]))[policy]
                        mask=["compare_scalar_kernel","masked_fill_kernel"]
                        if width>0:
                            mask=[f"mask_relu<{width}>"]
                        if width==-1:
                            mask=["threshold"]
                        seq.extend(mask)
                offsets.append(len(seq))
                limit=M["LIMITS"][policy]
                if r:
                    joint=bool(M["JOINT"][policy])
                    seq.append(f"two_outer<{r}, {str(joint).lower()}>")
                    if not joint:
                        seq.append(f"last_outer<{r}, {kind}>")
                else:
                    seq.append("partial_norm<true, false>")
                seq.extend(["finish_step<true>" if limit==256 else f"wide_finish<{limit}>","scheduled_weights"])
                n=len(seq)
                labels=first[:n]
                assert len(labels)==n and all(k in v[0] for k,v in zip(seq,labels)),(seq,labels)
                assert signatures.setdefault((c,j),labels)==labels
                if width>0:
                    expected=(t*512//width+255)//256
                    assert labels[offsets[4]-1][1:]==[[expected,1,1],[256,1,1]]
                if i<8:
                    def grid(index):
                        return "x".join(map(str,labels[index][1]))
                    grids.append(dict(case=c,tag=tag,slot=j,t=t,k=t-r,kind=kind,
                                      fwd1=grid(0),fwd=grid(offsets[1]),dw=grid(offsets[2]),
                                      dx=grid(offsets[3]),dw1=grid(offsets[4]),
                                      fwd1_reduce=reductions[0],fwd_reduce=reductions[1],
                                      dw_reduce=reductions[2],dx_reduce=reductions[3],dw1_reduce=reductions[4],
                                      lt_relu=int(uses[c,j]),mask_grid=grid(offsets[4]-1),mask_events=len(mask),
                                      norm_grid=grid(offsets[5]),finish_grid=grid(n-2),update_grid=grid(n-1)))
                g=events[pos:pos+n]
                pos+=n
                times=[v[2] for v in g]
                end=events[pos][1] if i<M["LAST"]-1 else g[-1][1]+g[-1][2]
                begin=g[0][1] if i else start
                span=end-begin
                while cursor<len(copies) and copies[cursor][1]+copies[cursor][2]<=begin:
                    cursor+=1
                busy=overlap=0.
                for k in range(cursor,len(copies)):
                    _,left,dt=copies[k]
                    if left>=end:
                        break
                    right=left+dt
                    busy+=max(0.,min(right,end)-max(left,begin))
                    for _,at,duration in g:
                        overlap+=max(0.,min(right,at+duration)-max(left,at))
                exposed=busy-overlap
                gap=span-sum(times)-exposed
                assert min(gap,exposed)>-1.e-3
                f1,f2,w2,dz,w1=[sum(times[a:b]) for a,b in zip(offsets,offsets[1:])]
                v=dict(events=n+int(bool(depth) and j==0),copy_us=busy,overlap_us=overlap,
                       exposed_us=exposed,copy_stream=int(bool(side-lanes)),relu_us=0 if uses[c,j] else times[offsets[1]-1],
                       mask_us=sum(times[offsets[4]-len(mask):offsets[4]]),fwd_us=f1+f2,fwd1_us=f1,fwd2_us=f2,dw1_us=w1,dw2_us=w2,
                       dw_us=w1+w2,dx_us=dz,partial_us=sum(times[offsets[5]:-2]),
                       finish_us=times[-2],adam_us=times[-1],gap_us=gap,span_us=span)
                raw.append(dict(case=c,tag=tag,call=i+1,slot=j,t=t,k=t-r,kind=kind,**v))
                calls.append(v)
            assert pos==len(events)
            v={k:sum(y[k] for y in calls)/M["LAST"] for k in calls[0]}
            assert abs(v["span_us"]*M["LAST"]-(events[-1][1]+events[-1][2]-start))<1e-5
            assert abs(v["copy_us"]*768-sum(x[2] for x in copies))<1.e-4
            if not M["AUX"][policy]:
                assert v["overlap_us"]<1.e-4
            points[c,m,tag]=dict(**v,bias=v["span_us"]/float(event[c,str(seed)]["us"])-1)
    for c in M["CASES"]:
        a,b=(points[c,"lt",tag] for tag in ("a","b"))
        points[c,"lt","both"]={k:(a[k]+b[k])/2 for k in a}
        for tag in ("a","b","both"):
            v=points[c,"lt",tag]
            summary.append(dict(case=c,tag=tag,flag=int(abs(v["bias"])>.05),**v))
            base=points[M["baseline"](c),"lt",tag]
            totals.append(dict(case=c,tag=tag,**{k:v[k]-base[k] for k in v if k!="bias"},
                               max_bias=max(abs(base["bias"]),abs(v["bias"]))))
    assert len(points)==3*len(M["CASES"])
    for c in M["CASES"]:
        base=M["baseline"](c)
        for j in range(8):
            a,b=signatures[c,j],signatures[base,j]
            assert a[-1]==b[-1]
    for name,rows in (("grids",grids),("calls",raw),("summary",summary),("attribution",totals)):
        M["write"](dest/(name+".csv"),rows)


if __name__=="__main__":
    analyze(ROOT/"data",ROOT/"reports")
