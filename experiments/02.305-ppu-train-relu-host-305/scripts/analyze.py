"""Check common inputs, tail sizes, static resources and paired training timings."""
import itertools
import json
import math
from pathlib import Path
from runpy import run_path
from statistics import median

ROOT=Path(__file__).resolve().parents[1]
M=run_path(str(ROOT.parent/"02.125-ppu-train-pad/scripts/analyze.py"))
BASE,BUILDS,SEEDS,write,STEPS,TAIL,LAST=(M[k] for k in ("BASE","BUILDS","SEEDS","write","STEPS","TAIL","LAST"))
TIMES=(515,519,527,535,543,551,555,575)
CASES=("t540_0","t540_1","t540_2","t540_3","t540_4","t540_5","t540_6")
STRATEGIES=[[2,16],[2,1],[2,1],[2,2],[2,2],[2,4],[2,4]]


def routing(t,policy):
    policy=STRATEGIES[policy][0]
    # 0 full, 1 all single-row, 2 all double-row, 3/4 selective.
    if policy==0 or (policy==3 and t>551) or (policy==4 and t>555):
        return 0,0
    return t-511,(1 if policy==1 else 2)


LIMITS=(1024,1024,1024,1024,1024,1024,1024)
JOINT=[1,1,1,1,1,1,1]
CUTOFF=[256,256,256,256,256,256,256]
SEED_OFFSET=4800
WIDTHS=[-1,-1,-1,-1,-1,-1,-1]
ACT=[1,1,1,1,1,1,1]
SHARE=[2,2,2,2,2,2,2]
BANKS=[16,16,16,16,16,16,16]
TRANSFERS=[0,1,1,1,1,1,1]
DEPTH=[0,1,1,2,2,4,4]
AUX=[0,0,1,0,1,0,1]
HOST_PINNED=True


def shape(c):
    t,r=map(int,c[1:].split("_")[:2])
    assert c.startswith("t") and 0<=r<t<=1024
    return t,r


def baseline(c):
    return f"t{shape(c)[0]}_0"


def check(c,i,x):
    t,_=shape(c)
    assert x["dx_checked"]==8*t*512 and x["dx_diff"]==0 and 0<=x["dx_rel"]<.01
    assert c in CASES and x["i"]==i==x["step"] and i in STEPS
    assert x["checked"]==512*768 and x["byte_diff"]==x["low_self"]==0
    assert x["start"]>0 and x["exact"]>0
    assert math.isclose(x["norm"],x["ref"],rel_tol=1e-4,abs_tol=1.e-10)
    assert math.isclose(x["clipped"],min(8192.,x["ref"]),rel_tol=1e-4,abs_tol=1.e-10)
    assert x["clip_rel"]<1.e-4
    assert 0<x["blocked"]<x["dx_checked"] and x["masked_nonzero"]==0
    assert x["delivery"]>0
    v=x["lt"]
    assert 0<=v["zero"]<=1
    assert math.isclose(v["dw_abs"],x["exact"]*v["dw_rel"],rel_tol=1.e-10)
    assert all(math.isfinite(y) and y>=0 for y in v.values())
    assert max(v[k] for k in ("res_rel","z_rel","d1_rel","d2_rel","dw_rel"))<.01
    main={k:v for k,v in x.items() if k!="lt"}
    assert all(math.isfinite(v) and (k=="cross" or v>=0) for k,v in main.items())
    assert math.isclose(x["test"],x["oracle"]+x["label"]+x["cross"],rel_tol=1e-9,abs_tol=1.e-13)
    return main


def analyze(data,dest,cases=CASES):
    if not __debug__:
        raise RuntimeError("assertions required")
    startup=[]
    scratch=[]
    times,points,history,attrs={},{},{},{}
    for name,seeds in zip(("measure","replicate"),BUILDS.values()):
        path=data/name
        M["M"]["device"](path,seeds)
        for seed in seeds:
            for line in (path/f"run-{seed}.jsonl").read_text().splitlines():
                x=json.loads(line)
                c,r=x["case"],x["round"]
                key=seed,c,r
                assert x["seed"]==seed and key not in times and x["batch"]==LAST
                assert x["mode"]=="lt" and ("checks" in x)==(r==1)
                assert x["labels_changed"]==x["inputs_changed"]==x["tail_nonzero"]==0
                assert (x["ignored_nonzero"]>0)==c.startswith("v")
                for k in ("us","wall"):
                    assert len(x[k])==3 and all(math.isfinite(y) and y>0 for y in x[k])
                times[key]=dict(event=median(x["us"]),wall=median(x["wall"]))
                if r!=1:
                    continue
                slots=x["probe"]["slots"]
                mean,policy=shape(c)
                p=x["probe"]
                first=p["first"]
                assert first["steps"]==768 and first["byte_diff"]==0
                assert first["setup_ns"]>0 and first["window_ns"]>0
                assert first["total_ns"]==first["setup_ns"]+first["window_ns"]
                assert first["setup_ns"]/1000==x["setup_us"]
                startup.append(dict(case=c,seed=seed,**first))
                assert p["host_groups"]==(BANKS[policy] if DEPTH[policy] else 0)
                assert p["host_pinned"]==int(HOST_PINNED and DEPTH[policy]>0)
                assert p["upload_bytes"]==TRANSFERS[policy]*96*6635520
                assert p["banks"]==BANKS[policy] and p["copies"]==STRATEGIES[policy][1]
                assert p["transfers"]==TRANSFERS[policy]
                assert p["depth"]==DEPTH[policy] and p["aux"]==AUX[policy]
                assert p["stage_bytes"]==sum(TIMES)*768*2*p["depth"]
                assert p["input_bytes"]==sum(TIMES)*768*2*BANKS[policy]
                memory=x["probe"]["scratch"]
                req=memory["required"]
                expected=SHARE[policy]
                assert len(req)==16 and memory["budget"]==(0 if expected==2 else 32*1024**2)
                assert all(0<=v<=memory["budget"] for v in req)
                assert memory["buffers"]==(16,1,0)[expected]
                scratch.append(dict(case=c,seed=seed,declared_max=max(req),declared_sum=sum(req),
                                    buffers=memory["buffers"],reserved=memory["buffers"]*memory["budget"],
                                    used=memory["before"]-memory["after"]))
                assert mean*8==sum(TIMES) and len(slots)==8
                for j,(t,p) in enumerate(zip(TIMES,slots,strict=True)):
                    assert p["query"]==0 and 1<=len(p["status"])<=p["found"]<=4
                    assert p["status"][-1]==0 and all(p["status"][:-1])
                    r,kind=routing(t,policy)
                    assert (p["t"],p["k"],p["rows"],p["kind"])==(t,t-r,r,kind)
                    props={k:p[k] for k in ("t","k","rows","kind","regs","local_bytes","shared_bytes","max_threads")}
                    assert all(v>=0 for v in props.values())
                    assert p["choice"]>=-1 and 0<=p["hidden_count"]<=4
                    if p["choice"]>=0:
                        assert p["hidden_query"]==0 and len(p["attempts"])==p["choice"]+1
                        assert p["choice"]<p["hidden_count"] and p["attempts"][-1]==[0,0]
                    else:
                        assert [0,0] not in p["attempts"]
                    assert bool(p["use"])==bool(ACT[policy] and p["choice"]>=0)
                    props.update({k:p[k] for k in ("hidden_query","hidden_count","choice","use")})
                    assert attrs.setdefault((c,j),props)==props
                history[seed,c]=x["checks"]
                for i,y in zip(STEPS,x["checks"],strict=True):
                    points[seed,c,i]=dict(**check(c,i,y),**y["lt"])
    for f in ("sdk.txt","compiler.txt"):
        assert (data/"measure"/f).read_bytes()==(data/"replicate"/f).read_bytes()
    assert set(times)==set(itertools.product(SEEDS,cases,range(1,6)))
    runs,comparison,accuracy,tail=[],[],[],[]
    for seed in SEEDS:

        for c in cases:
            if STRATEGIES[shape(c)[1]][0]==0:
                assert history[seed,c]==history[seed,baseline(c)]
            for other in cases:
                if all(routing(t,shape(c)[1])==routing(t,shape(other)[1]) for t in TIMES):
                    assert history[seed,c]==history[seed,other]
        for k in ("label","start"):
            assert len({v[k] for (s,c,i),v in points.items() if s==seed})==1
    for c in cases:
        for s,i in itertools.product(SEEDS,STEPS):
            accuracy.append(dict(case=c,mode="lt",seed=s,**points[s,c,i]))
        for s in SEEDS:
            row=dict(case=c,seed=s)
            for k in ("train","test","oracle","master","delivery","dw_rel","delta"):
                row[k]=median(points[s,c,i][k] for i in TAIL)
                row[k+"_ratio"]=median(points[s,baseline(c),i][k] for i in TAIL)/row[k]
            tail.append(row)
    for clock in ("event","wall"):
        v={(s,c):median(times[s,c,r][clock] for r in range(1,6)) for s,c in itertools.product(SEEDS,cases)}
        for tag,members in [*BUILDS.items(),("both",BUILDS)]:
            for c in cases:
                v[tag,c]=median(v[j,c] for j in members)
        for c in cases:
            def speed(tag):
                return v[tag,baseline(c)]/v[tag,c]
            for tag in (*SEEDS,*BUILDS,"both"):
                row=dict(case=c,clock=clock,tag=tag,us=v[tag,c],speed=speed(tag),
                         delta_us=v[tag,c]-v[tag,baseline(c)],rows_s=shape(c)[0]*1.e6/v[tag,c])
                if tag=="both":
                    extremes=[]
                    for s in SEEDS:
                        a,b=([times[s,key,r][clock] for r in range(1,6)] for key in (baseline(c),c))
                        extremes.append(min(a)/max(b))
                    row["worst"]=min(extremes)
                    q=[x["test_ratio"] for x in tail if x["case"]==c]
                    row.update(a=speed("a"),b=speed("b"),
                               gate=BASE["gate"]([speed(j) for j in BUILDS],[speed(j) for j in SEEDS]),
                               min_ratio=min(q),max_ratio=max(q),close=int(min(q)>=.95 and max(q)<=1.05))
                (comparison if tag=="both" else runs).append(row)
    resources=[dict(case=c,slot=j,**attrs[c,j]) for c in cases for j in range(8)]
    for name,rows in (("startup",startup),("scratch",scratch),("resources",resources),("runs",runs),("comparison",comparison),("precision",accuracy),("tail",tail)):
        write(dest/(name+".csv"),rows)


if __name__=="__main__":
    analyze(ROOT/"data",ROOT/"reports")
