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
CASES=("t540_0","t540_1")
STRATEGIES=[[2,1],[2,1]]


def routing(t,policy):
    policy=STRATEGIES[policy][0]
    # 0 full, 1 all single-row, 2 all double-row, 3/4 selective.
    if policy==0 or (policy==3 and t>551) or (policy==4 and t>555):
        return 0,0
    return t-511,(1 if policy==1 else 2)


LIMITS=(1024,1024)
JOINT=[1,1]
CUTOFF=[256,64]
SEED_OFFSET=2800
WIDTHS=[-1,-1]
ACT=[1,1]
SHARE=[2,2]
WINDOWS=[64,72,80,88,96,104,112,120,128,136,144,152,160,192,256,384,512,768]
GRIDS=[[64,80,96,112,128,144,160,192,256,384,512,768],[80,96,112,128,144,160,192,256,384,512,768],[96,112,128,144,160,192,256,384,512,768]]
RULES=["first","twice","margin"]
MARGIN=.228


def accepted(rule,values):
    if rule=="twice":
        return len(values)>=2 and max(values[-2:])<=.23
    if rule=="margin":
        return values[-1]<=MARGIN
    assert rule=="first"
    return values[-1]<=.23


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
    online=[]
    METHODS=["first","twice","margin"]
    windows,stopping=[],[]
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
                short=x["probe"]["windows"]
                assert len(short)==len(WINDOWS)*5
                assert len({(v["repeat"],v["steps"]) for v in short})==len(short)
                assert {v["repeat"] for v in short}==set(range(1,6))
                assert {v["steps"] for v in short}==set(WINDOWS)
                selected=None
                for step in sorted(WINDOWS):
                    group=[v for v in short if v["steps"]==step]
                    assert step%8==0 and 0<step<=LAST and len(group)==5
                    assert all(v["byte_diff"]==0 for v in group)
                    for field in ("elapsed_us","wall_ns","valid","test"):
                        assert all(0<v[field]<math.inf for v in group)
                    valid,test=group[0]["valid"],group[0]["test"]
                    assert all((v["valid"],v["test"])==(valid,test) for v in group)
                    if step in STEPS:
                        assert valid==next(v["delivery"] for v in x["checks"] if v["i"]==step)
                    us=median(v["elapsed_us"] for v in group)
                    wall=median(v["wall_ns"] for v in group)/1000
                    item=dict(case=c,seed=seed,init=seed+SEED_OFFSET,steps=step,
                              event_us=us,wall_us=wall,valid=valid,test=test)
                    windows.append(item)
                    if selected is None and valid<=.23:
                        selected=item.copy()
                if selected is None:
                    selected=dict(case=c,seed=seed,init=seed+SEED_OFFSET,steps=0,
                                  event_us="",wall_us="",valid="",test="")
                selected["confirmed"]=int(bool(selected["steps"]) and selected["test"]<=.23)
                stopping.append(selected)
                stream=x["probe"]["online"]
                paths=tuple(METHODS)
                assert len(stream)==len(GRIDS)*len(paths)*5
                assert {(v["mode"],v["grid"],v["repeat"]) for v in stream}==set(
                    itertools.product(paths,range(len(GRIDS)),range(1,6)))
                refs={v["steps"]:v for v in windows if v["seed"]==seed and v["case"]==c}
                for gi,grid in enumerate(GRIDS):
                    assert grid==sorted(set(grid)) and set(grid)<=set(WINDOWS)
                    reference=next((i for i in grid if refs[i]["valid"]<=.23),0)
                    for mode in paths:
                        reference=next((step for j,step in enumerate(grid)
                                        if accepted(mode,[refs[k]["valid"] for k in grid[:j+1]])),0)
                        trials=[v for v in stream if v["mode"]==mode and v["grid"]==gi]
                        a=trials[0]
                        seen=a["seen"]
                        assert seen and [i for i,_ in seen]==grid[:len(seen)]
                        readings=[value for _,value in seen]
                        assert all(math.isfinite(v) and v>=0 for v in readings)
                        assert not any(accepted(mode,readings[:k]) for k in range(1,len(seen)))
                        stop,y=seen[-1]
                        assert accepted(mode,readings) or stop==grid[-1]
                        assert all(v["seen"]==seen and v["steps"]==stop and v["byte_diff"]==0 for v in trials)
                        assert all(0<v["elapsed_us"]<math.inf and 0<v["wall_ns"] for v in trials)
                        assert all(v["valid"]==refs[stop]["valid"] and v["test"]==refs[stop]["test"] for v in trials)
                        err=max(abs(y-refs[i]["valid"]) for i,y in seen)
                        hit=int(accepted(mode,readings))
                        online.append(dict(case=c,seed=seed,init=seed+SEED_OFFSET,grid=gi,mode=mode,
                                           steps=stop,checks=len(seen),device=y,valid=a["valid"],test=a["test"],
                                           hit=hit,confirmed=int(hit and a["test"]<=.23),max_abs=err,
                                           reference=reference,match=int(reference==hit*stop),
                                           train_us=refs[stop]["wall_us"],
                                           event_us=median(v["elapsed_us"] for v in trials),
                                           wall_us=median(v["wall_ns"] for v in trials)/1000))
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
                    prefix=min(CUTOFF[shape(c)[1]],CUTOFF[shape(other)[1]])
                    for left,right in zip(history[seed,c],history[seed,other],strict=True):
                        if left["i"]<=prefix:
                            assert left==right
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
    for name,rows in (("online",online),("windows",windows),("stopping",stopping),("scratch",scratch),("resources",resources),("runs",runs),("comparison",comparison),("precision",accuracy),("tail",tail)):
        write(dest/(name+".csv"),rows)


if __name__=="__main__":
    analyze(ROOT/"data",ROOT/"reports")
