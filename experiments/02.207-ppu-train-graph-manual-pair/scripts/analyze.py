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

WINDOWS=(8,16,32,64,128,256,512)
REPEATS=7


def shape(c):
    t,r=map(int,c[1:].split("_")[:2])
    assert c.startswith("t") and 0<=r<t<=1024
    return t,r


def baseline(c):
    return f"t{shape(c)[0]}_0"


def check(c,i,x):
    t,_=shape(c)
    assert x["dx_checked"]==8*t*512 and x["dx_diff"]==0 and 0<=x["dx_rel"]<.01
    # The shared checker covers the unchanged H x O gradient and loss identities.
    return M["check"]("t512",i,x)


def analyze(data,dest,cases=CASES):
    if not __debug__:
        raise RuntimeError("assertions required")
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
                assert mean*8==sum(TIMES) and len(slots)==8
                for j,(t,p) in enumerate(zip(TIMES,slots,strict=True)):
                    assert p["query"]==0 and 1<=len(p["status"])<=p["found"]<=4
                    assert p["status"][-1]==0 and all(p["status"][:-1])
                    r,kind=routing(t,policy)
                    assert (p["t"],p["k"],p["rows"],p["kind"])==(t,t-r,r,kind)
                    props={k:p[k] for k in ("t","k","rows","kind","regs","local_bytes","shared_bytes","max_threads")}
                    assert all(v>=0 for v in props.values())
                    assert attrs.setdefault((c,j),props)==props
                history[seed,c]=x["checks"]
                for i,y in zip(STEPS,x["checks"],strict=True):
                    points[seed,c,i]=dict(**check(c,i,y),**y["lt"])
    for f in ("sdk.txt","compiler.txt"):
        assert (data/"measure"/f).read_bytes()==(data/"replicate"/f).read_bytes()
    assert set(times)==set(itertools.product(SEEDS,cases,range(1,6)))
    runs,comparison,accuracy,tail=[],[],[],[]
    for seed in SEEDS:

        for k in ("label","start"):
            assert len({v[k] for (s,c,i),v in points.items() if s==seed})==1
    for c in cases:
        for s,i in itertools.product(SEEDS,STEPS):
            accuracy.append(dict(case=c,mode="lt",seed=s,**points[s,c,i]))
        for s in SEEDS:
            row=dict(case=c,seed=s)
            for k in ("train","test","oracle","master","dw_rel","delta"):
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
    for name,rows in (("resources",resources),("runs",runs),("comparison",comparison),("precision",accuracy),("tail",tail)):
        write(dest/(name+".csv"),rows)


    analyze_short(data,dest)


def analyze_short(data,dest):
    methods=("direct","fresh","manual","reuse")
    raw=[]
    times={}
    for name,seeds in zip(("measure","replicate"),BUILDS.values()):
        for seed in seeds:
            runs=(data/name/f"run-{seed}.jsonl").read_text().splitlines()
            direct,=[x for x in map(json.loads,runs) if x["case"]==CASES[0] and x["round"]==1]
            rows=direct["probe"]["short"]
            assert len(rows)==len(WINDOWS)*len(methods)*REPEATS
            for row in rows:
                step,r,m=row["steps"],row["repeat"],row["method"]
                assert step in WINDOWS and 1<=r<=REPEATS and m in methods
                assert row["checked"]>=sum(TIMES)*512*2+512*256*18 and row["byte_diff"]==0
                assert min(row[k+"_ns"] for k in ("prepare","submit","drain"))>=0
                assert row["wall_ns"]==sum(row[k+"_ns"] for k in ("prepare","submit","drain"))>0
                key=seed,step,r,m
                assert key not in times
                times[key]=row
                raw.append(dict(seed=seed,**row))
            for step,r in itertools.product(WINDOWS,range(1,REPEATS+1)):
                assert sorted(times[seed,step,r,m]["order"] for m in methods)==[0,1,2,3]
    assert len({x["checked"] for x in raw})==1
    result=[]
    for step in WINDOWS:
        us={}
        for field in ("wall","prepare","submit","drain"):
            for m in methods:
                for seed in SEEDS:
                    us[seed,m,field]=median(times[seed,step,i,m][field+"_ns"] for i in range(1,REPEATS+1))/1000
                for tag,keys in [*BUILDS.items(),("both",BUILDS)]:
                    us[tag,m,field]=median(us[s,m,field] for s in keys)
        for m in methods:
            def ratio(s):
                return us[s,"direct","wall"]/us[s,m,"wall"]
            ab=[ratio(k) for k in BUILDS]
            seeds=[ratio(k) for k in SEEDS]
            result.append(dict(steps=step,method=m,wall_us=us["both",m,"wall"],
                               us_step=us["both",m,"wall"]/step,prepare_us=us["both",m,"prepare"],
                               submit_us=us["both",m,"submit"],drain_us=us["both",m,"drain"],
                               speed=ratio("both"),a=ab[0],b=ab[1],min_seed=min(seeds),max_seed=max(seeds),
                               gate=BASE["gate"](ab,seeds)))
    write(dest/"short.csv",result)
    write(dest/"windows.csv",raw)


if __name__=="__main__":
    analyze(ROOT/"data",ROOT/"reports")
