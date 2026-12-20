"""Audit heuristic results separately from actual execution and verification."""
import json
from math import isfinite
from pathlib import Path
from runpy import run_path
from statistics import median

ROOT=Path(__file__).resolve().parents[1]
M=run_path(str(ROOT.parent/"02.32-ppu-dw-rounding/scripts/analyze.py"))
MODES=("fp32","bf16","mixed")


def outcome(x):
    attempts=x["attempts"]
    assert 0<=len(attempts)<=x["returned"]<=4
    if x["query"]!=0:
        assert not attempts
        return "query_error",None
    if not x["returned"]:
        return "no_candidates",None
    for rank,v in enumerate(attempts):
        assert v["rank"]==rank and 0<=v["bytes"]<=32*1024*1024
        if v["status"]:
            assert "us" not in v and "checked" not in v
            continue
        assert len(attempts)==rank+1 and v["checked"]==x["o"]*x["h"]
        if v["bad"]:
            assert "us" not in v
            return "mismatch",None
        assert len(v["us"])==7 and all(y>0 and isfinite(y) for y in v["us"])
        return "verified",median(v["us"])
    assert len(attempts)==x["returned"]
    return "execution_rejected",None


def analyze(data,dest):
    if not __debug__:
        raise RuntimeError("assertions required")
    runs={}
    for name,seeds in zip(("measure","replicate"),M["BUILDS"].values()):
        path=data/name
        M["BASE"]["verify_device"](path,seeds)
        for seed in seeds:
            for line in (path/f"run-{seed}.jsonl").read_text().splitlines():
                x=json.loads(line)
                t,h,o,m=(x[k] for k in ("t","h","o","mode"))
                key=seed,t,m
                assert x["seed"]==seed and (t,h,o) in M["SHAPES"] and m in MODES and key not in runs
                result,us=outcome(x)
                runs[key]=dict(t=t,mode=m,seed=seed,query=x["query"],returned=x["returned"],
                               statuses="/".join(str(v["status"]) for v in x["attempts"]),result=result,us=us)
    assert len(runs)==36
    for f in ("sdk.txt","compiler.txt","resources.csv"):
        assert (data/"measure"/f).read_bytes()==(data/"replicate"/f).read_bytes()
    summary=[]
    for t,_,_ in M["SHAPES"]:
        for m in MODES:
            samples=[runs[s,t,m] for s in M["SEEDS"]]
            verified=sum(x["result"]=="verified" for x in samples)
            a,b=(median(runs[s,t,m]["us"] for s in ss) if verified==4 else None
                 for ss in M["BUILDS"].values())
            summary.append(dict(t=t,mode=m,queries_ok=sum(x["query"]==0 for x in samples),
                                verified=verified,status_patterns="|".join(sorted({x["statuses"] for x in samples})),
                                build_a_us=a,build_b_us=b))
    M["write"](dest/"attempts.csv",list(runs.values()))
    M["write"](dest/"summary.csv",summary)


if __name__=="__main__":
    analyze(ROOT/"data",ROOT/"reports")
