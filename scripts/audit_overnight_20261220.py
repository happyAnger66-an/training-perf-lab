"""Audit Dec 20–21 rounds 1–598. Count groups, not individual output tensors."""
import csv
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
TRACE_ONLY={19,23,25,28,29,30,31,35,38,41,43,44,46,48,50,52,54,56,58,60,62,64,66,68,70,72,74,76,78,80,82,84,86,88,90,92,94,96,98,100,102,104,106,108,110,112,114,116,118,120,122,124,126,128,130,132,134,136,138,140,142,144,146,148,150,152,154,156,158,160,162,164,166,168,170,172,174,176,178,180,182,184,186,188,190,192,194,196,198,200,202,204,206,208,210,212,214,216,218,220,222,224,226,228,230,232,234,236,238,240,242,244,246,248,250,252,254,256,258,260,262,264,266,268,270,272,274,276,278,280,282,284,286,288,290,292,294,296,298,300,302,304,306,308,310}


def counts(n,x):
    """Return validated groups, transpose checks, windows, GEMMs, trace checks."""
    if n in TRACE_ONLY:
        assert x["events"] and x["calls"]>0
        return 0,0,0,0,1
    if n in (32,33,34):
        checks=windows=gemms=0
        ops={"beta16":4,"beta32":4,"join16":1,"join32":1,"pair16":2,
             "final16":4,"reorder16":4,"cast":0,"full":4}
        for row in x.get("trials",[x]):
            checks+=int(bool(row.get("checked")))
            windows+=len(row["us"])
            gemms+=len(row["us"])*row["batch"]*ops[row["mode"]]
        return checks,0,windows,gemms,0
    if n in (217,219,221,223,225,227,229,231,233,235,237,239,241,243,245,247,249,251,253,255,257,259,261,263,265,267,269,271,273,275,277,279,281,283,285,287,289,291,293,295,297,299,301,303,305,307,309):
        assert x["batch"]==768 and len(x["us"])==len(x["wall"])==3
        assert x["labels_changed"]==x["inputs_changed"]==x["tail_nonzero"]==0
        checks=x.get("checks",[])
        steps=[8,32,128,256,512,640,672,704,736,768]
        assert [v["i"] for v in checks]==(steps if x["round"]==1 else [])
        t=int(x["case"][1:].split("_")[0])
        for v in checks:
            assert v["checked"]==512*768 and v["dx_checked"]==8*t*512
            assert v["byte_diff"]==v["low_self"]==v["dx_diff"]==0
            assert 0<=v["clip_rel"]<1.e-4 and 0<=v["dx_rel"]<.01
            assert all(0<=v["lt"][k]<.01 for k in ("z_rel","res_rel","d1_rel","d2_rel"))
            if n>=235:
                assert 0<v["blocked"]<v["dx_checked"] and v["masked_nonzero"]==0
                assert v["delivery"]>0
        if n>=269 and checks:
            p=x["probe"]
            assert 96%p["copies"]==96%p["banks"]==0
            nx,ny=p.get("x_count",p["banks"]),p.get("y_count",p["banks"])
            if n>=299:
                assert p["transfers"]==int(p["depth"]>0)
                assert p["stage_bytes"]==p["depth"]*6635520
                assert p["copies"]==(p["depth"] or p["banks"])
                assert not p["aux"] or p["depth"]>0
            elif p.get("transfers",0):
                assert p["copies"]==1 and p["stage_bytes"]==6635520
            else:
                assert p["copies"]%nx==p["copies"]%ny==0
            assert p["input_bytes"]==8*t*(512*nx+256*ny)*2
            assert "windows" not in p and "online" not in p
            if n>=283:
                first=p["first"]
                assert first["byte_diff"]==0 and first["steps"]==768
                assert first["total_ns"]==first["window_ns"]+first["setup_ns"]
                return len(checks)+1,0,4,4*768*5,0
        if 253<=n<=267 and checks:
            # Each timed window compares its complete terminal state to a saved reference.
            short=x["probe"]["windows"]
            online=x["probe"].get("online",[])
            assert bool(online)==(n>=257)
            assert len(short)%5==len(online)%5==0
            for v in short+online:
                assert 0<v["steps"]<=768 and not v["steps"]%8
                assert v["byte_diff"]==0 and v["elapsed_us"]>0 and v["wall_ns"]>0
            assert all(r["seen"][-1][0]==r["steps"] for r in online)
            # Online validation makes two additional GEMM calls per decision.
            gemms=5*sum(v["steps"] for v in short+online)+2*sum(len(v["seen"]) for v in online)
            return len(checks)+len(short)+len(online),0,3+len(short)+len(online),3*768*5+gemms,0
        # Two forwards, two parameter gradients, and one intermediate gradient.
        return len(checks),0,3,3*768*5,0
    if n in (117,119,121,123,125,127,129,131,133,135,137,139,141,143,145,147,149,151,153,155,157,159,161,163,165,167,169,171,173,175,177,179,181,183,185,187,189,191,193,195,197,199,201,203,205,207,209,211,213,215):
        # Per-trajectory checks include matched probes, never additional timed steps.
        assert x["batch"]==768 and len(x["us"])==len(x["wall"])==3
        assert x["labels_changed"]==0
        checks=x.get("checks",[])
        steps=[8,32,128,256,512,640,672,704,736,768]
        assert [v["i"] for v in checks]==(steps if x["round"]==1 else [])
        assert all(v["checked"]==512*256 and v["low_self"]==v["byte_diff"]==0 for v in checks)
        if n>=127:
            assert x["inputs_changed"]==x["tail_nonzero"]==0
        if n>=137:
            assert (x["ignored_nonzero"]>0)==x["case"].startswith("v")
        if n>=139:
            slots=8 if n>=143 else 1
            t=int(x["case"][1:].split("_")[0]) if 145<=n<=151 or n==157 or n>=163 else 513 if n==161 else 512
            assert all(v["dx_checked"]==slots*t*512 and v["dx_diff"]==0 and
                       0<=v["dx_rel"]<.01 for v in checks)
        if n in (203,205,207) and x["round"]==1 and x["case"]=="t540_0":
            # Extra short windows each include an independently verified terminal state.
            rows=x["probe"]["short"]
            assert len(rows)==7*7*(4 if n==207 else 3)
            assert all(r["byte_diff"]==0 and r["checked"]>0 and r["wall_ns"]>0 for r in rows)
            return len(checks)+len(rows),0,3+len(rows),3*(3*768+sum(r["steps"] for r in rows)),0
        # A third GEMM computes dX. Extra ring outputs change storage only.
        return len(checks),0,3,3*768*(3 if n>=139 else 2),0
    if n in (109,111,113,115):
        # Include closed-loop checkpoints only. Matched probes are outside the timers.
        wide=n>=113
        batch=32 if wide else 256
        size=4096*4096 if wide else 256*512
        steps=[8,16,32] if wide else [8,32,128,248,256]
        checks=x.get("checks",[])
        assert x["batch"]==batch and len(x["us"])==len(x["wall"])==3
        assert x["labels_changed"]==0
        assert [v["i"] for v in checks]==(steps if x["round"]==1 else [])
        assert all(v["checked"]==size and v["low_self"]==v["byte_diff"]==0 for v in checks)
        if n==115:
            expected="clipped" if x["mode"].startswith("store") else "ref"
            assert all(v["buffer_norm"]==v[expected] for v in checks)
        return len(checks),0,3,3*batch*2,0
    if n in (101,103,105,107):
        # Dual clocks share windows. Frozen replay excludes all input GEMMs.
        assert x["batch"]==256 and len(x["us"])==len(x["wall"])==3
        checks=x.get("checks",[])
        steps=[1,8,32,128,255,256] if n<=103 else [8,32,128,248,256]
        assert [v["i"] for v in checks]==(steps if x["round"]==1 else [])
        assert all(v["checked"]==256*512 and v["low_self"]==0 for v in checks)
        if n>=105:
            assert all(v["byte_diff"]==0 for v in checks)
        return len(checks),0,3,0 if n==103 else 3*256*2,0
    if n in (93,95,99):
        # Checkpoints are complete state checks. Closed-loop steps have two GEMMs.
        size=256 if n==99 else 128
        assert x["batch"]==size and len(x["us"])==3
        checks=x.get("checks",[])
        steps=[1,8,32,128,255,256] if n==99 else [1,2,8,32,128]
        assert [v["i"] for v in checks]==(steps if x["round"]==1 else [])
        assert all(v["checked"]==256*512 and v["low_self"]==0 for v in checks)
        return len(checks),0,3,3*size*(2 if n==99 else 1),0
    if n in (85,87):
        # Event and host measurements use restored gradients. No timed GEMM.
        assert x["stage"] in ("post","wall") and x["batch"]==1 and len(x["us"])==7
        assert bool(x.get("checked"))==(x["round"]==1)
        return int(x["round"]==1),0,7,0,0
    if n in (77,79,81,83,89,91,97):
        # In-place updates require a fresh or restored gradient in each window.
        assert x["stage"] in ("post","chain") and x["batch"]==1 and len(x["us"])==7
        assert bool(x.get("checked"))==(x["round"]==1)
        return int(x["round"]==1),0,7,7*int(x["stage"]=="chain"),0
    if n in (69,71,73,75):
        # Only chain timings include a GEMM. Fixed-input checks repeat across order seeds.
        assert x["stage"] in ("norm","post","chain") and x["batch"]==2 and len(x["us"])==7
        if x["stage"]=="chain":
            assert x["case"] in ("mixed","equal") and n!=71
        assert bool(x.get("checked"))==(x["round"]==1)
        return int(x["round"]==1),0,7,14*int(x["stage"]=="chain"),0
    if n in (63,65,67):
        # A batch is a single library call even if it evaluates several branch products.
        assert x["batch"]==2 and len(x["us"])==7 and type(x["full"]) is bool
        p,mode=x["p"],x["mode"]
        if n==67:
            assert mode in ("direct","groups","hybrid")
            groups={3:2,7:6,33:2}[p]
            per=p if mode=="direct" else groups
            assert x.get("launches",per)==per
        else:
            assert p in (4,16,64)
            assert mode in (("direct","reorder","interleave") if n==63 else ("direct","stack","refresh","pointer"))
            per=p if mode=="direct" else 1
        return int(bool(x.get("checked"))),0,7,14*(per+int(x["full"])),0
    if n in (57,59,61):
        # Count library calls. Split-K reductions and Q/G copies are separate device kernels.
        p,mode=x["p"],x["mode"]
        assert x["batch"]==2 and len(x["us"])==7 and type(x["full"]) is bool
        if n==57:
            assert p in (4,8,16,32,64) and mode in ("split","joint","pack")
            per=p if mode=="split" else 1
        else:
            assert p in (4,16,64)
            assert mode in (("split","wide","pack","direct") if n==59 else ("direct","wide","repack"))
            per=1 if mode in ("wide","repack") else p
            if x["full"]:
                per+=p if mode=="split" else 1
        return int(bool(x.get("checked"))),0,7,14*per,0
    if n in (51,53,55):
        # Only 02.55 projection-only trials still include GEMMs.
        assert x["batch"]==2 and len(x["us"])==7 and x["p"] in (1,4,16,64)
        if n==55:
            per=x["p"] if x["mode"]=="split" else 1
        else:
            per=x["p"] if x["full"] else 0
        return int(bool(x.get("checked"))),0,7,14*per,0
    if n in (45,47,49):
        # The post-only window consumes an existing D, the full chain computes one GEMM.
        assert type(x["full"]) is bool and x["batch"]==4 and len(x["us"])==7
        return int(bool(x.get("checked"))),0,7,28 if x["full"] else 0,0
    if n in (37,39,40):
        # Multiple rounds per shape, with a full output check only on the first.
        trials=x.get("trials",[x])
        checks=sum(bool(row.get("checked")) for row in trials)
        windows=sum(len(row["us"]) for row in trials)
        gemms=sum(len(row["us"])*row["batch"]*(1 if row["mode"] in ("pack","join") else 4)
                  for row in trials)
        return checks,0,windows,gemms,0
    if n==36:
        timed=[a for a in x["attempts"] if "us" in a]
        assert all(a["status"]==0 and not a["bad"] for a in timed)
        windows=sum(len(a["us"]) for a in timed)
        return len(timed),0,windows,windows*2,0
    windows=len(x["us"])+len(x.get("stages_us",[]))
    assert windows in (7,14)
    batch=x.get("batch",1)
    mode=x.get("mode")
    if n==17 and mode=="transpose":
        return 0,1,windows,0,0
    if n<=17:
        per=1
    elif n==18:
        per={"separate":4,"beta":4,"joined":1}[mode]
    elif n==20:
        per={"beta":4,"joined":1,"pack2":2,"pack4":1}[mode]
    elif n==21:
        per=len(x["plan"])
    elif n==22:
        per={"serial":8,"beta":8,"pairs":6,"pack":5,"early":5}[mode]
    elif n==42:
        # Four producer GEMMs, plus either one joined or four per-batch consumers.
        per=5 if mode in ("pack","early") else 8
    elif n==24:
        per=5
    elif n in (26,27):
        per={"beta":12,"defer":9,"head":7,"front":7,"front_fork":7,"pairs":7,
             "full":6,"full_fork":6,"w_first":6}[mode]
    else:
        raise ValueError(n)
    return 1,0,windows,windows*batch*per,0


def audit(last=30):
    if not __debug__:
        raise RuntimeError("assertions required")
    total=[0]*5
    for n in range(12,last+1):
        root,=(ROOT/"experiments").glob(f"02.{n}-*")
        folders=[root/"data"]
        if n==12:
            folders.append(root/"data-repeat")
        pattern="events.jsonl" if n in TRACE_ONLY else "run-*.jsonl"
        files=sorted(p for folder in folders for p in folder.rglob(pattern))
        assert len(files)==(2 if n in TRACE_ONLY else 8 if n==16 else 4)
        rows=[counts(n,json.loads(line)) for f in files for line in f.read_text().splitlines()]
        sums=[sum(v) for v in zip(*rows,strict=True)]
        assert len(sums)==5
        total=[a+b for a,b in zip(total,sums)]
        yield (f"02.{n}",*sums)
    yield ("total",*total)


def write(out,last=30):
    w=csv.writer(out,lineterminator="\n")
    w.writerow(("lesson","regular_checks","transpose_checks","windows","timed_gemms","trace_checks"))
    w.writerows(audit(last))


if __name__=="__main__":
    import argparse
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--last",type=int,choices=(30,36,42,48,56,62,68,76,84,92,100,108,116,126,144,162,178,196,216,234,252,268,282,298,308,310),default=30)
    write(sys.stdout,cli.parse_args().last)
