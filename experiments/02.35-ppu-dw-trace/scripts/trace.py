"""Keep relative device timestamps only. Do not retain process or stream IDs."""
import ctypes as ct
import json
from pathlib import Path
import random
import sys
import tempfile
import traceback
import torch

out, seed = Path(sys.argv[1]), int(sys.argv[2])
lib = ct.CDLL(str((out/"trace.so").resolve()))
lib.init_handle.restype=ct.c_int
lib.close_handle.restype=None
lib.reference.argtypes=[ct.c_int]*3+[ct.c_void_p]*4
lib.reference.restype=None
lib.run.argtypes=[ct.c_int]*4+[ct.c_void_p]*4
lib.run.restype=None
modes=("beta32","beta16","join16","scalar","vec4","vec8")
torch.cuda.init()


def extract(prof):
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp)/"timeline.json"
        prof.export_chrome_trace(str(path))
        events = sorted((e for e in json.loads(path.read_text())["traceEvents"]
                         if e.get("cat") in ("kernel","gpu_memcpy")),key=lambda e:e["ts"])
    assert events
    lanes = {}
    rows = []
    for e in events:
        k = e["args"].get("stream",e["tid"])
        lane = lanes.setdefault(k,len(lanes))
        row = dict(lane=lane,kind=e["cat"],start=round(e["ts"]-events[0]["ts"],4),us=e["dur"])
        if e["cat"]=="kernel":
            row.update(name=e["name"],grid=e["args"]["grid"],block=e["args"]["block"])
        else:
            row.update(nbytes=e["args"].get("bytes"))
        rows.append(row)
    return rows


def collect(t,rng,f):
    h,o=4096,8192
    def signed(rows,cols):
        return (2*torch.randint(0,2,(rows,cols),device="cuda",dtype=torch.int8)-1).bfloat16()
    g,x=signed(4*t,o),signed(4*t,h)
    hi=torch.empty((o,h),device="cuda",dtype=torch.float32)
    lo=torch.empty_like(hi,dtype=torch.bfloat16)
    gt=torch.empty((o,t),device="cuda",dtype=torch.bfloat16)
    exact=torch.zeros_like(hi)
    step=torch.zeros_like(lo)
    for i in range(4):
        torch.cuda.synchronize()
        lib.reference(t,h,o,g[i*t:].data_ptr(),x[i*t:].data_ptr(),gt.data_ptr(),hi.data_ptr())
        exact.add_(hi)
        step.copy_(step.float()+hi)
    once=exact.bfloat16()
    rows=torch.randint(o,(257,),device="cuda")
    cols=torch.randint(h,(257,),device="cuda")
    terms=g[:,rows].cpu().float()*x[:,cols].cpu().float()
    assert torch.equal(terms.sum(0),exact[rows,cols].cpu())
    running=torch.zeros(257,dtype=torch.bfloat16)
    for v in terms.split(t):
        running=(running.float()+v.sum(0)).bfloat16()
    assert torch.equal(running,step[rows,cols].cpu())
    args=(t,h,o,g.data_ptr(),x.data_ptr(),hi.data_ptr(),lo.data_ptr())
    for i in rng.sample(range(len(modes)),len(modes)):
        torch.cuda.synchronize()
        for _ in range(4):
            lib.run(i,*args)
        torch.cuda.synchronize()
        hi.fill_(float("nan")); lo.fill_(float("nan"))
        torch.cuda.synchronize()
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                                                 torch.profiler.ProfilerActivity.CUDA]) as prof:
            for _ in range(8):
                lib.run(i,*args)
            torch.cuda.synchronize()
        assert torch.equal(hi if i==0 else lo,exact if i==0 else step if i==1 else once),modes[i]
        events=extract(prof)
        print(t,modes[i],len(events),flush=True)
        print(json.dumps(dict(t=t,h=h,o=o,seed=seed,mode=modes[i],policy_id=i,calls=8,
                              version=version,checked=h*o,cpu=257,events=events)),file=f,flush=True)


version=lib.init_handle()
torch.manual_seed(seed)
rng=random.Random(seed)
try:
    with (out/"events.jsonl").open("x") as f:
        for t in rng.sample([128,256,1024],3):
            collect(t,rng,f)
finally:
    lib.close_handle()
