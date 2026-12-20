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
modes=tuple(f"{d}_p{p}" for d in ("fp32","bf16") for p in range(1,5))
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


def collect(t,o,rng,f):
    h=4096
    def signed(rows,cols):
        return (2*torch.randint(0,2,(rows,cols),device="cuda",dtype=torch.int8)-1).bfloat16()
    g,x=signed(4*t,o),signed(4*t,h)
    hi=torch.empty((o,h),device="cuda",dtype=torch.float32)
    lo=torch.empty_like(hi,dtype=torch.bfloat16)
    gt=torch.empty((o,t),device="cuda",dtype=torch.bfloat16)
    exact=torch.zeros_like(hi)
    slots=torch.empty((4,o,h),device="cuda",dtype=torch.float32)
    for i in range(4):
        torch.cuda.synchronize()
        lib.reference(t,h,o,g[i*t:].data_ptr(),x[i*t:].data_ptr(),gt.data_ptr(),hi.data_ptr())
        exact.add_(hi)
    once=exact.bfloat16()
    rows=torch.randint(o,(257,),device="cuda")
    cols=torch.randint(h,(257,),device="cuda")
    terms=g[:,rows].cpu().float()*x[:,cols].cpu().float()
    assert torch.equal(terms.sum(0),exact[rows,cols].cpu())
    args=(t,h,o,g.data_ptr(),x.data_ptr(),slots.data_ptr(),lo.data_ptr())
    size=8 if o==8192 else 4
    for i in rng.sample(range(size),size):
        torch.cuda.synchronize()
        for _ in range(4):
            lib.run(i,*args)
        torch.cuda.synchronize()
        slots.fill_(float("nan")); lo.fill_(float("nan"))
        torch.cuda.synchronize()
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                                                 torch.profiler.ProfilerActivity.CUDA]) as prof:
            for _ in range(8):
                lib.run(i,*args)
            torch.cuda.synchronize()
        assert torch.equal(slots[0] if i<4 else lo,exact if i<4 else once),modes[i]
        events=extract(prof)
        print(t,modes[i],len(events),flush=True)
        print(json.dumps(dict(t=t,h=h,o=o,seed=seed,mode=modes[i],policy_id=i,calls=8,
                              version=version,checked=h*o,cpu=257,events=events)),file=f,flush=True)


version=lib.init_handle()
torch.manual_seed(seed)
rng=random.Random(seed)
try:
    with (out/"events.jsonl").open("x") as f:
        for t,o in rng.sample([(t,o) for t in (128,256,1024) for o in (4096,8192)],6):
            collect(t,o,rng,f)
finally:
    lib.close_handle()
