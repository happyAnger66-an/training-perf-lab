"""Collect device-only records. No absolute timestamps, host trace or process IDs."""
import ctypes as ct
import json
import random
import sys
import tempfile
from pathlib import Path

import torch

out=Path(sys.argv[1])
seed=int(sys.argv[2])
torch.manual_seed(seed)
rng=random.Random(seed)
lib=ct.CDLL(str((out/"trace.so").resolve()))
lib.run.argtypes=[ct.c_int]*4+[ct.c_void_p]*4
lib.run.restype=None
lib.init_handle.restype=ct.c_int
lib.close_handle.restype=None
modes=("separate","beta","joined","zero","one","add")
version=lib.init_handle()
shapes=[(t,4096,o) for t in (128,256,1024) for o in (4096,8192)]
rng.shuffle(shapes)


def collect(t,h,o,f):
    opts=dict(device="cuda",dtype=torch.bfloat16)
    g=torch.randint(-8,9,(4*t,o),**opts)/8
    x=torch.randint(-8,9,(4*t,h),**opts)/8
    c=torch.empty((o,h),device="cuda",dtype=torch.float32)
    tmp=torch.empty_like(c)
    args=(t,h,o,g.data_ptr(),x.data_ptr(),c.data_ptr(),tmp.data_ptr())
    lib.run(2,*args)
    ref=c.clone()
    lib.run(3,*args)
    first=c.clone()
    torch.cuda.synchronize()
    rows=torch.randint(o,(257,),device="cuda")
    cols=torch.randint(h,(257,),device="cuda")
    products=g[:,rows].cpu().float()*x[:,cols].cpu().float()
    assert torch.equal(products.sum(0), ref[rows,cols].cpu())
    assert torch.equal(products[:t].sum(0), first[rows,cols].cpu())
    for i in rng.sample(range(len(modes)),len(modes)):
        tmp.copy_(first)
        c.zero_()
        torch.cuda.synchronize()
        for _ in range(4):
            lib.run(i,*args)
        torch.cuda.synchronize()
        c.zero_()
        torch.cuda.synchronize()
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                                                 torch.profiler.ProfilerActivity.CUDA]) as prof:
            for _ in range(4):
                lib.run(i,*args)
            torch.cuda.synchronize()
        expected=ref if i<3 else first if i==3 else first*4
        assert torch.equal(expected,c), (t,o,modes[i])
        with tempfile.TemporaryDirectory() as work:
            tmpfile=Path(work)/"trace.json"
            prof.export_chrome_trace(str(tmpfile))
            events=sorted([e for e in json.loads(tmpfile.read_text())["traceEvents"]
                           if e.get("cat")=="kernel"],key=lambda e:e["ts"])
        assert events and len(events)%4==0, (modes[i],len(events))
        record=dict(t=t,h=h,o=o,seed=seed,mode=modes[i],calls=4,checked=o*h,version=version,
                    events=[dict(name=e["name"],start=round(e["ts"]-events[0]["ts"],4),
                                 us=e["dur"],grid=e["args"]["grid"],block=e["args"]["block"])
                            for e in events])
        print(json.dumps(record),file=f,flush=True)
        print(t,o,modes[i],len(events)//4,flush=True)


try:
    with (out/"events.jsonl").open("x") as f:
        for shape in shapes:
            collect(*shape,f)
finally:
    lib.close_handle()
