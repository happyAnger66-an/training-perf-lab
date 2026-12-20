"""Trace the full chain with the exact unprofiled device functions."""
import json
from pathlib import Path
import random
import sys
import tempfile
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[2]/"02.299-ppu-train-relu-async-299/scripts"))
from variants import Sequence,CASES,MODES,init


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

def compress(events):
    labels,lookup,rows=[],{},[]
    for e in events:
        # Preserve stream identity for asynchronous device copies.
        if e["kind"]=="gpu_memcpy":
            e.update(name="memcpy",grid=[e["nbytes"]],block=[])
        sig=e["name"],tuple(e["grid"]),tuple(e["block"])
        if sig not in lookup:
            lookup[sig]=len(labels)
            labels.append(sig)
        rows.append([lookup[sig],e["start"],e["us"]])
    return dict(labels=labels,events=rows,lanes=[e["lane"] for e in events])


out,seed=Path(sys.argv[1]),int(sys.argv[2])
torch.set_num_threads(2)
rng=random.Random(seed)
lib=init(out)
with (out/"events.jsonl").open("x") as f:
    for case in rng.sample(CASES,len(CASES)):
        c=Sequence(lib,seed,case)
        for mode in rng.sample(MODES,len(MODES)):
            c.reset()
            c.run(mode)
            torch.cuda.synchronize()
            saved=[x.clone() for x in (*c.states,c.d,c.low,c.dx)]
            c.reset()
            torch.cuda.synchronize()
            with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                                                     torch.profiler.ProfilerActivity.CUDA]) as prof:
                c.run(mode)
                torch.cuda.synchronize()
            events=extract(prof)
            assert all(torch.equal(x,y) for x,y in zip((*c.states,c.d,c.low,c.dx),saved))
            assert c.step.item()==len(c.batches)
            c.audit_inputs()
            train,test=c.losses()
            row=dict(case=case,mode=mode,seed=seed,calls=len(c.batches),
                     **compress(events),step=c.step.item(),train=train,test=test)
            print(json.dumps(row),file=f,flush=True)
            print(case,mode,len(events),flush=True)
        del c
        lib.finish_lt()
lib.close_handle()
