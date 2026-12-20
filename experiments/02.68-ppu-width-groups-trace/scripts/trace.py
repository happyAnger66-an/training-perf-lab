"""Trace the full chain with the exact unprofiled device functions."""
import json
from pathlib import Path
import random
import sys
import tempfile
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[2]/"02.67-ppu-dw-width-groups/scripts"))
from shared import Case,MODES,PARTS,TS,LS,init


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
        assert e["lane"]==0
        if e["kind"]=="gpu_memcpy":
            e.update(name="memcpy",grid=[e["nbytes"]],block=[])
        sig=e["name"],tuple(e["grid"]),tuple(e["block"])
        if sig not in lookup:
            lookup[sig]=len(labels)
            labels.append(sig)
        rows.append([lookup[sig],e["start"],e["us"]])
    return dict(labels=labels,events=rows)


out,seed=Path(sys.argv[1]),int(sys.argv[2])
rng=random.Random(seed)
lib=init(out)
with (out/"events.jsonl").open("x") as f:
    cases=[(t,l,p) for t in TS for l in LS for p in PARTS]
    rng.shuffle(cases)
    for t,l,p in cases:
        c=Case(lib,t,l,p,seed)
        for mode in rng.sample(MODES,len(MODES)):
            for _ in range(4):
                c.launch(mode,True)
            c.clear(mode,True)
            with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                                                     torch.profiler.ProfilerActivity.CUDA]) as prof:
                for _ in range(4):
                    c.launch(mode,True)
                torch.cuda.synchronize()
            events=extract(prof)
            print(t,l,p,mode,len(events),flush=True)
            row=dict(t=t,l=l,h=4096,o=8192,p=p,seed=seed,version=130000,mode=mode,dist="independent",
                     calls=4,**compress(events),**c.verify(mode))
            print(json.dumps(row),file=f,flush=True)
        del c
lib.close_handle()
