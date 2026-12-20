"""Trace the full chain with the exact unprofiled device functions."""
import json
from pathlib import Path
import random
import sys
import tempfile
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[2]/"02.87-ppu-clip-refresh/scripts"))
from refresh import Case,CASES,MODES,stages,init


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
    for case in rng.sample(CASES,len(CASES)):
        c=Case(lib,case,seed)
        c.tracing=True
        stage=stages(case)[0]
        for mode in rng.sample(MODES,len(MODES)):
            for _ in range(4):
                c.prepare(stage)
                c.launch(mode,stage)
            c.clear(stage)
            with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                                                     torch.profiler.ProfilerActivity.CUDA]) as prof:
                for _ in range(4):
                    c.prepare(stage)
                    c.launch(mode,stage)
                torch.cuda.synchronize()
            events=extract(prof)
            print(case,stage,mode,len(events),flush=True)
            row=dict(case=case,stage=stage,mode=mode,seed=seed,calls=4,
                     **compress(events),**c.verify(mode,stage))
            print(json.dumps(row),file=f,flush=True)
        del c
lib.close_handle()
