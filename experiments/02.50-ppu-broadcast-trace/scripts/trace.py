"""Trace the full chain with the exact unprofiled device functions."""
import json
from pathlib import Path
import random
import sys
import tempfile
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[2]/"02.49-ppu-dw-broadcast/scripts"))
from output import Case,MODES,SIZES,init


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

out,seed=Path(sys.argv[1]),int(sys.argv[2])
torch.manual_seed(seed)
rng=random.Random(seed)
lib=init(out)
with (out/"events.jsonl").open("x") as f:
    for o in rng.sample(SIZES,len(SIZES)):
        c=Case(lib,o,"standard",rng)
        for mode in rng.sample(MODES,len(MODES)):
            for _ in range(4):
                c.launch(mode,True)
            c.poison(True)
            with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                                                     torch.profiler.ProfilerActivity.CUDA]) as prof:
                for _ in range(8):
                    c.launch(mode,True)
                torch.cuda.synchronize()
            if mode=="stage":
                ref=(c.ref*c.scale.item()).view(torch.int32)
                assert torch.equal(c.tmp.cpu().view(torch.int32),ref)
            events=extract(prof)
            print(o,mode,len(events),flush=True)
            row=dict(t=256,h=4096,o=o,seed=seed,version=130000,mode=mode,calls=8,events=events,**c.check())
            print(json.dumps(row),file=f,flush=True)
        del c
lib.close_handle()
