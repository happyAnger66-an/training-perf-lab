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
Invoke = ct.CFUNCTYPE(None,ct.c_void_p,ct.POINTER(ct.c_double))
Capture = ct.CFUNCTYPE(ct.c_int,ct.c_int,Invoke,ct.c_void_p)
lib.trace_case.argtypes = [ct.c_int, ct.c_int, ct.c_int, Capture]
lib.trace_case.restype = ct.c_int
modes = ("head_plain","head_mark","head_wait","front_plain","front_mark","front_wait")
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


def collect(t,l,f):
    results = []
    @Capture
    def capture(i,invoke,ctx):
        try:
            def block():
                values=(ct.c_double*5)()
                trials=[]
                for _ in range(8):
                    invoke(ctx,values)
                    trials.append(list(values))
                return trials
            before=block()
            with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                                                     torch.profiler.ProfilerActivity.CUDA]) as prof:
                during=block()
            after=block()
            rows = extract(prof)
            counts = {k:sum(x["kind"]==k for x in rows) for k in ("kernel","gpu_memcpy")}
            print(t,l,modes[i],counts,sorted({x["lane"] for x in rows}),flush=True)
            results.append(dict(t=t,h=4096,o=8192,l=l,seed=seed,mode=modes[i],policy_id=i,events=rows,before=before,during=during,after=after))
            return 0
        except Exception:
            traceback.print_exc()
            return -1

    version = lib.trace_case(seed,t,l,capture)
    assert version>0 and len(results)==6, version
    for row in results:
        row.update(version=version,checked_dw=4096*8192,checked_dx=4*t*4096,checked_dz=4*t*4096,calls=8)
        print(json.dumps(row),file=f,flush=True)


cases = [(256,2048),(1024,2048),(1024,8192)]
random.Random(seed).shuffle(cases)
with (out/"events.jsonl").open("x") as f:
    for t,l in cases:
        collect(t,l,f)
