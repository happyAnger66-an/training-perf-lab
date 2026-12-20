"""Repeat the factorial controls in reverse order with the same data and states."""
from pathlib import Path
from runpy import run_path
import random
import json
import sys
from time import perf_counter_ns
import torch

V=run_path(str(Path(__file__).resolve().parents[2]/"02.155-ppu-train-view-factorial/scripts/variants.py"))
CASES,MODES,Sequence,init=(V[k] for k in ("CASES","MODES","Sequence","init"))


def bench(out,seed,cases=CASES,cls=Sequence):
    torch.set_num_threads(2)
    lib=init(out)
    rng=random.Random(seed)
    with (out/f"run-{seed}.jsonl").open("x") as f:
        for case in reversed(rng.sample(cases,len(cases))):
            c=cls(lib,seed,case)
            checks=c.validate()
            for i in range(1,6):
                for mode in rng.sample(MODES,len(MODES)):
                    row=dict(seed=seed,case=case,mode=mode,round=i,batch=len(c.batches),us=[],wall=[])
                    if i==1:
                        row.update(checks=checks[mode],probe=c.probe,setup_us=c.setup_us[mode])
                    a,b=(torch.cuda.Event(enable_timing=True) for _ in range(2))
                    c.reset()
                    c.run(mode)
                    torch.cuda.synchronize()
                    for _ in range(3):
                        c.reset()
                        torch.cuda.synchronize()
                        start=perf_counter_ns()
                        a.record()
                        c.run(mode)
                        b.record()
                        b.synchronize()
                        row["wall"].append((perf_counter_ns()-start)/(1000*len(c.batches)))
                        c.addresses()
                        assert c.step.item()==len(c.batches)+c.offset
                        row["us"].append(a.elapsed_time(b)*1000/len(c.batches))
                    c.audit_inputs()
                    row.update(labels_changed=0,inputs_changed=0,tail_nonzero=0,
                               ignored_nonzero=int(c.res[:c.extra].count_nonzero()) if case.startswith("v") else 0)
                    print(json.dumps(row,allow_nan=False),file=f,flush=True)
            print(seed,case,flush=True)
            del c
            lib.finish_lt()
    lib.close_handle()


if __name__=="__main__":
    bench(Path(sys.argv[1]),int(sys.argv[2]))
