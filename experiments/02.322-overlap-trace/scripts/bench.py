"""Device timeline validation independent of the primary timing sweep."""
from datetime import timedelta
import json
from pathlib import Path
import os
from statistics import median
import sys
from tempfile import TemporaryDirectory
import time

import torch
import torch.distributed as dist

COUNT=12


def extract(prof):
    with TemporaryDirectory() as d:
        name=Path(d)/"measure.json"
        prof.export_chrome_trace(str(name))
        events=json.loads(name.read_text())['traceEvents']
    events=sorted([e for e in events if e.get('cat')=='kernel' and e.get('dur',0)>0],key=lambda e:e['ts'])
    labels,lanes,kernels={}, {}, []
    for e in events:
        label=labels.setdefault(e['name'],len(labels))
        lane=lanes.setdefault(e['args'].get('stream',e['tid']),len(lanes))
        kernels.append([label,lane,round(e['ts']-events[0]['ts'],3),round(e['dur'],3)])
    return list(labels),kernels


def run(out,trial):
    local=int(os.environ['LOCAL_RANK'])
    torch.cuda.set_device(local)
    dist.init_process_group("nccl",device_id=torch.device("cuda",local),timeout=timedelta(seconds=90))
    rank=dist.get_rank()
    try:
        assert dist.get_world_size()==8
        torch.manual_seed((39 if trial=='A' else 139)+rank)
        a=torch.randint(-1,2,(4096,4096),device='cuda').bfloat16()
        b=torch.randint(-1,2,(4096,4096),device='cuda').bfloat16()
        ref=torch.mm(a,b)
        c=torch.empty_like(ref)
        if not local:
            (out/'sdk-0.txt').write_text(str(torch.__version__)+'\n')
        cases=[(1,4),(1,256),(4,256)]
        with (out/f'rank-{rank:02}.jsonl').open('x') as f:
            for repeat,size in cases if trial=='A' else reversed(cases):
                g=torch.empty((COUNT,size<<19),device="cuda",dtype=torch.bfloat16)
                slices=g.unbind()

                def window():
                    t=time.perf_counter_ns()
                    for x in slices:
                        work=dist.all_reduce(x,async_op=True)
                        if mode=='serial':
                            work.wait()
                        for _ in range(repeat):
                            torch.mm(a,b,out=c)
                        if mode=='async':
                            work.wait()
                    torch.cuda.synchronize()
                    return (time.perf_counter_ns()-t)/1000/COUNT

                for mode in (('serial','async') if trial=='A' else ('async','serial')):
                    timings=[]
                    for _ in range(6):
                        g.fill_(rank+1)
                        dist.barrier()
                        torch.cuda.synchronize()
                        timings.append(window())
                    g.fill_(rank+1)
                    c.zero_()
                    dist.barrier()
                    torch.cuda.synchronize()
                    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                                                            torch.profiler.ProfilerActivity.CUDA]) as prof:
                        # Align ranks after profiler initialization. Remove this barrier in analysis.
                        dist.barrier()
                        torch.cuda.synchronize()
                        trace_us=window()
                    labels,events=extract(prof)
                    if not torch.equal(c,ref) or not (g==36).all().item():
                        raise RuntimeError("wrong output")
                    print(json.dumps(dict(trial=trial,rank=rank,repeat=repeat,mib=size,mode=mode,
                                          timings=timings[1:],trace_us=trace_us,labels=labels,events=events)),
                          file=f,flush=True)
                    dist.barrier()
                del g,slices
    finally:
        dist.destroy_process_group()


if __name__=="__main__":
    run(Path(sys.argv[1]),sys.argv[2])
