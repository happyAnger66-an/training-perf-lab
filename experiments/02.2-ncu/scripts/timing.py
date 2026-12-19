import json
import sys
from pathlib import Path
import torch
import pynvml as nv
from gemm import prepare
import os

nv.nvmlInit()
gpu = nv.nvmlDeviceGetHandleByIndex(int(os.environ['CUDA_VISIBLE_DEVICES']))
def check(expected):
    if len(nv.nvmlDeviceGetComputeRunningProcesses(gpu)) != expected:
        raise RuntimeError("GPU occupancy changed")
check(0)
sizes = [1,8,32,64,128,256,512,1024,2048,4096]
with (Path(sys.argv[1])/'timing.jsonl').open('x') as f:
    for r in range(5):
        for m in sizes[2*r:] + sizes[:2*r]:
            step = prepare(m)
            check(1)
            start,end = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
            samples = []
            for i in range(100):
                start.record()
                step()
                end.record()
                end.synchronize()
                samples.append(start.elapsed_time(end)*1000)
            check(1)
            print(json.dumps(dict(m=m,round=r+1,samples_us=samples)),file=f,flush=True)
