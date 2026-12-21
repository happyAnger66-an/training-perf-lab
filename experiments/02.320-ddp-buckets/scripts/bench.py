"""Real DDP gradient buckets. No instrumentation hook on the hot path."""
from datetime import timedelta
import json
import os
from pathlib import Path
import sys
import time

import torch
import torch.distributed as dist
from torch import nn
from torch.nn.parallel import DistributedDataParallel as DDP

WIDTH = 1024
LAYERS = 16
CAPS = (1,4,8,16,25,64)
WARMUP = 10
WINDOWS = 7
STEPS = 6


class ResidualMLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.ModuleList(nn.Linear(WIDTH,WIDTH,bias=False,device="cuda") for _ in range(LAYERS))

    def forward(self, x):
        for layer in self.layers:
            x = x + torch.nn.functional.linear(x,layer.weight.bfloat16()).relu()*0.125
        return x.float()


def train(model,x,target,opt):
    opt.zero_grad(set_to_none=True)
    loss = (model(x)-target).square().mean()
    loss.backward()
    opt.step()
    return loss.detach()


def sample(x,target,local,seed,cap):
    torch.manual_seed(seed)
    model = DDP(ResidualMLP(),device_ids=[local],bucket_cap_mb=cap,gradient_as_bucket_view=True)
    opt = torch.optim.SGD(model.parameters(),lr=0.1,foreach=False)
    for i in range(WARMUP):
        loss = train(model,x,target,opt)
        if i==0:
            initial = loss.item()
    timed=[]
    for _ in range(WINDOWS):
        torch.cuda.synchronize()
        dist.barrier()
        torch.cuda.synchronize()
        start=time.perf_counter_ns()
        for _ in range(STEPS):
            loss = train(model,x,target,opt)
        torch.cuda.synchronize()
        timed.append((time.perf_counter_ns()-start)/1000/STEPS)
    info=model._get_ddp_logging_data()
    sizes=info.get('rebuilt_bucket_sizes','')
    if not sizes:
        raise ValueError("DDP did not report rebuilt sizes")
    sizes=[int(n.strip()) for n in sizes.split(',')]
    if sum(sizes)!=WIDTH*WIDTH*LAYERS*4:
        raise ValueError("incomplete bucket list")
    weights=torch.cat([p.detach().reshape(-1) for p in model.parameters()])
    ref=weights.clone()
    dist.broadcast(ref,src=0)
    if not torch.equal(ref,weights) or not weights.isfinite().all().item():
        raise ValueError("unstable replica")
    with torch.no_grad():
        final=(model(x)-target).square().mean().item()
    if not (0<final<initial):
        raise ValueError("loss did not decrease")
    return dict(cap=cap,buckets=sizes,us=timed,initial=initial,final=final),weights


def run(out,trial):
    local=int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local)
    dist.init_process_group("nccl",device_id=torch.device("cuda",local),timeout=timedelta(seconds=90))
    rank=dist.get_rank()
    try:
        if local==0:
            (out/f'sdk-{rank}.txt').write_text(f'{torch.__version__} {torch.version.cuda}\n')
        seed=42 if trial=="A" else 142
        with (out/f'rank-{rank:02}.jsonl').open("x") as f:
            for batch in ((128,2048) if trial=="A" else (2048,128)):
                torch.manual_seed(seed+490+rank)
                x=torch.randn(batch,WIDTH,device="cuda").bfloat16()
                target=torch.randn(batch,WIDTH,device="cuda")
                reference=None
                for cap in CAPS if trial=="A" else reversed(CAPS):
                    row,weights=sample(x,target,local,seed,cap)
                    if reference is None:
                        reference=weights
                    rel=(weights-reference).norm()/reference.norm()
                    row.update(rank=rank,trial=trial,world=dist.get_world_size(),batch=batch,
                               rel_l2=rel.item(),seed=seed)
                    print(json.dumps(row),file=f,flush=True)
        dist.barrier()
    finally:
        dist.destroy_process_group()


if __name__=="__main__":
    run(Path(sys.argv[1]),sys.argv[2])
