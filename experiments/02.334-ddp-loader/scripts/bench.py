"""Compare a resident input ring against host-side DataLoader and normal stream H2D."""
from datetime import timedelta
import time
import gc
import json
import os
from pathlib import Path
from runpy import run_path
import sys

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

MLP=run_path(str(Path(__file__).resolve().parents[2]/'02.320-ddp-buckets/scripts/bench.py'))['ResidualMLP']


MODES=['resident','page0','pin0','pin1','pin2']
STEPS=8
WARM=8
WINDOWS=7


class Batches(torch.utils.data.Dataset):
    def __init__(self,seed):
        g=torch.Generator().manual_seed(seed)
        self.bank=torch.randn(8,2048,2048,generator=g).bfloat16().share_memory_()
        self.order=torch.stack([torch.randperm(2048,generator=g) for _ in range(8)]).share_memory_()

    def __len__(self):
        return WARM+WINDOWS*STEPS

    def __getitem__(self,i):
        return i,self.bank[i%8].index_select(0,self.order[i%8])


def weights(net):
    return torch.cat([p.detach().flatten() for p in net.parameters()])


def sample(mode,dataset,ring,local,seed):
    gc.collect()
    torch.manual_seed(seed)
    net=DDP(MLP(),device_ids=[local],bucket_cap_mb=25,gradient_as_bucket_view=True)
    opt=torch.optim.SGD(net.parameters(),lr=0.1,foreach=False)
    initial=weights(net)
    resident=mode=='resident'
    workers=0 if resident else int(mode[-1])
    pinned=mode.startswith('pin')
    kwargs=dict(multiprocessing_context='spawn',prefetch_factor=2,timeout=60) if workers else {}
    device=torch.empty_like(ring[0])
    dist.barrier()
    torch.cuda.synchronize()
    start=time.perf_counter_ns()
    if not resident:
        loader=torch.utils.data.DataLoader(dataset,batch_size=None,num_workers=workers,
                                            pin_memory=pinned,**kwargs)
        iterator=iter(loader)
    first_ms=None
    waits=[]
    times=[]
    step=0
    for window in range(WINDOWS+1):
        if window:
            dist.barrier()
            torch.cuda.synchronize()
            start=time.perf_counter_ns()
        for _ in range(STEPS if window else WARM):
            if resident:
                data=ring[step%8]
                wait=0
            else:
                a=time.perf_counter_ns()
                idx,host=next(iterator)
                wait=(time.perf_counter_ns()-a)/1000
                if idx!=step or host.is_pinned()!=pinned:
                    raise ValueError("invalid input sequence or pinning")
                device.copy_(host,non_blocking=True)
                data=device
            if not step:
                first_ms=(time.perf_counter_ns()-start)/1e6
                if not torch.equal(data,ring[0]):
                    raise ValueError("invalid transfer")
            opt.zero_grad(set_to_none=True)
            x,y=data.split(1024,dim=1)
            loss=(net(x)-y.float()).square().mean()
            loss.backward()
            opt.step()
            if not step:
                first_loss=loss.item()
            if window:
                waits.append(wait)
            step+=1
        torch.cuda.synchronize()
        if window:
            times.append((time.perf_counter_ns()-start)/1000/STEPS)
    if not resident:
        if not torch.equal(device,ring[-1]):
            raise ValueError("last batch mismatch")
        del iterator,loader
    final=weights(net)
    check=final.clone()
    dist.broadcast(check,0)
    if not torch.equal(check,final) or not final.isfinite().all().item():
        raise ValueError("replica mismatch")
    with torch.no_grad():
        x,y=ring[0].split(1024,dim=1)
        last_loss=(net.module(x)-y.float()).square().mean().item()
    return dict(mode=mode,workers=workers,pinned=pinned,first_ms=first_ms,us=times,wait_us=waits,
                initial=first_loss,final=last_loss,steps=step),final-initial


def run(out,trial):
    local=int(os.environ['LOCAL_RANK'])
    torch.cuda.set_device(local)
    dist.init_process_group('nccl',device_id=torch.device('cuda',local),timeout=timedelta(seconds=90))
    rank=dist.get_rank()
    try:
        if local==0:
            (out/f'sdk-{rank}.txt').write_text(f'{torch.__version__} {torch.version.cuda}\n')
        seed=334 if trial=='A' else 1334
        dataset=Batches(seed+100+rank)
        ring=[dataset[i][1].cuda() for i in range(8)]
        results={m:sample(m,dataset,ring,local,seed) for m in (MODES if trial=='A' else MODES[::-1])}
        ref=results['resident'][1]
        with (out/f'rank-{rank:02}.jsonl').open('x') as f:
            for row,u in results.values():
                row.update(rank=rank,world=dist.get_world_size(),trial=trial,seed=seed,
                           rel=((u-ref).norm()/ref.norm()).item())
                print(json.dumps(row),file=f,flush=True)
        dist.barrier()
    finally:
        dist.destroy_process_group()


if __name__=='__main__':
    run(Path(sys.argv[1]),sys.argv[2])
