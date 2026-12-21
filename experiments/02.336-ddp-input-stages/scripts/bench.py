"""Observe input preparation, upload and computation without synchronizing every step."""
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


MODES=['resident','cached','pin0','pin2','direct']
STEPS=16
WARM=8
WINDOWS=7


class Batches(torch.utils.data.Dataset):
    def __init__(self,seed):
        g=torch.Generator().manual_seed(seed)
        self.bank=torch.randn(8,2048,2048,generator=g).bfloat16().share_memory_()
        self.order=torch.stack([torch.randperm(2048,generator=g) for _ in range(8)]).share_memory_()

    def fill(self,i,out):
        return torch.index_select(self.bank[i%8],0,self.order[i%8],out=out)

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
    workers=2 if mode=='pin2' else 0
    kwargs=dict(multiprocessing_context='spawn',prefetch_factor=2,timeout=60) if workers else {}
    device=torch.empty_like(ring[0])
    if mode.startswith('pin'):
        loader=torch.utils.data.DataLoader(dataset,batch_size=None,num_workers=workers,pin_memory=True,**kwargs)
        iterator=iter(loader)
    if mode=='cached':
        cached=[dataset[i][1].pin_memory() for i in range(8)]
    if mode=='direct':
        buffers=[torch.empty_like(dataset.bank[0],pin_memory=True) for _ in range(2)]
    marks=[[torch.cuda.Event(enable_timing=True) for _ in range(3)] for _ in range(len(dataset))]
    for triple in marks:
        for e in triple:
            e.record()
    torch.cuda.synchronize()
    dist.barrier()
    stages=[]
    drains=[]
    times=[]
    step=0
    for window in range(WINDOWS+1):
        if window:
            dist.barrier()
            torch.cuda.synchronize()
            start=time.perf_counter_ns()
        for _ in range(STEPS if window else WARM):
            a=time.perf_counter_ns()
            if mode=='direct':
                if step>=2:
                    marks[step-2][1].synchronize()
                host=dataset.fill(step,buffers[step%2])
            elif mode=='cached':
                host=cached[step%8]
            elif not resident:
                idx,host=next(iterator)
                if idx!=step or not host.is_pinned():
                    raise ValueError('wrong loader batch')
            b=time.perf_counter_ns()
            ev=marks[step]
            ev[0].record()
            if resident:
                data=ring[step%8]
            else:
                device.copy_(host,non_blocking=True)
                data=device
            ev[1].record()
            c=time.perf_counter_ns()
            if not step and not torch.equal(data,ring[0]):
                raise ValueError("invalid transfer")
            opt.zero_grad(set_to_none=True)
            x,y=data.split(1024,dim=1)
            loss=(net(x)-y.float()).square().mean()
            loss.backward()
            opt.step()
            if not step:
                first_loss=loss.item()
            ev[2].record()
            if window:
                stages.append([(b-a)/1000,(c-b)/1000,(time.perf_counter_ns()-c)/1000])
            step+=1
        tail=time.perf_counter_ns()
        torch.cuda.synchronize()
        end=time.perf_counter_ns()
        if window:
            drains.append((end-tail)/1000)
            times.append((end-start)/1000/STEPS)
    for row,(a,b,c) in zip(stages,marks[WARM:]):
        row.extend([a.elapsed_time(b)*1000,b.elapsed_time(c)*1000])
    if not resident and not torch.equal(device,ring[-1]):
        raise ValueError("last batch mismatch")
    if mode.startswith('pin'):
        del iterator,loader
    final=weights(net)
    check=final.clone()
    dist.broadcast(check,0)
    if not torch.equal(check,final) or not final.isfinite().all().item():
        raise ValueError("replica mismatch")
    with torch.no_grad():
        x,y=ring[0].split(1024,dim=1)
        last_loss=(net.module(x)-y.float()).square().mean().item()
    return dict(mode=mode,workers=workers,us=times,stages=stages,drains=drains,
                initial=first_loss,final=last_loss,steps=step),final-initial


def run(out,trial):
    local=int(os.environ['LOCAL_RANK'])
    torch.cuda.set_device(local)
    dist.init_process_group('nccl',device_id=torch.device('cuda',local),timeout=timedelta(seconds=90))
    rank=dist.get_rank()
    try:
        if local==0:
            (out/f'sdk-{rank}.txt').write_text(f'{torch.__version__} {torch.version.cuda}\n')
        seed=336 if trial=='A' else 1336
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
