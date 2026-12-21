"""Control copy stream and device slot count separately from data preparation."""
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


MODES=['resident']+[s+'_'+m for s in ('cached','loader') for m in ('same','one','dual')]
STEPS=24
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


def sample(mode,dataset,ring,cached,local,seed):
    gc.collect()
    torch.manual_seed(seed)
    net=DDP(MLP(),device_ids=[local],bucket_cap_mb=25,gradient_as_bucket_view=True)
    opt=torch.optim.SGD(net.parameters(),lr=0.1,foreach=False)
    initial=weights(net)
    resident=mode=='resident'
    workers=int(mode.startswith('loader'))
    compute=torch.cuda.current_stream()
    stream=compute if mode.endswith('same') else torch.cuda.Stream()
    slots=1 if mode.endswith('one') else 2
    buffers=[torch.empty_like(ring[0]) for _ in range(slots)]
    ready=[torch.cuda.Event() for _ in buffers]
    done=[torch.cuda.Event() for _ in buffers]
    if workers:
        loader=torch.utils.data.DataLoader(dataset,batch_size=None,num_workers=1,pin_memory=True,
                                           multiprocessing_context='spawn',prefetch_factor=2,timeout=60)
        iterator=iter(loader)
    dist.barrier()
    torch.cuda.synchronize()
    waits=[]
    times=[]
    step=0
    for window in range(WINDOWS+1):
        sources=[]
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
                idx,host=next(iterator) if workers else (step,cached[step%8])
                wait=(time.perf_counter_ns()-a)/1000
                if idx!=step or not host.is_pinned():
                    raise ValueError("invalid input sequence or pinning")
                sources.append(host)
                slot=step%slots
                data=buffers[slot]
                with torch.cuda.stream(stream):
                    if step>=slots:
                        stream.wait_event(done[slot])
                    data.copy_(host,non_blocking=True)
                    ready[slot].record(stream)
                compute.wait_event(ready[slot])
            if not step and not torch.equal(data,ring[0]):
                raise ValueError("invalid transfer")
            opt.zero_grad(set_to_none=True)
            x,y=data.split(1024,dim=1)
            loss=(net(x)-y.float()).square().mean()
            loss.backward()
            opt.step()
            if not resident:
                done[slot].record(compute)
            if not step:
                first_loss=loss.item()
            if window:
                waits.append(wait)
            step+=1
        torch.cuda.synchronize()
        if window:
            times.append((time.perf_counter_ns()-start)/1000/STEPS)
    if not resident:
        if not torch.equal(data,ring[-1]):
            raise ValueError("last batch mismatch")
        if workers:
            del iterator,loader
    final=weights(net)
    check=final.clone()
    dist.broadcast(check,0)
    if not torch.equal(check,final) or not final.isfinite().all().item():
        raise ValueError("replica mismatch")
    with torch.no_grad():
        x,y=ring[0].split(1024,dim=1)
        last_loss=(net.module(x)-y.float()).square().mean().item()
    return dict(mode=mode,workers=workers,slots=slots if not resident else 0,us=times,wait_us=waits,
                initial=first_loss,final=last_loss,steps=step),final-initial


def run(out,trial):
    local=int(os.environ['LOCAL_RANK'])
    torch.cuda.set_device(local)
    dist.init_process_group('nccl',device_id=torch.device('cuda',local),timeout=timedelta(seconds=90))
    rank=dist.get_rank()
    try:
        if local==0:
            (out/f'sdk-{rank}.txt').write_text(f'{torch.__version__} {torch.version.cuda}\n')
        seed=335 if trial=='A' else 1335
        dataset=Batches(seed+100+rank)
        ring=[dataset[i][1].cuda() for i in range(8)]
        cached=[dataset[i][1].pin_memory() for i in range(8)]
        results={m:sample(m,dataset,ring,cached,local,seed) for m in (MODES if trial=='A' else MODES[::-1])}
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
