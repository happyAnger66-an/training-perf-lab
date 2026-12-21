"""Change the phase of synthetic delays against ordered worker assignment."""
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




MODES=['clean','uniform','fixed','rotate']
WARM=16
N=128
TOTAL=WARM+N
PAD=16
CONFIGS=[(4,1),(4,2),(5,2)]


class Batches(torch.utils.data.Dataset):
    def __init__(self,seed,modes,rank):
        g=torch.Generator().manual_seed(seed)
        self.bank=torch.randn(8,2048,2048,generator=g).bfloat16().share_memory_()
        self.order=torch.stack([torch.randperm(2048,generator=g) for _ in range(TOTAL+PAD)]).share_memory_()
        self.slots=torch.empty(16,2048,2048,dtype=torch.bfloat16).share_memory_()
        self.modes=modes
        self.rank=rank

    def __len__(self):
        return (TOTAL+PAD)*len(self.modes)

    def __getitem__(self,i):
        index,j=divmod(i,TOTAL+PAD)
        m=self.modes[index]
        delay=0
        if self.rank==0 and j<TOTAL:
            if m=='uniform':
                delay=4
            elif m=='fixed' and j%4==0:
                delay=16
            elif m=='rotate' and j%4==(j//4)%4:
                delay=16
        start=time.perf_counter_ns()
        if delay:
            time.sleep(delay/1000)
        slept=(time.perf_counter_ns()-start)/1000
        value=torch.index_select(self.bank[j%8],0,self.order[j],out=self.slots[j%16])
        return m,j,value,slept,time.perf_counter_ns(),torch.utils.data.get_worker_info().id


def weights(net):
    return torch.cat([p.detach().flatten() for p in net.parameters()])


def sample(mode,depth,iterator,ring,local,seed):
    gc.collect()
    torch.manual_seed(seed)
    net=DDP(MLP(),device_ids=[local],bucket_cap_mb=25,gradient_as_bucket_view=True)
    opt=torch.optim.SGD(net.parameters(),lr=0.1,foreach=False)
    initial=weights(net)
    device=torch.empty_like(ring[0])
    errors=torch.zeros(TOTAL,device='cuda',dtype=torch.bool)
    marks=[torch.cuda.Event(enable_timing=True) for _ in range(N+1)]
    for mark in marks:
        mark.record()
    reads=[]
    for step in range(TOTAL):
        if step==WARM:
            torch.cuda.synchronize()
            dist.barrier()
            torch.cuda.synchronize()
            start=time.perf_counter_ns()
            marks[0].record()
        a=time.perf_counter_ns()
        m,idx,host,slept,ready,wid=next(iterator)
        b=time.perf_counter_ns()
        if m!=mode or idx!=step or not host.is_pinned():
            raise ValueError('wrong input')
        device.copy_(host,non_blocking=True)
        errors[step]=(device!=ring[step]).any()
        opt.zero_grad(set_to_none=True)
        x,y=device.split(1024,dim=1)
        loss=(net(x)-y.float()).square().mean()
        loss.backward()
        opt.step()
        if step==0:
            first_loss=loss.item()
        if step>=WARM:
            marks[step-WARM+1].record()
            reads.append([(b-a)/1000,slept,(b-ready)/1000,wid])
    torch.cuda.synchronize()
    duration=(time.perf_counter_ns()-start)/1000
    ticks=[a.elapsed_time(b)*1000 for a,b in zip(marks,marks[1:])]
    for i in range(PAD):
        m,idx,*_=next(iterator)
        if m!=mode or idx!=TOTAL+i:
            raise ValueError("padding mismatch")
    final=weights(net)
    check=final.clone()
    dist.broadcast(check,0)
    if not torch.equal(check,final) or not final.isfinite().all().item() or errors.any().item():
        raise ValueError("replica or batch mismatch")
    with torch.no_grad():
        x,y=ring[0].split(1024,dim=1)
        last_loss=(net.module(x)-y.float()).square().mean().item()
    return dict(mode=mode,depth=depth,us=duration,ticks=ticks,reads=reads,checked=TOTAL,
                bad=errors.sum().item(),initial=first_loss,final=last_loss),final-initial


def run(out,trial):
    local=int(os.environ['LOCAL_RANK'])
    torch.cuda.set_device(local)
    dist.init_process_group('nccl',device_id=torch.device('cuda',local),timeout=timedelta(seconds=90))
    rank=dist.get_rank()
    try:
        if local==0:
            (out/f'sdk-{rank}.txt').write_text(f'{torch.__version__} {torch.version.cuda}\n')
        seed=351 if trial=='A' else 1351
        modes=MODES if trial=='A' else MODES[::-1]
        dataset=Batches(seed+100+rank,modes,rank)
        bank=dataset.bank.cuda()
        order=dataset.order.cuda()
        ring=[bank[i%8].index_select(0,order[i]) for i in range(TOTAL)]
        results={}
        for config in CONFIGS if trial=='A' else CONFIGS[::-1]:
            workers,depth=config if rank==0 else (2,4)
            loader=torch.utils.data.DataLoader(dataset,batch_size=None,num_workers=workers,pin_memory=True,
                                               multiprocessing_context='spawn',prefetch_factor=depth,timeout=60)
            iterator=iter(loader)
            for m in modes:
                row,u=sample(m,depth,iterator,ring,local,seed)
                row.update(config=config,workers=workers)
                results[config,m]=row,u
            del iterator,loader
        ref=results[CONFIGS[0],'clean'][1]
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
