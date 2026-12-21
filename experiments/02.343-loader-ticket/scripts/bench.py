"""Compare fresh storage to writes into a bounded shared-memory ring."""
from datetime import timedelta
import time
import gc
import resource
import json
import os
from pathlib import Path
from runpy import run_path
import sys

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

MLP=run_path(str(Path(__file__).resolve().parents[2]/'02.320-ddp-buckets/scripts/bench.py'))['ResidualMLP']



MODES=['resident','shared','ticket','main']
STEPS=16
WARM=8
WINDOWS=7
TOTAL=STEPS*WINDOWS+WARM
PAD=8


class Batches(torch.utils.data.Dataset):
    def __init__(self,seed,modes):
        g=torch.Generator().manual_seed(seed)
        self.bank=torch.randn(8,2048,2048,generator=g).bfloat16().share_memory_()
        self.order=torch.stack([torch.randperm(2048,generator=g) for _ in range(TOTAL+PAD)]).share_memory_()
        self.slots=torch.empty_like(self.bank).share_memory_()
        self.modes=[m for m in modes if m not in ('resident','main')]

    def __len__(self):
        return PAD+(TOTAL+PAD)*len(self.modes)+PAD

    def batch(self,i):
        return self.bank[i%8].index_select(0,self.order[i])

    def __getitem__(self,i):
        if i<PAD or i>=len(self)-PAD:
            return 'pad',i,0
        index,j=divmod(i-PAD,TOTAL+PAD)
        m=self.modes[index]
        value=torch.index_select(self.bank[j%8],0,self.order[j],out=self.slots[j%8])
        return m,j,value if m=='shared' else j%8


def weights(net):
    return torch.cat([p.detach().flatten() for p in net.parameters()])


def throttle():
    for path in ('/sys/fs/cgroup/cpu.stat','/sys/fs/cgroup/cpu/cpu.stat'):
        if Path(path).is_file():
            for line in Path(path).read_text().splitlines():
                name,value=line.split()[:2]
                if name=='nr_throttled':
                    return int(value)
    return None


def sample(mode,iterator,ring,local,seed,dataset):
    gc.collect()
    torch.manual_seed(seed)
    net=DDP(MLP(),device_ids=[local],bucket_cap_mb=25,gradient_as_bucket_view=True)
    opt=torch.optim.SGD(net.parameters(),lr=0.1,foreach=False)
    initial=weights(net)
    buffers=[torch.empty_like(ring[0]) for _ in range(2)]
    compute=torch.cuda.current_stream()
    upload=compute
    ready=[torch.cuda.Event() for _ in buffers]
    done=[torch.cuda.Event() for _ in buffers]
    errors=torch.zeros(TOTAL,device='cuda',dtype=torch.bool)
    active=mode!='resident'
    stages=[]
    times=[]
    switches=[]
    step=0
    size=0
    for window in range(WINDOWS+1):
        dist.barrier()
        torch.cuda.synchronize()
        if window==1:
            start_count=throttle()
            threads=len(os.listdir('/proc/self/task'))
        if window:
            before=resource.getrusage(resource.RUSAGE_THREAD)
            start=time.perf_counter_ns()
        for _ in range(STEPS if window else WARM):
            a=time.perf_counter_ns()
            if active:
                if mode=='main':
                    host=dataset.batch(step).pin_memory()
                    m,idx=mode,step
                else:
                    m,idx,host=next(iterator)
                if mode=='ticket':
                    if host!=idx%8:
                        raise ValueError("invalid slot")
                    host=dataset.slots[host].pin_memory()
                if idx!=step or m!=mode:
                    raise ValueError("out of order")
                if not host.is_pinned():
                    raise ValueError('not pinned')
                size=host.numel()*host.element_size()
                slot=step%2
                device=buffers[slot]
                with torch.cuda.stream(upload):
                    if step>=2:
                        upload.wait_event(done[slot])
                    device.copy_(host,non_blocking=True)
                    ready[slot].record(upload)
                compute.wait_event(ready[slot])
            b=time.perf_counter_ns()
            c=time.thread_time_ns()
            opt.zero_grad(set_to_none=True)
            batch=device if active else ring[step]
            errors[step]=(batch!=ring[step]).any()
            x,y=batch.split(1024,dim=1)
            loss=(net(x)-y.float()).square().mean()
            loss.backward()
            opt.step()
            if active:
                done[slot].record(compute)
            cpu=time.thread_time_ns()-c
            wall=time.perf_counter_ns()-b
            if not step:
                first_loss=loss.item()
            if window:
                stages.append([(b-a)/1000,wall/1000,cpu/1000])
            step+=1
        torch.cuda.synchronize()
        if window:
            times.append((time.perf_counter_ns()-start)/1000/STEPS)
            after=resource.getrusage(resource.RUSAGE_THREAD)
            switches.append([after.ru_nvcsw-before.ru_nvcsw,after.ru_nivcsw-before.ru_nivcsw])
    end_count=throttle()
    if errors.any().item():
        raise ValueError('batch validation failed')
    if active:
        if not torch.equal(device,ring[-1]):
            raise ValueError('last input mismatch')
        for i in range(PAD if mode!='main' else 0):
            m,idx,_=next(iterator)
            if idx!=TOTAL+i or m!=mode:
                raise ValueError("invalid padding")
    final=weights(net)
    check=final.clone()
    dist.broadcast(check,0)
    if not torch.equal(check,final) or not final.isfinite().all().item():
        raise ValueError("replica mismatch")
    with torch.no_grad():
        x,y=ring[0].split(1024,dim=1)
        last_loss=(net.module(x)-y.float()).square().mean().item()
    return dict(mode=mode,us=times,stages=stages,bytes=size,checked=errors.numel(),bad=errors.sum().item(),switches=switches,threads=threads,
                throttled=None if start_count is None else end_count-start_count,
                initial=first_loss,final=last_loss,steps=step),final-initial


def run(out,trial):
    local=int(os.environ['LOCAL_RANK'])
    torch.cuda.set_device(local)
    dist.init_process_group('nccl',device_id=torch.device('cuda',local),timeout=timedelta(seconds=90))
    rank=dist.get_rank()
    try:
        if local==0:
            (out/f'sdk-{rank}.txt').write_text(f'{torch.__version__} {torch.version.cuda}\n')
        seed=343 if trial=='A' else 1343
        modes=MODES if trial=='A' else MODES[::-1]
        dataset=Batches(seed+100+rank,modes)
        bank=dataset.bank.cuda()
        order=dataset.order.cuda()
        ring=[bank[i%8].index_select(0,order[i]) for i in range(TOTAL)]
        if torch.unique(dataset.order[:TOTAL],dim=0).size(0)!=TOTAL:
            raise RuntimeError('expected distinct permutations')
        results={}
        if trial=='B':
            results['main']=sample('main',None,ring,local,seed,dataset)
        if trial=='A':
            results['resident']=sample('resident',None,ring,local,seed,dataset)
        loader=torch.utils.data.DataLoader(dataset,batch_size=None,num_workers=2,pin_memory=True,
                                           multiprocessing_context='spawn',prefetch_factor=2,timeout=60)
        iterator=iter(loader)
        for _ in range(PAD):
            next(iterator)
        for m in modes:
            if m not in ('resident','main'):
                results[m]=sample(m,iterator,ring,local,seed,dataset)
        del iterator,loader
        if trial=='A':
            results['main']=sample('main',None,ring,local,seed,dataset)
        if trial=='B':
            results['resident']=sample('resident',None,ring,local,seed,dataset)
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
