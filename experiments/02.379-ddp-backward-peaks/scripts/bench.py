"""Account for input preparation and active allocation inside each training window."""
from datetime import timedelta
import time
import random
import math
from contextlib import nullcontext
import json
import os
from pathlib import Path
from runpy import run_path
import sys

import torch
from torch.utils.checkpoint import checkpoint
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

MLP=run_path(str(Path(__file__).resolve().parents[2]/'02.320-ddp-buckets/scripts/bench.py'))['ResidualMLP']

STEPS=1
REPEATS=5
CASES={'full':('balanced','full','global'),
       'fixed_buffer':('fixed','buffer','global')}
for where in ('head','tail'):
    for n in (4,8,12):
        CASES[f'fixed_{where}{n}']=('fixed','buffer','global')
CASES['fixed_head16']=('fixed','buffer','global')


class Network(MLP):
    selected=()
    trace=None

    def mark(self,name):
        torch.cuda.synchronize()
        self.trace[name]=torch.cuda.max_memory_allocated()
        torch.cuda.reset_peak_memory_stats()

    def watch(self,x,name):
        if self.trace is not None:
            x.register_hook(lambda grad:self.mark(name))
        return x

    def forward(self,x):
        if not self.selected and self.trace is None:
            return super().forward(x)
        def part(x,start,end):
            for i in range(start,end):
                x=x+torch.nn.functional.linear(x,self.layers[i].weight.bfloat16()).relu()*0.125
            return x
        for j in range(0,16,4):
            if j in self.selected:
                x=checkpoint(part,x,j,j+4,use_reentrant=False,preserve_rng_state=False)
            else:
                x=part(x,j,j+4)
            self.watch(x,'cast' if j==12 else 'block'+str(j//4+2))
        return self.watch(x.float(),'loss')


def split(layout,j):
    return {'balanced':[2048,2048],'fixed':[3584,3584],'swap':[3584,512]}[layout][j]


def run(out,trial,number=379,casespec=CASES,boundary=split):
    local=int(os.environ['LOCAL_RANK'])
    torch.cuda.set_device(local)
    dist.init_process_group('nccl',device_id=torch.device('cuda',local),timeout=timedelta(seconds=90))
    rank=dist.get_rank()
    try:
        if local==0:
            (out/f'sdk-{rank}.txt').write_text(f'{torch.__version__} {torch.version.cuda}\n')
        seed=number if trial=='A' else 1000+number
        torch.manual_seed(seed)
        net=DDP(Network(),device_ids=[local],bucket_cap_mb=25,gradient_as_bucket_view=True)
        opt=torch.optim.SGD(net.parameters(),lr=0.1,foreach=False)
        torch.manual_seed(seed+100+rank//2)
        xs=torch.randn(4,2,4096,1024,device='cuda').bfloat16()
        ys=torch.randn(4,2,4096,1024,device='cuda')
        initial=[p.detach().clone() for p in net.parameters()]
        origin=torch.cat([p.flatten() for p in initial])
        def prepare(active):
            net.module.selected=()
            if '_head' in active:
                net.module.selected=range(0,int(active[10:]),4)
            if '_tail' in active:
                net.module.selected=range(16-int(active[10:]),16,4)
            data={}
            layouts={}
            for key,(layout,sync,norm) in [(active,casespec[active])]:
                spans=[]
                for j in range(2):
                    cut=boundary(layout,j)
                    spans.append((0,cut) if rank%2==0 else (cut,4096))
                layouts[key]=spans
                data[key]=[]
                for i in range(4):
                    parts=[(xs[i,j,a:b],ys[i,j,a:b]) for j,(a,b) in enumerate(spans)]
                    count=sum(x.shape[0] for x,_ in parts)
                    if sync in ('full','static'):
                        parts=[(torch.cat([x for x,_ in parts]),torch.cat([y for _,y in parts]))]
                    batch=[]
                    for x,y in parts:
                        denominator={'global':4096,'local':count,'micro':len(parts)*x.shape[0]}[norm]
                        batch.append((x,y,denominator*1024))
                    data[key].append(batch)

            buffers={}
            for key,(layout,method,_) in [(active,casespec[active])]:
                if method=='buffer':
                    n=sum(b-a for a,b in layouts[key])
                    buffers[key]=(xs.new_empty((n,1024)),ys.new_empty((n,1024)))
            return data,layouts,buffers

        def step(key,i,measure=False):
            opt.zero_grad(set_to_none=True)
            net.module.trace={} if measure else None
            parts=data[key][i%4]
            method=casespec[key][1]
            if method in ('cat','buffer'):
                args=[(p[0],p[1]) for p in parts]
                bx,by=buffers.get(key,(None,None))
                x=torch.cat([pair[0] for pair in args],out=bx)
                y=torch.cat([pair[1] for pair in args],out=by)
                parts=[(x,y,4096*1024)]
            for j,(x,y,denominator) in enumerate(parts):
                skip=casespec[key][1]=='last' and j+1<len(parts)
                with net.no_sync() if skip else nullcontext():
                    loss=(net(x)-y).square().sum()/denominator
                    if measure:
                        net.module.mark('forward')
                    loss.backward()
            if measure:
                net.module.mark('block1')
            opt.step()
            if measure:
                net.module.mark('sgd')
                return net.module.trace

        @torch.no_grad()
        def reset():
            for p,v in zip(net.parameters(),initial):
                p.copy_(v)

        @torch.no_grad()
        def verify():
            vec=torch.cat([p.detach().flatten() for p in net.parameters()])
            peer=vec.clone()
            dist.broadcast(peer,src=0)
            if not torch.equal(vec,peer) or not vec.isfinite().all().item():
                raise ValueError('replica mismatch')
            return vec-origin

        data,layouts,buffers=prepare('full')
        for i in range(8):
            step('full',i)
        sizes=[int(v) for v in net._get_ddp_logging_data()['rebuilt_bucket_sizes'].split(',')]
        reset()
        for i in range(STEPS):
            step('full',i)
        ref=verify()
        if not ref.norm().item():
            raise ValueError('empty update')
        rng=random.Random(seed)
        cases=list(casespec)
        if trial=='B':
            cases.reverse()
        with (out/f'rank-{rank:02}.jsonl').open('x') as f:
            for rep in range(REPEATS):
                rng.shuffle(cases)
                for pos,case in enumerate(cases):
                    del data,layouts,buffers
                    opt.zero_grad(set_to_none=True)
                    reset()
                    torch.cuda.synchronize()
                    base=torch.cuda.memory_allocated()
                    data,layouts,buffers=prepare(case)
                    torch.cuda.synchronize()
                    dist.barrier()
                    torch.cuda.synchronize()
                    prepared=torch.cuda.memory_allocated()
                    torch.cuda.reset_peak_memory_stats()
                    start=time.perf_counter_ns()
                    for i in range(STEPS):
                        phases=step(case,i,True)
                    host=time.perf_counter_ns()
                    torch.cuda.synchronize()
                    end=time.perf_counter_ns()
                    peak=max(phases.values())
                    u=verify()
                    rel=((u-ref).norm()/ref.norm()).item()
                    if not math.isfinite(rel):
                        raise ValueError('invalid relative error')
                    del u
                    layout=layouts[case]
                    row=dict(rank=rank,world=dist.get_world_size(),trial=trial,seed=seed,steps=STEPS,
                             rep=rep,pos=pos,spec=casespec[case],case=case,buckets=sizes,rel=rel,layout=layout,
                             base=base,prepared=prepared,peak=peak,phases=phases,host=(host-start)/1000,tail=(end-host)/1000,total=(end-start)/1000)
                    print(json.dumps(row),file=f,flush=True)
        dist.barrier()
    finally:
        dist.destroy_process_group()


if __name__=='__main__':
    run(Path(sys.argv[1]),sys.argv[2])
