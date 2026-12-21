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

STEPS=12
REPEATS=7
CASES={'full':('balanced','full','global'),'fixed_last':('fixed','last','global')}
for case in ('head12_square','head8_square','head8_mse','head8_manual','single8_manual',
             'head12_manual','single8_square','none_manual'):
    CASES['fixed_'+case]=('fixed','buffer','global')


objective=run_path(str(Path(__file__).resolve().parents[2]/'02.382-ddp-loss-lifetime/scripts/bench.py'))['objective']


class Network(MLP):
    selected=()

    def forward(self,x):
        if not self.selected:
            return super().forward(x)
        def part(x,start,end):
            for i in range(start,end):
                x=x+torch.nn.functional.linear(x,self.layers[i].weight.bfloat16()).relu()*0.125
            return x
        if self.selected=='single':
            x=checkpoint(part,x,0,8,use_reentrant=False,preserve_rng_state=False)
            return part(x,8,16).float()
        for j in range(0,16,4):
            if j in self.selected:
                x=checkpoint(part,x,j,j+4,use_reentrant=False,preserve_rng_state=False)
            else:
                x=part(x,j,j+4)
        return x.float()


def split(layout,j):
    return {'balanced':[2048,2048],'fixed':[3584,3584],'swap':[3584,512]}[layout][j]


def run(out,trial,number=387,casespec=CASES,boundary=split):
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
                net.module.selected=range(0,int(active.split('_')[1][4:]),4)
            if '_single' in active:
                net.module.selected='single'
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

        def step(key,i):
            opt.zero_grad(set_to_none=True)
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
                    if key.endswith(('_manual','_mse')):
                        loss=objective(key.split('_')[-1],net(x),y)/denominator
                    else:
                        loss=(net(x)-y).square().sum()/denominator
                    loss.backward()
            opt.step()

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
                        step(case,i)
                    host=time.perf_counter_ns()
                    torch.cuda.synchronize()
                    end=time.perf_counter_ns()
                    peak=torch.cuda.max_memory_allocated()
                    u=verify()
                    rel=((u-ref).norm()/ref.norm()).item()
                    if not math.isfinite(rel):
                        raise ValueError('invalid relative error')
                    del u
                    layout=layouts[case]
                    row=dict(rank=rank,world=dist.get_world_size(),trial=trial,seed=seed,steps=STEPS,
                             rep=rep,pos=pos,spec=casespec[case],case=case,buckets=sizes,rel=rel,layout=layout,
                             base=base,prepared=prepared,peak=peak,host=(host-start)/1000,tail=(end-host)/1000,total=(end-start)/1000)
                    print(json.dumps(row),file=f,flush=True)
        dist.barrier()
    finally:
        dist.destroy_process_group()


if __name__=='__main__':
    run(Path(sys.argv[1]),sys.argv[2])
