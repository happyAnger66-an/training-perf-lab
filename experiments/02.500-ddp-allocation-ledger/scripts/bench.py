"""Trace retained allocations and loss temporaries within each microbatch."""
from contextlib import nullcontext
from datetime import timedelta
from pathlib import Path
from runpy import run_path
import json
import os
import sys
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

BASE=run_path(str(Path(__file__).resolve().parents[2]/'02.488-ddp-gradient-storage/scripts/bench.py'))
OBJ,Network=BASE['OBJ'],BASE['Network']


def counters(phase,params):
    torch.cuda.synchronize()
    m=torch.cuda.memory_stats()
    stores={}
    for p in params:
        if p.grad is not None:
            st=p.grad.untyped_storage()
            stores[st.data_ptr()]=st.nbytes()
    row=dict(phase=phase,stores=sorted(stores.values(),reverse=True))
    for k in ('allocated_bytes','requested_bytes','active_bytes','active','allocation','reserved_bytes'):
        for end in ('current','peak'):
            row[k+'_'+end]=m.get(k+'.all.'+end)
    torch.cuda.reset_peak_memory_stats()
    return row


def allocated():
    return torch.cuda.memory_allocated()


class Meter(Network):
    recording=None

    def forward(self,x):
        row=self.recording
        if row is None:
            return super().forward(x)
        row['start']=allocated()
        wbytes=[]
        relu=[]
        add=[]
        for layer in self.layers:
            a=allocated()
            w=layer.weight.bfloat16()
            wbytes.append(allocated()-a)
            linear=torch.nn.functional.linear(x,w)
            del w
            a=allocated()
            act=linear.relu()
            relu.append(allocated()-a)
            del linear
            scale=act*.125
            del act
            a=allocated()
            out=x+scale
            add.append(allocated()-a)
            del scale
            x=out
            del out
        # Only 15 converted weights and 15 residual outputs survive to the loss.
        row.update(weight=sum(wbytes[1:]),relu=sum(relu),residual=sum(add[:-1]))
        row['before_cast']=allocated()
        pred=x.float()
        row['pred']=allocated()-row['before_cast']
        return pred


class Loss(torch.autograd.Function):
    @staticmethod
    def forward(ctx,diff,row):
        ctx.save_for_backward(diff)
        a=allocated()
        tmp=diff.square()
        row['square']=allocated()-a
        row['at_square']=allocated()
        return tmp.sum()

    @staticmethod
    def backward(ctx,g):
        diff,=ctx.saved_tensors
        return diff*(2*g),None


def objective(pred,y,row):
    a=allocated()
    diff=pred-y
    row['diff']=allocated()-a
    row['at_diff']=allocated()
    del pred
    return Loss.apply(diff,row)


CUTS=(1024,1536,2048,2304,2432,2496,2512,2516,2528,2560,2624,2816,3072)
CASES=[(c,s) for c in CUTS for s in 'NZ']


def run(number=500,cases=CASES,repeats=2,steps=3,view=True,init='prime',probe=None):
    out,trial=Path(sys.argv[1]),sys.argv[2]
    local=int(os.environ['LOCAL_RANK'])
    torch.cuda.set_device(local)
    dist.init_process_group('nccl',device_id=torch.device('cuda',local),timeout=timedelta(seconds=90))
    rank=dist.get_rank()
    try:
        if local==0:
            (out/f'sdk-{rank}.txt').write_text(f'{torch.__version__} {torch.version.cuda}\n')
        seed=number+1000*(trial=='B')
        torch.manual_seed(seed+100+rank)
        x=torch.randn(4096,1024,device='cuda').bfloat16()
        y=torch.randn(4096,1024,device='cuda')
        torch.manual_seed(seed)
        net=DDP(Meter(),device_ids=[local],bucket_cap_mb=48,gradient_as_bucket_view=view)
        opt=torch.optim.SGD(net.parameters(),lr=.1,foreach=False)
        params=list(net.parameters())
        initial=[p.detach().clone() for p in params]

        def update(c,s,marks=None):
            def record(name):
                if marks is not None:
                    marks.append(counters(name,params))
            record('start')
            opt.zero_grad(set_to_none=s=='N')
            record('zero')
            spans=[(0,c),(c,4096)] if c<4096 else [(0,c)]
            for j,(a,b) in enumerate(spans):
                with net.no_sync() if j<len(spans)-1 else nullcontext():
                    if marks is None:
                        loss=OBJ['objective']('manual',net(x[a:b]),y[a:b])/(4096*1024)
                    else:
                        rec={}
                        net.module.recording=rec
                        loss=objective(net(x[a:b]),y[a:b],rec)/(4096*1024)
                        net.module.recording=None
                        ledger.append(rec)
                    record('f'+str(j))
                    loss.backward()
                    record('b'+str(j))
            opt.step()
            record('step')

        @torch.no_grad()
        def reset():
            for p,v in zip(params,initial):
                p.copy_(v)

        @torch.no_grad()
        def verify():
            u=torch.cat([(p-v).flatten() for p,v in zip(params,initial)])
            peer=u.clone()
            dist.broadcast(peer,0)
            if not torch.equal(u,peer) or not torch.isfinite(u).all() or not u.norm().item():
                raise ValueError('invalid update')
            return u

        for _ in range(8):
            update(2048,'N')
        layout=list(map(int,net._get_ddp_logging_data()['rebuilt_bucket_sizes'].split(',')))
        reset()
        for _ in range(steps):
            update(4096,'N')
        ref=verify()
        order=list(cases)
        if trial=='B':
            order.reverse()
        with (out/f'rank-{rank:02}.jsonl').open('x') as f:
            for rep in range(repeats):
                for c,s in order:
                    reset()
                    if init=='prime':
                        update(c,s)
                        reset()
                    opt.zero_grad(set_to_none=init=='empty' or s=='N')
                    if probe:
                        probe(rep,c,s)
                    torch.cuda.synchronize()
                    dist.barrier()
                    torch.cuda.synchronize()
                    torch.cuda.reset_peak_memory_stats()
                    ledger=[]
                    marks=[]
                    for _ in range(steps):
                        update(c,s,marks)
                    u=verify()
                    rel=((u-ref).norm()/ref.norm()).item()
                    del u
                    if not 0<=rel<.01:
                        raise ValueError('update drift')
                    row=dict(rank=rank,world=16,seed=seed,trial=trial,rep=rep,cut=c,policy=s,
                             view=view,init=init,steps=steps,buckets=layout,full=rel,marks=marks,ledger=ledger)
                    print(json.dumps(row),file=f,flush=True)
                order.reverse()
        dist.barrier()
    finally:
        dist.destroy_process_group()


if __name__=='__main__':
    run()
