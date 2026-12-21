"""One long-lived DDP model. Record synchronized allocator counters, never addresses."""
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
CASES=[(2048,s) for s in 'NZ']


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


def run(number=496,cases=CASES,repeats=3,steps=3,view=True,init='empty',probe=None):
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
        net=DDP(Network(),device_ids=[local],bucket_cap_mb=48,gradient_as_bucket_view=view)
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
                    loss=OBJ['objective']('manual',net(x[a:b]),y[a:b])/(4096*1024)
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
                    marks=[]
                    for _ in range(steps):
                        update(c,s,marks)
                    u=verify()
                    rel=((u-ref).norm()/ref.norm()).item()
                    del u
                    if not 0<=rel<.01:
                        raise ValueError('update drift')
                    row=dict(rank=rank,world=16,seed=seed,trial=trial,rep=rep,cut=c,policy=s,
                             view=view,init=init,steps=steps,buckets=layout,full=rel,marks=marks)
                    print(json.dumps(row),file=f,flush=True)
                order.reverse()
        dist.barrier()
    finally:
        dist.destroy_process_group()


if __name__=='__main__':
    run()
