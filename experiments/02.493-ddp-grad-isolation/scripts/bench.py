"""Counter cyclic Python collection with live tensor baselines between samples."""
from contextlib import nullcontext
from datetime import timedelta
from pathlib import Path
from runpy import run_path
import gc
import json
import os
import sys
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

BASE=run_path(str(Path(__file__).resolve().parents[2]/'02.488-ddp-gradient-storage/scripts/bench.py'))
OBJ,Network,parts,policy=(BASE[k] for k in ('OBJ','Network','parts','policy'))
GROUPS=[k+'48'+s for k in 'bqa' for s in 'NZCD']


def run(out,trial,number=493,groups=GROUPS,split=parts):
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

        def sample(g):
            view,clear=policy(g)
            spans=split(g)
            torch.manual_seed(seed)
            net=DDP(Network(),device_ids=[local],bucket_cap_mb=48,gradient_as_bucket_view=view)
            opt=torch.optim.SGD(net.parameters(),lr=.1,foreach=False)
            params=list(net.parameters())
            initial=[p.detach().clone() for p in params]
            marks=[]

            def mark(phase):
                torch.cuda.synchronize()
                allocated=torch.cuda.memory_allocated()
                peak=torch.cuda.max_memory_allocated()
                storage={}
                for p in params:
                    if p.grad is not None:
                        data=p.grad.untyped_storage()
                        storage[data.data_ptr()]=data.nbytes()
                marks.append(dict(phase=phase,allocated=allocated-base,peak=peak-base,
                                  gradients=sum(p.grad is not None for p in params),
                                  sizes=sorted(storage.values(),reverse=True)))
                torch.cuda.reset_peak_memory_stats()

            def update(probe):
                opt.zero_grad(set_to_none=clear)
                if probe:
                    mark('zero')
                for j,(a,b) in enumerate(spans):
                    with nullcontext() if j==len(spans)-1 or g.startswith('a') else net.no_sync():
                        loss=OBJ['objective']('manual',net(x[a:b]),y[a:b])/(4096*1024)
                        if probe:
                            mark('f'+str(j))
                        loss.backward()
                        if probe:
                            mark('b'+str(j))
                opt.step()
                if probe:
                    mark('step')

            for _ in range(8):
                update(False)
            layout=list(map(int,net._get_ddp_logging_data()['rebuilt_bucket_sizes'].split(',')))
            opt.zero_grad(set_to_none=True)
            with torch.no_grad():
                for p,v in zip(params,initial):
                    p.copy_(v)
            torch.cuda.synchronize()
            gc.collect()
            torch.cuda.synchronize()
            base=torch.cuda.memory_allocated()
            for step in range(3):
                torch.cuda.reset_peak_memory_stats()
                update(True)
            with torch.no_grad():
                u=torch.cat([(p-v).flatten() for p,v in zip(params,initial)])
                peer=u.clone()
                dist.broadcast(peer,0)
                if not torch.equal(u,peer) or not torch.isfinite(u).all() or not u.norm().item():
                    raise ValueError('invalid update')
            return u,dict(rank=rank,world=dist.get_world_size(),seed=seed,trial=trial,case=g,spans=spans,
                          view=view,clear=clear,buckets=layout,marks=marks)

        ref=None
        with (out/f'rank-{rank:02}.jsonl').open('x') as f:
            for g in groups:
                gc.collect()
                gc.disable()
                try:
                    u,row=sample(g)
                finally:
                    gc.enable()
                if ref is None:
                    ref=u
                row['full']=((u-ref).norm()/ref.norm()).item()
                if not 0<=row['full']<.01:
                    raise ValueError('update drift')
                print(json.dumps(row),file=f,flush=True)
                del u
        dist.barrier()
    finally:
        dist.destroy_process_group()


if __name__=='__main__':
    run(Path(sys.argv[1]),sys.argv[2])
