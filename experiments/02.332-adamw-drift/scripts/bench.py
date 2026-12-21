"""Separate optimizer implementation drift from sharding and rerun drift."""
from datetime import timedelta
import gc
import json
import os
from pathlib import Path
from runpy import run_path
import sys
import time

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

MLP=run_path(str(Path(__file__).resolve().parents[2]/'02.320-ddp-buckets/scripts/bench.py'))['ResidualMLP']
MODES=['full','gather','foreach','foreach_shard','fused','fused_shard','repeat']


def nbytes(tensors):
    return sum(t.numel()*t.element_size() for t in tensors)


def vector(params):
    return torch.cat([p.detach().flatten() for p in params])


@torch.no_grad()
def publish(mode,params,local):
    if mode=='gather':
        src=vector(local)
        dest=torch.empty(src.numel()*dist.get_world_size(),device=src.device,dtype=src.dtype)
        dist.all_gather_into_tensor(dest,src)
        for p,q in zip(params,dest.chunk(len(params))):
            p.copy_(q.view_as(p))


def sample(mode,x,y,local,seed):
    gc.collect()
    torch.manual_seed(seed)
    model=DDP(MLP(),device_ids=[local],bucket_cap_mb=25,gradient_as_bucket_view=True)
    params=list(model.parameters())
    per=16//dist.get_world_size()
    offset=dist.get_rank()*per
    shard=mode=='gather' or mode.endswith('_shard')
    owned=params[offset:offset+per] if shard else params
    opt=torch.optim.AdamW(owned,lr=1e-4,foreach=mode.startswith('foreach'),fused=mode.startswith('fused'))
    initial=vector(params)

    def step(events=None):
        if events:
            events[0].record()
        model.zero_grad(set_to_none=True)
        loss=(model(x)-y).square().mean()
        loss.backward()
        if events:
            events[1].record()
        opt.step()
        if events:
            events[2].record()
        if shard:
            publish('gather',params,owned)
        if events:
            events[3].record()
        return loss.detach()

    snapshots={}
    for i in range(1,42):
        step()
        if i in (1,5,20,41):
            weights=vector(params)
            check=weights.clone()
            dist.broadcast(check,0)
            if not torch.equal(weights,check) or not weights.isfinite().all().item():
                raise ValueError('replica mismatch')
            with torch.no_grad():
                loss=(model.module(x)-y).square().mean().item()
            # Replicas were checked. Keep the comparison snapshots on rank 0 only.
            snapshots[i]=(loss,weights if local_rank_zero() else None)
    return snapshots,initial if mode=='full' else None


def local_rank_zero():
    return dist.get_rank()==0


def run(out,trial):
    local=int(os.environ['LOCAL_RANK'])
    torch.cuda.set_device(local)
    dist.init_process_group('nccl',device_id=torch.device('cuda',local),timeout=timedelta(seconds=90))
    rank=dist.get_rank()
    try:
        if local==0:
            (out/f'sdk-{rank}.txt').write_text(f'{torch.__version__} {torch.version.cuda}\n')
        seed=332 if trial=='A' else 1332
        torch.manual_seed(seed+100+rank)
        x=torch.randn(2048,1024,device='cuda').bfloat16()
        y=torch.randn(2048,1024,device='cuda')
        results={m:sample(m,x,y,local,seed) for m in (MODES if trial=='A' else MODES[::-1])}
        init=results['full'][1]
        with (out/f'rank-{rank:02}.jsonl').open('x') as f:
            for m,(states,_) in results.items():
                other=m.split('_')[0] if m.endswith('_shard') else 'full'
                for i,(loss,w) in states.items():
                    row=dict(rank=rank,world=dist.get_world_size(),trial=trial,seed=seed,
                             mode=m,step=i,loss=loss,reference=other)
                    if rank==0:
                        for key,baseline in [('loop','full'),('matched',other)]:
                            v=results[baseline][0][i][1]
                            row[key]=((w-v).norm()/(v-init).norm()).item()
                            row[key+'_diff']=(w.bfloat16()!=v.bfloat16()).sum().item()
                    print(json.dumps(row),file=f,flush=True)
        dist.barrier()
    finally:
        dist.destroy_process_group()


if __name__=='__main__':
    run(Path(sys.argv[1]),sys.argv[2])
