"""Check clipping on a global row mean and on unscaled DDP gradients."""
from datetime import timedelta
import json
import os
from pathlib import Path
from runpy import run_path
import sys

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

MLP=run_path(str(Path(__file__).resolve().parents[2]/'02.320-ddp-buckets/scripts/bench.py'))['ResidualMLP']

CASES=['pre','post','early','adjusted']
SHAPES=[(1,64),(4,128),(12,257),(16,512)]


def run(out,trial):
    local=int(os.environ['LOCAL_RANK'])
    torch.cuda.set_device(local)
    dist.init_process_group('nccl',device_id=torch.device('cuda',local),timeout=timedelta(seconds=90))
    rank=dist.get_rank()
    try:
        if local==0:
            (out/f'sdk-{rank}.txt').write_text(f'{torch.__version__} {torch.version.cuda}\n')
        seed=373 if trial=='A' else 1373
        torch.manual_seed(seed)
        net=DDP(MLP(),device_ids=[local],bucket_cap_mb=25,gradient_as_bucket_view=True)
        torch.manual_seed(seed+100+rank)
        xs=torch.randn(8,512,1024,device='cuda').bfloat16()
        ys=torch.randn(8,512,1024,device='cuda')

        with (out/f'rank-{rank:02}.jsonl').open('x') as f:
            for i,(active,length) in enumerate(SHAPES):
                n=length if rank<active else 0
                cnt=torch.tensor(n,device='cuda',dtype=torch.int64)
                dist.all_reduce(cnt)
                count=int(cnt.item())
                denom=count*64
                for ratio in (0.5,2.):
                    for case in ['pre']+(CASES[1:] if trial=='A' else CASES[:0:-1]):
                        net.zero_grad(set_to_none=True)
                        loss=(net(xs[i])[:n]-ys[i,:n]).square().sum()
                        (loss/denom if case=='pre' else loss).backward()
                        grads=[p.grad for p in net.parameters()]
                        if case=='post':
                            torch._foreach_mul_(grads,1./denom)
                        if case=='pre':
                            initial=torch.cat([g.flatten() for g in grads]).norm().item()
                            threshold=initial*ratio
                        target=threshold*denom if case=='adjusted' else threshold
                        before=torch.nn.utils.clip_grad_norm_(net.parameters(),target,error_if_nonfinite=True).item()
                        if case in ('early','adjusted'):
                            torch._foreach_mul_(grads,1./denom)
                        v=torch.cat([g.flatten() for g in grads])
                        peer=v.clone()
                        dist.broadcast(peer,src=0)
                        if not torch.equal(v,peer) or not v.isfinite().all().item():
                            raise ValueError('replica mismatch')
                        if case=='pre':
                            ref=v
                        rel=((v-ref).norm()/ref.norm()).item()
                        row=dict(rank=rank,trial=trial,seed=seed,world=dist.get_world_size(),case=case,
                                 i=i,n=n,count=count,ratio=ratio,target=target,initial=initial,
                                 before=before,after=v.norm().item(),rel=rel)
                        print(json.dumps(row),file=f,flush=True)
        dist.barrier()
    finally:
        dist.destroy_process_group()


if __name__=='__main__':
    run(Path(sys.argv[1]),sys.argv[2])
