"""Compare shared, dynamic gradients against independent gradient feedback."""
from datetime import timedelta
import copy
import json
import os
from pathlib import Path
from runpy import run_path
import sys

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

MLP=run_path(str(Path(__file__).resolve().parents[2]/'02.320-ddp-buckets/scripts/bench.py'))['ResidualMLP']

class FP32MLP(MLP):
    def forward(self,x):
        for layer in self.layers:
            x=x+layer(x).relu()*0.125
        return x


def vector(model,grad=False):
    return torch.cat([(p.grad if grad else p.detach()).flatten() for p in model.parameters()])


def sample(precision,x,y,local,seed):
    torch.manual_seed(seed)
    ctor=MLP if precision=='bf16' else FP32MLP
    x=x if precision=='bf16' else x.float()
    ref=DDP(ctor(),device_ids=[local],bucket_cap_mb=25,gradient_as_bucket_view=True)
    shadow=copy.deepcopy(ref.module)
    live=DDP(copy.deepcopy(shadow),device_ids=[local],bucket_cap_mb=25,gradient_as_bucket_view=True)
    opts=[torch.optim.AdamW(model.parameters(),lr=1e-4,foreach=False,fused=model is not ref)
          for model in (ref,shadow,live)]
    initial=vector(ref)
    for i in range(1,42):
        for opt in opts:
            opt.zero_grad(set_to_none=True)
        for net in (ref,live):
            (net(x)-y).square().mean().backward()
        for p,q in zip(ref.parameters(),shadow.parameters()):
            q.grad=p.grad.clone()
        inspect=i in (1,5,20,41)
        if inspect:
            grad=vector(ref,True)
            if not torch.equal(grad,vector(shadow,True)):
                raise RuntimeError("gradient mismatch")
            delta=((vector(live,True)-grad).norm()/grad.norm()).item()
        for opt in opts:
            opt.step()
        if not inspect:
            continue
        flat=[vector(model) for model in (ref,shadow,live)]
        for v in flat:
            other=v.clone()
            dist.broadcast(other,0)
            if not torch.equal(v,other) or not v.isfinite().all().item():
                raise ValueError("replica mismatch")
        base=flat[0]
        def cast(z):
            return z.bfloat16() if precision=='bf16' else z
        with torch.no_grad():
            losses=[(net(x)-y).square().mean().item() for net in (ref.module,shadow,live.module)]
        row=dict(step=i,precision=precision,grad=delta,losses=losses)
        for mode,w in zip(('shared','live'),flat[1:]):
            row[mode]=((w-base).norm()/(base-initial).norm()).item()
            row[mode+'_diff']=(cast(w)!=cast(base)).sum().item()
        yield row


def run(out,trial):
    local=int(os.environ['LOCAL_RANK'])
    torch.cuda.set_device(local)
    torch.set_float32_matmul_precision('highest')
    dist.init_process_group('nccl',device_id=torch.device('cuda',local),timeout=timedelta(seconds=90))
    rank=dist.get_rank()
    try:
        if local==0:
            (out/f'sdk-{rank}.txt').write_text(f'{torch.__version__} {torch.version.cuda}\n')
        seed=333 if trial=='A' else 1333
        torch.manual_seed(seed+100+rank)
        x=torch.randn(2048,1024,device='cuda').bfloat16()
        y=torch.randn(2048,1024,device='cuda')
        with (out/f'rank-{rank:02}.jsonl').open('x') as f:
            for precision in (('bf16','fp32') if trial=='A' else ('fp32','bf16')):
                for r in sample(precision,x,y,local,seed):
                    r.update(rank=rank,world=dist.get_world_size(),trial=trial,seed=seed,
                             matmul=torch.get_float32_matmul_precision())
                    print(json.dumps(r),file=f,flush=True)
        dist.barrier()
    finally:
        dist.destroy_process_group()


if __name__=='__main__':
    run(Path(sys.argv[1]),sys.argv[2])
