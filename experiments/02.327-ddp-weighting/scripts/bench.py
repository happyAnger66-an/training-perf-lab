"""Analytic derivative probe for uneven masked batches, using real DDP."""
from contextlib import nullcontext
from datetime import timedelta
import json
import os
from pathlib import Path
import sys

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP


def run(out,trial):
    local=int(os.environ['LOCAL_RANK'])
    torch.cuda.set_device(local)
    dist.init_process_group('nccl',device_id=torch.device('cuda',local),timeout=timedelta(seconds=90))
    rank=dist.get_rank()
    world=dist.get_world_size()
    try:
        if local==0:
            (out/f'sdk-{rank}.txt').write_text(f'{torch.__version__} {torch.version.cuda}\n')
        net=torch.nn.Linear(1,1,bias=False,device='cuda')
        net.weight.data.zero_()
        model=DDP(net,device_ids=[local])
        groups={'even':(4,4),'micro':(2,6),'rank':(2,2) if rank%2==0 else (6,6),
                'masked':(0,2) if rank%2==0 else (4,8)}
        with (out/f'rank-{rank:02}.jsonl').open('x') as f:
            for case,sizes in groups.items():
                count=torch.tensor([sum(sizes)],device='cuda',dtype=torch.long)
                dist.all_reduce(count)
                total=int(count.item())
                for mode in ['equal','local','global']:
                    model.zero_grad(set_to_none=True)
                    for i,n in enumerate(sizes):
                        x=torch.ones(8,1,device='cuda')
                        y=1+(rank%2)*4+2*i
                        with model.no_sync() if i==0 else nullcontext():
                            sq=(model(x)[:n]-y).square().sum()/2
                            if mode=='equal':
                                loss=sq/(2*max(1,n))
                            elif mode=='local':
                                loss=sq/sum(sizes)
                            else:
                                loss=sq*world/total
                            loss.backward()
                    row=dict(rank=rank,world=world,case=case,sizes=sizes,total=total,
                             mode=mode,grad=net.weight.grad.item(),trial=trial)
                    print(json.dumps(row),file=f,flush=True)
        dist.barrier()
    finally:
        dist.destroy_process_group()


if __name__=='__main__':
    run(Path(sys.argv[1]),sys.argv[2])
