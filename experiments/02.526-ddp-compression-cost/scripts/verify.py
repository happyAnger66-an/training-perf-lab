"""Separate correctness replay. No timing from these runs enters performance estimates."""
from datetime import timedelta
import json
import os
from pathlib import Path
import sys

import torch
import torch.distributed as dist
from bench import SPEC, train


def difference(ref, candidate):
    diff = candidate-ref
    return dict(changed=diff.count_nonzero().item(), max_abs=diff.abs().max().item(),
                relative_pct=(100*diff.norm()/ref.norm()).item())


def main(folder, t):
    torch.cuda.set_device(int(os.environ['LOCAL_RANK']))
    dist.init_process_group('nccl', timeout=timedelta(seconds=100))
    try:
        rank = dist.get_rank()
        if dist.get_world_size()!=16:
            raise ValueError('expected two nodes with eight ranks each')
        widths, modes, _ = SPEC['order'](t)
        with (folder/f'rank-{rank:02}.jsonl').open('x') as f:
            for width in widths:
                torch.manual_seed(624+rank)
                x = torch.randn(2048,width,device='cuda').bfloat16()
                y = torch.randn(2048,width,device='cuda')
                u = {m:train(m,width,x,y)[1] for m in modes}
                diffs = {key:difference(u[base],u[target]) for key,(base,target) in {
                    'fp32':('native','fp32'), 'compression':('native','dynamic'),
                    'buffer':('dynamic','reuse'), 'post_buffer':('post_dynamic','post_reuse'),
                    'schedule':('dynamic','post_dynamic'), 'schedule_reuse':('reuse','post_reuse')
                }.items()}
                print(json.dumps(dict(trial=t,rank=rank,world=dist.get_world_size(),torch=torch.__version__,
                                      width=width,diffs=diffs),allow_nan=False),file=f,flush=True)
                del u
        dist.barrier()
    finally:
        dist.destroy_process_group()


if __name__=='__main__':
    main(Path(sys.argv[1]),sys.argv[2])
