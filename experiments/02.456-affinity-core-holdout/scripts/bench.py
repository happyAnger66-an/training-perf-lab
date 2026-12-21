"""Measure placement of CPU input, pinned output and host copy thread separately."""
from datetime import timedelta
from itertools import product
import json
import os
from pathlib import Path
import random
import sys
import time
import torch
import torch.distributed as dist

clock=time.perf_counter_ns
M=2**20


def topology(local):
    allowed=os.sched_getaffinity(0)
    nodes=sorted(Path('/sys/devices/system/node').glob('node[0-9]*'))
    if len(nodes)==2 and allowed==set(range(256)):
        group=int(local<4)
        cpus=[64*(group^side)+35+local*3 for side in [0,1]]
    elif len(nodes)==1 and allowed==set(range(162)):
        group=int(local>=4)
        cpus=[80*(group^side)+35+local*3 for side in [0,1]]
    else:
        raise RuntimeError('unknown CPU topology')
    assert set(cpus)<=allowed
    return allowed,cpus,len(nodes)


def bind(cpu):
    os.sched_setaffinity(0,{cpu})
    assert os.sched_getaffinity(0)=={cpu}


def run(out,trial,size=64,number=456):
    local=int(os.environ['LOCAL_RANK'])
    allowed,cpus,nodes=topology(local)
    torch.cuda.set_device(local)
    dist.init_process_group('nccl',device_id=torch.device('cuda',local),timeout=timedelta(seconds=90))
    rank=dist.get_rank()
    try:
        if not local:
            (out/f'sdk-{rank}.txt').write_text(f'{torch.__version__} {torch.version.cuda}\n')
        device=torch.empty(size*M,dtype=torch.uint8,device='cuda')
        src,dst={},{}
        for b in ([0,1] if trial=='A' else [1,0]):
            bind(cpus[b])
            src[b]=torch.full((size*M,),10+b,dtype=torch.uint8)
            dst[b]=torch.empty(size*M,dtype=torch.uint8,pin_memory=True).zero_()
        assert torch.get_num_threads()==1
        order=list(product([0,1],repeat=3))
        rng=random.Random(number+1000*(trial=='B'))
        with (out/f'rank-{rank:02}.jsonl').open('x') as f:
            for rep in range(-1,9):
                rng.shuffle(order)
                for pos,(a,b,c) in enumerate(order):
                    bind(cpus[c])
                    x=src[a]
                    y=dst[b]
                    tag=1+(rep+1)*8+pos
                    x[0]=tag
                    dist.barrier()
                    torch.cuda.synchronize()
                    t0=clock()
                    y.copy_(x)
                    t1=clock()
                    device.copy_(y,non_blocking=True)
                    torch.cuda.synchronize()
                    t2=clock()
                    if device[0].item()!=tag or not (device[1:]==10+a).all().item():
                        raise ValueError('data mismatch')
                    if os.sched_getaffinity(0)!={cpus[c]}:
                        raise RuntimeError('migration outside placement')
                    if rep>=0:
                        print(json.dumps(dict(rank=rank,world=dist.get_world_size(),trial=trial,rep=rep,
                                              pos=pos,src=a,pin=b,cpu=c,nodes=nodes,cpus=cpus,mib=size,
                                              stage=t1-t0,dma=t2-t1,total=t2-t0,checked=True)),file=f,flush=True)
        dist.barrier()
    finally:
        os.sched_setaffinity(0,allowed)
        dist.destroy_process_group()


if __name__=='__main__':
    run(Path(sys.argv[1]),sys.argv[2])
