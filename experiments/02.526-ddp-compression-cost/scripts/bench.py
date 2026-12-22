"""Three-bucket replay and real DDP with immediate vs post-backward reductions."""
from datetime import timedelta
import json
import os
from pathlib import Path
from runpy import run_path
import sys
import time

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

HERE = Path(__file__).resolve().parent
OLD = run_path(str(HERE.parents[1]/'02.324-ddp-compression/scripts/bench.py'))
SPEC = run_path(str(HERE/'spec.py'))
BF = torch.bfloat16


def measure(fn, count):
    samples = []
    for _ in range(7):
        dist.barrier()
        torch.cuda.synchronize()
        start = time.perf_counter_ns()
        for _ in range(count):
            fn()
        torch.cuda.synchronize()
        samples.append((time.perf_counter_ns()-start)/(1000*count))
    return samples


class Bucket:
    def __init__(self, i, x):
        self.i, self.x = i, x

    def buffer(self):
        return self.x

    def index(self):
        return self.i


def reduce_one(state, bucket):
    if not state['reuse']:
        return OLD['hook'](state['dtype'], bucket)
    # Each rebuilt bucket owns a separate buffer. A shape change after step 0
    # must not alias the original flat bucket. The callback reads wire last.
    dest = bucket.buffer()
    key = (bucket.index(), dest.numel())
    cache = state['cache']
    if key not in cache:
        cache[key] = (torch.empty_like(dest, dtype=BF), torch.cuda.Event())
    else:
        cache[key][1].wait()
    wire, done = cache[key]
    wire.copy_(dest).div_(dist.get_world_size())
    job = dist.all_reduce(wire, async_op=True).get_future()

    def finish(f):
        dest.copy_(f.value()[0])
        done.record()
        return dest

    return job.then(finish)


def hook(state, bucket):
    if state['post']:
        x = bucket.buffer()
        state['pending'].append(Bucket(bucket.index(), x))
        placeholder = torch.futures.Future()
        placeholder.set_result(x)
        return placeholder
    return reduce_one(state, bucket)


def policy(mode):
    return dict(reuse='reuse' in mode, dtype=torch.float32 if mode=='fp32' else BF,
                post=mode.startswith('post_'), cache={}, pending=[])


def train(mode, width, x, y):
    torch.manual_seed(524)
    class Model(OLD['MLP']):
        def __init__(self):
            torch.nn.Module.__init__(self)
            self.layers = torch.nn.ModuleList(
                torch.nn.Linear(width,width,bias=False,device='cuda') for _ in range(16))

    model = DDP(Model(), device_ids=[x.device.index], gradient_as_bucket_view=True,
                bucket_cap_mb={512:7, 1024:25, 2048:100}[width])
    state = policy(mode)
    if mode != 'native':
        model.register_comm_hook(state, hook)
    opt = torch.optim.SGD(model.parameters(), lr=0.1, foreach=False)
    initial = OLD['weights'](model)

    def step():
        opt.zero_grad(set_to_none=True)
        loss = (model(x)-y).square().mean()
        loss.backward()
        if state['post']:
            jobs = [reduce_one(state, b) for b in state['pending']]
            for job in jobs:
                job.wait()
            state['pending'].clear()
        opt.step()
        return loss.detach()

    step()
    torch.cuda.synchronize()
    state["cache"].clear()  # The initial flat bucket is retired after rebuild.
    for _ in range(5):
        step()
    times = measure(step, 5)
    sizes = [int(n) for n in model._get_ddp_logging_data()['rebuilt_bucket_sizes'].split(',')]
    if sizes != SPEC['sizes'](width):
        raise ValueError(f'unexpected buckets {sizes}')
    final = OLD['weights'](model)
    ref = final.clone()
    dist.broadcast(ref, 0)
    if not torch.equal(final, ref) or not torch.isfinite(final).all().item():
        raise ValueError('invalid replicas')
    return times, final-initial, sum(w.nbytes for w, _ in state['cache'].values())


def isolated(width, trial):
    xs = [torch.zeros(n//4, device='cuda') for n in SPEC['sizes'](width)]
    ys = [torch.zeros_like(x, dtype=BF) for x in xs]
    buckets = [Bucket(i,x) for i,x in enumerate(xs)]
    states = {m:policy(m) for m in ('fp32','dynamic','reuse')}

    def run(name):
        if name == 'cast_new':
            return [x.to(BF) for x in xs]
        if name == 'cast_reuse':
            return [y.copy_(x) for x,y in zip(xs,ys)]
        if name == 'divide':
            return [y.div_(16) for y in ys]
        if name == 'writeback':
            return [x.copy_(y) for x,y in zip(xs,ys)]
        if name.startswith('sum'):
            jobs = [dist.all_reduce(x, async_op=True) for x in (xs if name=='sum32' else ys)]
        else:
            jobs = [reduce_one(states[name], b) for b in buckets]
        for job in jobs:
            job.wait()

    times = {}
    for name in SPEC['order'](trial)[2]:
        for buf in xs:
            buf.fill_(dist.get_rank()+1)
        for buf in ys:
            buf.fill_(16)
        if name=='sum16':
            for buf in ys:
                buf.fill_(dist.get_rank()+1)
        result = run(name)
        if name.startswith('cast'):
            check, expected = result, dist.get_rank()+1
        elif name == 'divide':
            check, expected = ys, 1
        elif name == 'writeback':
            check, expected = xs, 16
        elif name.startswith('sum'):
            check, expected = (xs if name=='sum32' else ys), 136
        else:
            check, expected = xs, 8.5
        if not all((z==expected).all().item() for z in check):
            raise ValueError('nonzero check failed for '+name)
        del result, check
        for z in xs+ys:
            z.zero_()
        for _ in range(5):
            run(name)
        times[name] = measure(lambda: run(name), 10)
    return times


def main(folder, trial):
    local = int(os.environ['LOCAL_RANK'])
    torch.cuda.set_device(local)
    dist.init_process_group('nccl', timeout=timedelta(seconds=100))
    try:
        rank = dist.get_rank()
        assert dist.get_world_size()==16 and torch.cuda.get_device_capability()==(9,0)
        widths, modes, _ = SPEC['order'](trial)
        with (folder/f'rank-{rank:02}.jsonl').open('x') as f:
            for width in widths:
                torch.manual_seed(624+rank)
                x = torch.randn(2048,width,device='cuda').bfloat16()
                y = torch.randn(2048,width,device='cuda')
                results = {m:train(m,width,x,y) for m in modes}
                base, dynamic = results['native'][1], results['dynamic'][1]
                errors = {m:float(100*(u-base).norm()/base.norm()) for m,(_,u,_) in results.items()}
                equal = {m:torch.equal(dynamic,results[m][1]) for m in modes if m not in ('native','fp32')}
                row = dict(trial=trial, rank=rank, world=dist.get_world_size(), width=width,
                           torch=torch.__version__, buckets=SPEC['sizes'](width),
                           step={m:t for m,(t,_,_) in results.items()}, update_pct=errors,
                           cache_bytes={m:v for m,(_,_,v) in results.items()}, equal=equal,
                           micro=isolated(width,trial))
                print(json.dumps(row,allow_nan=False),file=f,flush=True)
                del results, dynamic, base
        dist.barrier()
    finally:
        dist.destroy_process_group()


if __name__=='__main__':
    main(Path(sys.argv[1]),sys.argv[2])
