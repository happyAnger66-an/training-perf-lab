"""Track CPU preparation, producer submission and tail for genuine DDP windows."""
from datetime import timedelta
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from runpy import run_path
import json
import math
import os
import random
import sys
import time

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

LIB=run_path(str(Path(__file__).resolve().parents[2]/'02.420-ddp-loader-thread-replay/scripts/bench.py'))
OBJ,Network,layout,plan,prepare=(LIB[k] for k in ('OBJ','Network','layout','plan','prepare'))
R=run_path(str(Path(__file__).resolve().parents[2]/'02.422-ddp-pinned-ring/scripts/bench.py'))
clock=time.perf_counter_ns
C=run_path(str(Path(__file__).resolve().parents[2]/'02.427-ddp-pin-credit/scripts/bench.py'))
counter=R['LIB']['counter']
PREV=run_path(str(Path(__file__).resolve().parents[2]/'02.455-ddp-source-affinity/scripts/bench.py'))
layout=PREV['LIB']['LIB']['layout']
SETUP=PREV['LIB']['setup']
POLICY={'x':('early',False),'t':('early',True)}
MODES=['loader','pin','keep1']+[m+code for m in POLICY for code in ('000','001','100','101')]
CASES={'fixed_'+m:('fixed',m) for m in MODES}
KEYS=('ready','open','start','forward','backward','end')


class Source(PREV['Source']):
    def __init__(self,shards,mode,state):
        self.journal=state['journal']
        super().__init__(shards,mode,state)

    def refill(self,i,shard):
        if self.journal is None:
            return super().refill(i,shard)
        t=clock()
        result=super().refill(i,shard)
        self.journal.append((t,clock()))
        return result


class Fetch(R['LIB']['Timed']):
    def __init__(self,src):
        super().__init__(src)
        self.bounds=[]

    def __next__(self):
        t=clock()
        value=super().__next__()
        self.bounds.append((t,clock()))
        return value


def execute(case,schedule,xs,ys,consumer,stream,host,state,profile=False):
    _,mode=case.split('_')
    phase,track=state['policy'].get(mode[0],('early',False))
    track=track and profile
    if mode[0] in state['policy']:
        mode='x'+mode[1:]
    else:
        phase,track='early',False
    state['journal']=[] if track else None
    base=host[0] if mode=='loader' else host[1]
    shards=[tuple(z[i%4,:s[3]] if s[0]==0 else z[i%4,s[3]:] for z in base)
            for i,s in enumerate(schedule)]
    src=state['source'](shards,mode,state)
    timed=Fetch(src) if track else R['LIB']['Timed'](src)
    if track:
        state['zero'].record()
    pipe=LIB['Exchange'](xs,ys,2,True,stream,timed,0,'reuse')
    submit=[]
    def issue(i):
        t=clock()
        pipe.issue(i,schedule[i])
        with torch.cuda.stream(pipe.stream):
            if track:
                state['events2']['ready'][i].record()
            src.issued(i)
        submit.append(clock()-t-timed.wait[-1])
    issue(0)
    for i,spec in enumerate(schedule):
        data=pipe.consume(i)
        def mark(k):
            if track:
                state['events2'][k][i].record()
        def kick(where):
            if phase==where and i+1<len(schedule):
                issue(i+1)
        mark('open')
        kick('early')
        mark('start')
        if profile:
            consumer(i,spec,data,mark,kick)
        else:
            consumer(i,spec,data)
            kick('forward')
            kick('backward')
        mark('end')
        pipe.release(i)
        kick('late')
    result=src.finish()
    torch.cuda.current_stream().wait_stream(pipe.stream)
    if track:
        result.update(refill=state['journal'],bounds=timed.bounds)
    return dict(result,fetch=timed.wait,submit=submit,phase=phase,tracked=track)


def run(out,trial,number=458,cases=CASES,steps=12,repeats=7,cross=True,layout=layout,
        width=1024,model=Network,prepare_fn=prepare,source=Source,setup=SETUP,policy=POLICY):
    local=int(os.environ['LOCAL_RANK'])
    torch.cuda.set_device(local)
    dist.init_process_group('nccl',device_id=torch.device('cuda',local),timeout=timedelta(seconds=90))
    rank=dist.get_rank()
    try:
        if local==0:
            (out/f'sdk-{rank}.txt').write_text(f'{torch.__version__} {torch.version.cuda}\n')
        seed=number if trial=='A' else 1000+number
        torch.manual_seed(seed)
        net=DDP(model(),device_ids=[local],bucket_cap_mb=25,gradient_as_bucket_view=True)
        opt=torch.optim.SGD(net.parameters(),lr=.1,foreach=False)
        torch.manual_seed(seed+100+(rank%8 if cross else rank//2))
        xs=torch.randn(4,8192,width,device='cuda').bfloat16()
        ys=torch.randn(4,8192,width,device='cuda')
        initial=[p.detach().clone() for p in net.parameters()]
        origin=torch.cat([p.flatten() for p in initial])

        def step(i,spec,data=None,mark=None,kick=None):
            opt.zero_grad(set_to_none=True)
            a,b,k=spec[:3]
            net.module.selected=tuple(range(0,k,4))
            x,y=prepare_fn(xs,ys,i,spec) if data is None else data
            loss=OBJ['objective']('manual',net(x),y)/(4096*width)
            if mark:
                mark('forward')
                kick('forward')
            loss.backward()
            if mark:
                mark('backward')
                kick('backward')
            opt.step()

        @torch.no_grad()
        def reset():
            opt.zero_grad(set_to_none=True)
            for p,v in zip(net.parameters(),initial):
                p.copy_(v)

        @torch.no_grad()
        def verify():
            vec=torch.cat([p.detach().flatten() for p in net.parameters()])
            peer=vec.clone()
            dist.broadcast(peer,src=0)
            if not torch.equal(vec,peer) or not vec.isfinite().all().item():
                raise ValueError('replica mismatch')
            return vec-origin

        refplan=plan(([],[4096],'oracle'),rank,0,cross)
        for i in range(8):
            step(i,refplan)
        sizes=[int(v) for v in net._get_ddp_logging_data()['rebuilt_bucket_sizes'].split(',')]
        reset()
        for i in range(steps):
            step(i,refplan)
        ref=verify()
        if not ref.norm().item():
            raise ValueError('empty update')
        # Exercise channels and verify sample order before the measured windows.
        cpu=tuple(t.cpu() for t in (xs,ys))
        host=(tuple(t.pin_memory() for t in cpu),cpu)
        assert all(t.is_pinned() for t in host[0]) and not any(t.is_pinned() for t in cpu)
        stream=torch.cuda.Stream()
        state=dict(pool=ThreadPoolExecutor(max_workers=1),device=local,source=source,policy=policy)
        state['zero']=torch.cuda.Event(enable_timing=True)
        state['events2']={k:[torch.cuda.Event(enable_timing=True) for _ in range(steps)] for k in KEYS}
        state['zero'].record()
        for events in state['events2'].values():
            for e in events:
                e.record()
        if setup:
            setup(state,rank,steps)
        def check(i,spec,data):
            x,y=data
            a,b=spec[:2]
            if not torch.equal(x,xs[i%4,a:b]) or not torch.equal(y,ys[i%4,a:b]):
                raise ValueError('redistribution mismatch')

        for key,scheme in cases.items():
            schedule=[layout(scheme,rank,i,cross) for i in range(steps)]
            execute(key,schedule,xs,ys,check,stream,host,state)
            torch.cuda.synchronize()
            dist.barrier()
        order=list(cases)
        if trial=='B':
            order.reverse()
        rng=random.Random(seed)
        with (out/f'rank-{rank:02}.jsonl').open('x') as f:
            for rep in range(repeats):
                rng.shuffle(order)
                for pos,case in enumerate(order):
                    schedule=[layout(cases[case],rank,i,cross) for i in range(steps)]
                    reset()
                    torch.cuda.synchronize()
                    dist.barrier()
                    torch.cuda.synchronize()
                    base=torch.cuda.memory_allocated()
                    torch.cuda.reset_peak_memory_stats()
                    start=time.perf_counter_ns()
                    trace=execute(case,schedule,xs,ys,step,stream,host,state,True)
                    submitted=clock()
                    torch.cuda.synchronize()
                    elapsed=(time.perf_counter_ns()-start)/1000
                    trace['tail']=clock()-submitted
                    if trace['tracked']:
                        for key in ('refill','bounds'):
                            trace[key]=[[a-start,b-start] for a,b in trace[key]]
                        trace['gpu']={k:[round(1000*state['zero'].elapsed_time(e),3) for e in events]
                                      for k,events in state['events2'].items()}
                    trace['allocator']=counter()
                    peak=torch.cuda.max_memory_allocated()
                    u=verify()
                    rel=((u-ref).norm()/ref.norm()).item()
                    if not math.isfinite(rel):
                        raise ValueError('invalid relative error')
                    del u
                    row=dict(rank=rank,world=dist.get_world_size(),trial=trial,seed=seed,steps=steps,
                             cross=cross,verified=steps,rep=rep,pos=pos,case=case,buckets=sizes,rel=rel,schedule=schedule,width=width,
                             base=base,peak=peak,total=elapsed,trace=trace,pinned=sum(t.numel()*t.element_size() for t in host[0]))
                    print(json.dumps(row),file=f,flush=True)
        state['pool'].shutdown()
        dist.barrier()
    finally:
        dist.destroy_process_group()


if __name__=='__main__':
    run(Path(sys.argv[1]),sys.argv[2])
