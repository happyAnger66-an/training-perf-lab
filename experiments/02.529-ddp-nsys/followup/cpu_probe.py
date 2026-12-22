"""Isolate CPU frame teardown using the original 16-layer forward and loss."""
import csv
from pathlib import Path
import random
from runpy import run_path
import sys
from time import perf_counter_ns as clock
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
LAB = run_path(str(ROOT.parent/'02.468-ddp-bucket-pipeline/scripts/bench.py'))


class CPUModel(LAB['Network']):
    def __init__(self,width):
        nn.Module.__init__(self)
        self.layers = nn.ModuleList(nn.Linear(width,width,bias=False) for _ in range(16))


def probe(width,rows,blocks):
    torch.manual_seed(529)
    net = CPUModel(width)
    optim = torch.optim.SGD(net.parameters(),lr=.1,foreach=False)
    initial = [p.detach().clone() for p in net.parameters()]
    x = torch.randn(rows,width).bfloat16()
    y = torch.randn(rows,width)

    def step(mode):
        optim.zero_grad(set_to_none=True)
        loss = LAB['OBJ']['objective']('manual',net(x),y)/(rows*width)
        loss.backward()
        optim.step()
        # Construct each reference before timing. Only graph ownership changes.
        if mode=='loss':
            keep = loss
        elif mode=='node':
            keep = loss.grad_fn
        elif mode=='detached':
            keep = loss.detach()
        else:
            keep = None
        return keep,clock()

    rng = random.Random(529)
    order = ['normal','loss','node','detached']
    reference = None
    for rep in range(-4,blocks):
        rng.shuffle(order)
        for pos,mode in enumerate(order):
            with torch.no_grad():
                for p,base in zip(net.parameters(),initial,strict=True):
                    p.copy_(base)
            keep,t0 = step(mode)
            t1 = clock()
            del keep
            t2 = clock()
            result = torch.cat([p.detach().flatten() for p in net.parameters()])
            if reference is None:
                reference = result
                assert result.isfinite().all() and not torch.equal(result,torch.cat([p.flatten() for p in initial]))
            if not torch.equal(reference,result):
                raise ValueError('parameter mismatch')
            if rep>=0:
                yield [torch.__version__,width,rows,rep,pos,mode,t1-t0,t2-t1]


if __name__=='__main__':
    torch.set_num_threads(1)
    writer = csv.writer(sys.stdout,lineterminator='\n')
    writer.writerow(['torch','width','rows','rep','pos','mode','return_ns','release_ns'])
    for size in [(64,32),(128,64)]:
        writer.writerows(probe(*size,64))
