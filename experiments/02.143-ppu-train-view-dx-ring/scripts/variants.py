"""Retain all eight dX tensors and verify each batch of a graph replay."""
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[2]/"02.127-ppu-train-pack/scripts"))
from stage import Sequence,MODES,init,bench

CASES=("t512","h513","v513")

import torch
from runpy import run_path
from condition import STEPS

view=run_path(str(Path(__file__).resolve().parents[2]/"02.137-ppu-train-packed-view/scripts/variants.py"))
bench=view["bench"]


class Sequence(view["Sequence"]):
    def prepare_buffers(self,t,h,o):
        super().prepare_buffers(t,h,o)
        self.dx=self.low.new_empty(8,512,h)
        self.slot={x.data_ptr():j for j,(x,_,_) in enumerate(self.batches[:8])}
        self.errors=[]
        self.dx_refs={}
        self.shifts={x.data_ptr():(self.extra if j==7 else 0)
                     for j,(x,_,_) in enumerate(self.batches[:8])}

    def product(self,batch,key,stream=None):
        super().product(batch,key,stream)
        shift=self.shifts[batch[0].data_ptr()] if stream is not None and self.case.startswith("v") else 0
        g=self.res[shift:shift+512]
        j=self.slot[batch[0].data_ptr()]
        torch.mm(g,self.low,out=self.dx[j])
        if stream is None and key=="lt":
            i=int(self.step.item())+1
            assert j==(i-1)%8
            if i+7-j in STEPS:
                if j==0:
                    self.errors=[]
                ref=g.cpu().double()@self.low.cpu().double()
                err=float(torch.linalg.vector_norm(self.dx[j].cpu().double()-ref)/torch.linalg.vector_norm(ref))
                assert err<.01
                self.errors.append(err)
                if j==7:
                    assert len(self.errors)==8
                    self.dx_refs[i]=(self.dx.clone(),max(self.errors))

    def verify(self,mode):
        refs=self.inspect(mode)
        self.reset()
        checks=[]
        if not hasattr(self,"weights"):
            self.weights={}
        for i in range(8,len(self.batches)+1,8):
            self.graphs[mode].replay()
            if i not in STEPS:
                continue
            self.addresses()
            data,saved=refs[i]
            dx,err=self.dx_refs[i]
            assert torch.equal(self.dx.view(torch.int16),dx.view(torch.int16))
            data.update(dx_rel=err,dx_checked=self.dx.numel(),dx_diff=0)
            for x,y in zip((*self.states,self.d,self.low),saved,strict=True):
                assert torch.equal(x.reshape(-1).view(torch.uint8),y.reshape(-1).view(torch.uint8))
                assert torch.isfinite(x).all()
            assert self.step.item()==i and self.v.min()>=0
            assert torch.equal(self.low.view(torch.int16),self.w.bfloat16().view(torch.int16))
            train,test=self.losses()
            self.weights[mode,i]=self.w.cpu().double()
            checks.append(dict(**data,**self.components(),step=int(self.step.item()),checked=self.d.numel(),
                               start=self.start,train=train,test=test,low_self=0,byte_diff=0))
        assert torch.equal(self.y.cpu(),self.labels)
        return checks



if __name__=="__main__":
    bench(Path(sys.argv[1]),int(sys.argv[2]),CASES,Sequence)
