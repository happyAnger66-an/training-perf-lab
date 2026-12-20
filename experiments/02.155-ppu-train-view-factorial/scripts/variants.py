"""Cross the forward view and backward outer product on the same 512 samples."""
import ctypes as ct
from pathlib import Path
import sys
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[2]/"02.145-ppu-train-view-boundary/scripts"))
from sweep_view import Sequence as View,Parent,MODES,STEPS,bench,init

CASES=("t_full","v_full","t_norm","v_norm")


class Sequence(View):
    def __init__(self,lib,seed,case):
        self.method=case.split('_')[1]
        lib.add_last.argtypes=[ct.c_void_p]*4
        lib.add_last.restype=None
        lib.norm_last.argtypes=[ct.c_void_p]*3+[ct.c_int]+[ct.c_void_p]*12
        lib.norm_last.restype=None
        super().__init__(lib,seed,"v512_513" if case.startswith("v") else "t512_512")

    def product(self,batch,key,stream=None):
        x,y,args=batch
        view=stream is not None and self.case.startswith("v")
        if view:
            batch=self.views[x.data_ptr()]
        u,v,params=batch
        shift=self.shifts[x.data_ptr()] if view else 0
        k=512 if self.method=="full" else 511
        Parent.product(self,(u,v,(k,*params[1:])),key,stream)
        g=self.res[shift:shift+512]
        if k==511:
            gx=g[-1]
            xx=u[shift+511]
            if stream is None:
                # Independent eager FP32 outer product includes the omitted sample.
                self.d.add_(gx.float().unsqueeze(1)*xx.float().unsqueeze(0))
            else:
                self.tail=gx.data_ptr(),xx.data_ptr()
        j=self.slot[x.data_ptr()]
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

    def chunk(self,mode,stream=None):
        for batch in self.batches[:8]:
            self.product(batch,mode,stream)
            if stream is None:
                self.update("combo")
            elif self.method=="norm":
                self.lib.norm_last(stream,*self.tail,*self.plan)
            else:
                self.lib.on_stream(stream,*self.plan)


if __name__=="__main__":
    bench(Path(sys.argv[1]),int(sys.argv[2]),CASES,Sequence)
