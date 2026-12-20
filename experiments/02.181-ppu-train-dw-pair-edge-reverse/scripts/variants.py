"""Count all examples while moving R outer products into the local norm kernel."""
import ctypes as ct
from pathlib import Path
import sys
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[2]/"02.145-ppu-train-view-boundary/scripts"))
from sweep_view import Sequence as View,Parent,MODES,STEPS,bench,init

CASES=("t557_46_2","t557_46_1","t557_0","t556_45_2","t556_45_1","t556_0","t555_44_2","t555_44_1","t555_0","t551_40_2","t551_40_1","t551_0")


class Sequence(View):
    def __init__(self,lib,seed,case):
        t,self.rows,*option=map(int,case[1:].split("_"))
        self.code=self.rows*100+(option[0] if option else 0)
        assert 0<=self.rows<t
        lib.attributes.argtypes=[ct.c_int,ct.POINTER(ct.c_int)]
        lib.attributes.restype=None
        lib.norm_last.argtypes=[ct.c_int]+[ct.c_void_p]*3+[ct.c_int]+[ct.c_void_p]*12
        lib.norm_last.restype=None
        super().__init__(lib,seed,f"t{t}_{t}")
        values=(ct.c_int*4)()
        lib.attributes(self.code,values)
        self.probe.update(regs=values[0],local_bytes=values[1],shared_bytes=values[2],
                          max_threads=values[3],k=t-self.rows,rows=self.rows)

    def product(self,batch,key,stream=None):
        x,y,params=batch
        k=self.valid-self.rows
        Parent.product(self,(x,y,(k,*params[1:])),key,stream)
        g=self.res
        if self.rows:
            gx=g[k:]
            xx=x[k:]
            if stream is None:
                # Eager FP32 rank-one additions are outside timing and independent
                # of the compiled fused kernel. Add before clipping, in row order.
                gf,xf=gx.float(),xx.float()
                for r in range(self.rows):
                    self.d.add_(gf[r].unsqueeze(1)*xf[r].unsqueeze(0))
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
            elif self.rows:
                self.lib.norm_last(self.code,stream,*self.tail,*self.plan)
            else:
                self.lib.on_stream(stream,*self.plan)


if __name__=="__main__":
    bench(Path(sys.argv[1]),int(sys.argv[2]),CASES,Sequence)
