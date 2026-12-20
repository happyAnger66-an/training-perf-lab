"""Fuse compact input copies and trim zero rows from the backward GEMM."""
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[2]/"02.127-ppu-train-pack/scripts"))
from stage import Sequence,MODES,init,bench

CASES=("t512","p1024","d1024","f1024","h1024","a1024")

import ctypes as ct
from stage import Sequence as Base


class Sequence(Base):
    def prepare_buffers(self,t,h,o):
        self.variant=self.case[0]
        if self.variant in ("a","f"):
            self.case="d"+self.case[1:]
        super().prepare_buffers(t,h,o)
        self.lib.pack_pair.argtypes=[ct.c_void_p]*5
        self.lib.pack_pair.restype=None
        if self.variant in ("a","f"):
            assert all(v.data_ptr()%16==0 for v in (*self.compact,self.xbuf,self.ybuf))

    def stage(self,x,y):
        if self.variant=="d":
            return super().stage(x,y)
        a,b=self.sources[x.data_ptr()]
        self.lib.pack_pair(self.capture_stream,a.data_ptr(),b.data_ptr(),
                           self.xbuf.data_ptr(),self.ybuf.data_ptr())

    def product(self,batch,key,stream=None):
        self.capture_stream=stream
        if self.variant in ("h","a"):
            x,y,args=batch
            batch=x,y,(512,*args[1:])
        super().product(batch,key,stream)


if __name__=="__main__":
    bench(Path(sys.argv[1]),int(sys.argv[2]),CASES,Sequence)
