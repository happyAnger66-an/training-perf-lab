"""Measure compact inputs with a prescribed dW tail policy."""
from pathlib import Path
from runpy import run_path
import sys

V=run_path(str(Path(__file__).resolve().parents[2]/"02.163-ppu-train-dw-tail-sweep/scripts/variants.py"))
Sequence,bench,init,MODES=(V[k] for k in ("Sequence","bench","init","MODES"))
CASES=("t551_0","t551_40","t555_0","t555_44","t556_0","t556_45","t557_0","t557_46")


if __name__=="__main__":
    bench(Path(sys.argv[1]),int(sys.argv[2]),CASES,Sequence)
