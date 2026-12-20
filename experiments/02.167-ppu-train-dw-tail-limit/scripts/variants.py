"""Measure compact inputs with a prescribed dW tail policy."""
from pathlib import Path
from runpy import run_path
import sys

V=run_path(str(Path(__file__).resolve().parents[2]/"02.163-ppu-train-dw-tail-sweep/scripts/variants.py"))
Sequence,bench,init,MODES=(V[k] for k in ("Sequence","bench","init","MODES"))
CASES=("t512_0","t512_16","t512_24","t512_32","t512_48","t512_64")


if __name__=="__main__":
    bench(Path(sys.argv[1]),int(sys.argv[2]),CASES,Sequence)
