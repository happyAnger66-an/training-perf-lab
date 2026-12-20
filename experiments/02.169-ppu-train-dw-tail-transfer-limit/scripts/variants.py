"""Measure compact inputs with a prescribed dW tail policy."""
from pathlib import Path
from runpy import run_path
import sys

V=run_path(str(Path(__file__).resolve().parents[2]/"02.163-ppu-train-dw-tail-sweep/scripts/variants.py"))
Sequence,bench,init,MODES=(V[k] for k in ("Sequence","bench","init","MODES"))
CASES=("t535_0","t535_24","t543_0","t543_32","t559_0","t559_48","t575_0","t575_64")


if __name__=="__main__":
    bench(Path(sys.argv[1]),int(sys.argv[2]),CASES,Sequence)
