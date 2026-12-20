"""Test dynamic staging at the first fast physical row count."""
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[2]/"02.127-ppu-train-pack/scripts"))
from stage import Sequence,MODES,init,bench

CASES=("t512","p544","d544","f544","h544","a544")

sys.path.insert(0,str(Path(__file__).resolve().parents[2]/"02.131-ppu-train-pack-fused/scripts"))
from runpy import run_path

Packed=run_path(str(Path(sys.path[0])/"variants.py"))["Sequence"]

Sequence=Packed

if __name__=="__main__":
    bench(Path(sys.argv[1]),int(sys.argv[2]),CASES,Sequence)
