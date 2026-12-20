"""Narrow the packed view to one in-bounds neighboring row."""
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[2]/"02.127-ppu-train-pack/scripts"))
from stage import Sequence,MODES,init,bench

CASES=("t512","h513","v513","v544")

from runpy import run_path

dx=run_path(str(Path(__file__).resolve().parents[2]/"02.139-ppu-train-view-dx/scripts/variants.py"))
bench,Sequence=dx["bench"],dx["Sequence"]


if __name__=="__main__":
    bench(Path(sys.argv[1]),int(sys.argv[2]),CASES,Sequence)
