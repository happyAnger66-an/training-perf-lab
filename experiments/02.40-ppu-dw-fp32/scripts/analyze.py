"""Apply the partial-gradient replay to six FP32-output shapes."""
from pathlib import Path
from runpy import run_path

ROOT=Path(__file__).resolve().parents[1]
M=run_path(str(ROOT.parent/"02.39-ppu-dw-partials/scripts/analyze.py"))
SHAPES=tuple((t,4096,o) for t in (128,256,1024) for o in (4096,8192))
MODES=("p1","p2","p3","p4","pack","join")


def analyze(data,dest):
    M["analyze"](data,dest,SHAPES,MODES,False)


if __name__=="__main__":
    analyze(ROOT/"data",ROOT/"reports")
