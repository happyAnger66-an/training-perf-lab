"""Reuse the paired useful-row checks and timing analysis from 02.145."""
from pathlib import Path
from runpy import run_path

ROOT=Path(__file__).resolve().parents[1]
M=run_path(str(ROOT.parent/"02.145-ppu-train-view-boundary/scripts/analyze.py"))
BASE,write,LAST,check,baseline=(M[k] for k in ("BASE","write","LAST","check","baseline"))
CASES=("t256_256","h256_513","v256_513","t320_320","h320_513","v320_513","t384_384","h384_513","v384_513","t416_416","h416_513","v416_513","t448_448","h448_513","v448_513")


def analyze(data,dest):
    M["analyze"](data,dest,CASES)


if __name__=="__main__":
    analyze(ROOT/"data",ROOT/"reports")
