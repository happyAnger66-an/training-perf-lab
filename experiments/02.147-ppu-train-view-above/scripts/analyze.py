"""Reuse the paired useful-row checks and timing analysis from 02.145."""
from pathlib import Path
from runpy import run_path

ROOT=Path(__file__).resolve().parents[1]
M=run_path(str(ROOT.parent/"02.145-ppu-train-view-boundary/scripts/analyze.py"))
BASE,write,LAST,check,baseline=(M[k] for k in ("BASE","write","LAST","check","baseline"))
CASES=("t513_513","h513_514","v513_514","t520_520","h520_521","v520_521","t544_544","h544_545","v544_545")


def analyze(data,dest):
    M["analyze"](data,dest,CASES)


if __name__=="__main__":
    analyze(ROOT/"data",ROOT/"reports")
