"""Reuse the paired useful-row checks and timing analysis from 02.145."""
from pathlib import Path
from runpy import run_path

ROOT=Path(__file__).resolve().parents[1]
M=run_path(str(ROOT.parent/"02.163-ppu-train-dw-tail-sweep/scripts/analyze.py"))
BASE,write,LAST,check,baseline,shape=(M[k] for k in ("BASE","write","LAST","check","baseline","shape"))
CASES=("t512_0","t512_16","t512_24","t512_32","t512_48","t512_64")


def analyze(data,dest):
    M["analyze"](data,dest,CASES)


if __name__=="__main__":
    analyze(ROOT/"data",ROOT/"reports")
