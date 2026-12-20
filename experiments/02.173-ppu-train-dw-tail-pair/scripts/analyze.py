"""Reuse the paired useful-row checks and timing analysis from 02.145."""
from pathlib import Path
from runpy import run_path

ROOT=Path(__file__).resolve().parents[1]
M=run_path(str(ROOT.parent/"02.163-ppu-train-dw-tail-sweep/scripts/analyze.py"))
BASE,write,LAST,check,baseline,shape=(M[k] for k in ("BASE","write","LAST","check","baseline","shape"))
CASES=("t512_0","t512_32_1","t512_32_2","t512_48_1","t512_48_2","t512_64_1","t512_64_2")


def analyze(data,dest):
    M["analyze"](data,dest,CASES)


if __name__=="__main__":
    analyze(ROOT/"data",ROOT/"reports")
