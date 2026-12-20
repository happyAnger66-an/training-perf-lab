"""Reuse the paired useful-row checks and timing analysis from 02.145."""
from pathlib import Path
from runpy import run_path

ROOT=Path(__file__).resolve().parents[1]
M=run_path(str(ROOT.parent/"02.163-ppu-train-dw-tail-sweep/scripts/analyze.py"))
BASE,write,LAST,check,baseline,shape=(M[k] for k in ("BASE","write","LAST","check","baseline","shape"))
CASES=("t557_46_2","t557_46_1","t557_0","t556_45_2","t556_45_1","t556_0","t555_44_2","t555_44_1","t555_0","t551_40_2","t551_40_1","t551_0")


def analyze(data,dest):
    M["analyze"](data,dest,CASES)


if __name__=="__main__":
    analyze(ROOT/"data",ROOT/"reports")
