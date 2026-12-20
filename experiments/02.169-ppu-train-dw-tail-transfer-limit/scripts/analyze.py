"""Reuse the paired useful-row checks and timing analysis from 02.145."""
from pathlib import Path
from runpy import run_path

ROOT=Path(__file__).resolve().parents[1]
M=run_path(str(ROOT.parent/"02.163-ppu-train-dw-tail-sweep/scripts/analyze.py"))
BASE,write,LAST,check,baseline,shape=(M[k] for k in ("BASE","write","LAST","check","baseline","shape"))
CASES=("t535_0","t535_24","t543_0","t543_32","t559_0","t559_48","t575_0","t575_64")


def analyze(data,dest):
    M["analyze"](data,dest,CASES)


if __name__=="__main__":
    analyze(ROOT/"data",ROOT/"reports")
