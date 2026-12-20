"""Reuse the paired useful-row checks and timing analysis from 02.145."""
from pathlib import Path
from runpy import run_path

ROOT=Path(__file__).resolve().parents[1]
M=run_path(str(ROOT.parent/"02.145-ppu-train-view-boundary/scripts/analyze.py"))
BASE,write,LAST,check,baseline=(M[k] for k in ("BASE","write","LAST","check","baseline"))
CASES=("t505_505","h505_513","v505_513","t508_508","h508_513","v508_513","t511_511","h511_513","v511_513")


def analyze(data,dest):
    M["analyze"](data,dest,CASES)


if __name__=="__main__":
    analyze(ROOT/"data",ROOT/"reports")
