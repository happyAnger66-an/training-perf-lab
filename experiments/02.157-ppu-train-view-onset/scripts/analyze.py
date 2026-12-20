"""Reuse the paired useful-row checks and timing analysis from 02.145."""
from pathlib import Path
from runpy import run_path

ROOT=Path(__file__).resolve().parents[1]
M=run_path(str(ROOT.parent/"02.145-ppu-train-view-boundary/scripts/analyze.py"))
BASE,write,LAST,check,baseline=(M[k] for k in ("BASE","write","LAST","check","baseline"))
CASES=("t257_257","h257_513","v257_513","t272_272","h272_513","v272_513","t288_288","h288_513","v288_513","t304_304","h304_513","v304_513")


def analyze(data,dest):
    M["analyze"](data,dest,CASES)


if __name__=="__main__":
    analyze(ROOT/"data",ROOT/"reports")
