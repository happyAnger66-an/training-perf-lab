"""Verify all kernel sequences and grids against the matching useful-row controls."""
from pathlib import Path
from runpy import run_path

ROOT=Path(__file__).resolve().parents[1]
M=run_path(str(ROOT.parent/"02.146-ppu-train-view-boundary-trace/scripts/analyze.py"))
TARGET=ROOT.parent/"02.149-ppu-train-view-lower"


def analyze(data,dest):
    M["analyze"](data,dest,TARGET)


if __name__=="__main__":
    analyze(ROOT/"data",ROOT/"reports")
