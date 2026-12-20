"""Reconstruct and verify the step sequence for every physical shape."""
from pathlib import Path
from runpy import run_path

ROOT=Path(__file__).resolve().parents[1]
M=run_path(str(ROOT.parent/"02.128-ppu-train-pack-trace/scripts/analyze.py"))
TARGET=ROOT.parent/"02.133-ppu-train-pack-small"
EXPECTED={"t512":(0,1,1),
          "p544":(0,0,1),
          "d544":(2,0,1),
          "f544":(1,0,1),
          "h544":(0,0,1),
          "a544":(1,0,1)}


def analyze(data,dest):
    M["analyze"](data,dest,TARGET,EXPECTED)


if __name__=="__main__":
    analyze(ROOT/"data",ROOT/"reports")
