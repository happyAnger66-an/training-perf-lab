"""Reconstruct and verify the step sequence for every physical shape."""
from pathlib import Path
from runpy import run_path

ROOT=Path(__file__).resolve().parents[1]
M=run_path(str(ROOT.parent/"02.128-ppu-train-pack-trace/scripts/analyze.py"))
TARGET=ROOT.parent/"02.129-ppu-train-pad-sweep"
EXPECTED={"t512":(0,1,1),
          "p544":(0,0,1),
          "p576":(0,0,1),
          "p640":(0,0,1),
          "p768":(0,0,1),
          "p896":(0,0,1),
          "p1024":(0,0,1)}


def analyze(data,dest):
    M["analyze"](data,dest,TARGET,EXPECTED)


if __name__=="__main__":
    analyze(ROOT/"data",ROOT/"reports")
