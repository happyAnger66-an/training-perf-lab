"""Validate the full training trajectories using the 02.127 contract."""
from pathlib import Path
from runpy import run_path

ROOT=Path(__file__).resolve().parents[1]
M=run_path(str(ROOT.parent/"02.127-ppu-train-pack/scripts/analyze.py"))
BASE,write,LAST,check=(M[k] for k in ("BASE","write","LAST","check"))
CASES=("t512","p513","p514","p516","p520","p528","p544","p576")


def analyze(data,dest):
    M["analyze"](data,dest,CASES,())


if __name__=="__main__":
    analyze(ROOT/"data",ROOT/"reports")
