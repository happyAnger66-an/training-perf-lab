"""Validate the full training trajectories using the 02.127 contract."""
from pathlib import Path
from runpy import run_path

ROOT=Path(__file__).resolve().parents[1]
M=run_path(str(ROOT.parent/"02.127-ppu-train-pack/scripts/analyze.py"))
BASE,write,LAST,check=(M[k] for k in ("BASE","write","LAST","check"))
CASES=("t512","p1024","d1024","f1024","h1024","a1024")


def analyze(data,dest):
    M["analyze"](data,dest,CASES,(("p1024","d1024"),("p1024","f1024"),("h1024","a1024")))


if __name__=="__main__":
    analyze(ROOT/"data",ROOT/"reports")
