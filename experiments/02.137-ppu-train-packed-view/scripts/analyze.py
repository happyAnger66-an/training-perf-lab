"""Validate the full training trajectories using the 02.127 contract."""
from pathlib import Path
from runpy import run_path

ROOT=Path(__file__).resolve().parents[1]
M=run_path(str(ROOT.parent/"02.127-ppu-train-pack/scripts/analyze.py"))
BASE,write,LAST,check=(M[k] for k in ("BASE","write","LAST","check"))
CASES=("t512","h544","v544","h576","v576")


def analyze(data,dest):
    import json
    for f in data.glob("*/run-*.jsonl"):
        for x in map(json.loads,f.read_text().splitlines()):
            assert (x["ignored_nonzero"]>0)==x["case"].startswith("v")
    M["analyze"](data,dest,CASES,(("h544","v544"),("h576","v576")))


if __name__=="__main__":
    analyze(ROOT/"data",ROOT/"reports")
