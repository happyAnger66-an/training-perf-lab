"""Fine-grained holdout with aligned and unaligned cuts."""
from pathlib import Path
from runpy import run_path

LIB=run_path(str(Path(__file__).resolve().parents[2]/'02.491-ddp-split-sweep/scripts/bench.py'))


if __name__=='__main__':
    LIB['run'](492,(2048,2432,2496,2512,2516,2528,2560,2624),'N',('loader','z001'))
