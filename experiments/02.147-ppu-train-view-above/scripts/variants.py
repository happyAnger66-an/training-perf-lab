"""Run the 02.145 contract with a different set of useful and physical rows."""
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[2]/"02.145-ppu-train-view-boundary/scripts"))
from sweep_view import Sequence,MODES,bench,init

CASES=("t513_513","h513_514","v513_514","t520_520","h520_521","v520_521","t544_544","h544_545","v544_545")


if __name__=="__main__":
    bench(Path(sys.argv[1]),int(sys.argv[2]),CASES,Sequence)
