"""Run the 02.145 contract with a different set of useful and physical rows."""
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[2]/"02.145-ppu-train-view-boundary/scripts"))
from sweep_view import Sequence,MODES,bench,init

CASES=("t505_505","h505_513","v505_513","t508_508","h508_513","v508_513","t511_511","h511_513","v511_513")


if __name__=="__main__":
    bench(Path(sys.argv[1]),int(sys.argv[2]),CASES,Sequence)
