"""Run the 02.145 contract with a different set of useful and physical rows."""
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[2]/"02.145-ppu-train-view-boundary/scripts"))
from sweep_view import Sequence,MODES,bench,init

CASES=("t257_257","h257_513","v257_513","t272_272","h272_513","v272_513","t288_288","h288_513","v288_513","t304_304","h304_513","v304_513")


if __name__=="__main__":
    bench(Path(sys.argv[1]),int(sys.argv[2]),CASES,Sequence)
