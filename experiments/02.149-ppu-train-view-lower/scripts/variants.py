"""Run the 02.145 contract with a different set of useful and physical rows."""
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[2]/"02.145-ppu-train-view-boundary/scripts"))
from sweep_view import Sequence,MODES,bench,init

CASES=("t256_256","h256_513","v256_513","t320_320","h320_513","v320_513","t384_384","h384_513","v384_513","t416_416","h416_513","v416_513","t448_448","h448_513","v448_513")


if __name__=="__main__":
    bench(Path(sys.argv[1]),int(sys.argv[2]),CASES,Sequence)
