"""Cross over the two lesson protocols on the same GPU."""
import sys

from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "01-gemm" / "scripts"))
import gemm
from roofline import idle_check

if __name__ == "__main__":
    idle_check(0)
    protocols = [(64, 100), (500, 200)]
    for i in range(5):
        for warmup, count in (protocols if i % 2 == 0 else reversed(protocols)):
            idle_check(1)
            sys.argv = ["gemm.py", "--warmup", str(warmup), "--repeat", str(count)]
            gemm.main()
            idle_check(1)
