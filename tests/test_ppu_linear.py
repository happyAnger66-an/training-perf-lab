"""Training GEMM layout checks and reproducible archive replay."""
from pathlib import Path
from runpy import run_path
import csv
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]/"experiments/02.17-ppu-linear"


class LinearTests(unittest.TestCase):
    def test_layout(self):
        # Different dimensions ensure a swapped leading dimension cannot hide.
        t,h,o = 3,5,7
        for m,n,k,ta,tb in [(t,o,h,False,True),(t,h,o,False,False),(o,h,t,True,False)]:
            lda,ldb = (k if tb else n),(m if ta else k)
            a,b = list(range(m*k)), list(range(k*n))
            for i in range(m):
                for j in range(n):
                    logical = sum(a[q*m+i if ta else i*k+q]*b[j*k+q if tb else q*n+j] for q in range(k))
                    column = sum(b[q+j*lda if tb else j+q*lda]*a[i+q*ldb if ta else q+i*ldb] for q in range(k))
                    self.assertEqual(logical,column)

    def test_threshold(self):
        mod = run_path(str(ROOT/"scripts/analyze.py"))
        self.assertEqual(mod["uses"](150,120,60),3)
        self.assertEqual(mod["uses"](150,120,20),1)
        self.assertIsNone(mod["uses"](110,120,60))

    def test_replay(self):
        with tempfile.TemporaryDirectory() as d:
            dest = Path(d)
            run_path(str(ROOT/"scripts/analyze.py"))["analyze"](ROOT/"data",dest)
            for name in ("linear.csv","seeds.csv","builds.csv"):
                self.assertEqual((dest/name).read_bytes(),(ROOT/"reports"/name).read_bytes())
            with (dest/"linear.csv").open() as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(len(rows),21)
            for row in rows:
                flops = 2*int(row["t"])*int(row["h"])*int(row["o"])
                self.assertAlmostEqual(float(row["direct_tf"]), flops/float(row["direct_us"])/1e6, places=3)
