"""Verify four-way microbatch splitting and grad accumulation timings."""
import csv
import tempfile
import unittest
from pathlib import Path
from runpy import run_path

ROOT=Path(__file__).resolve().parents[1]/"experiments/02.18-ppu-dw"


class WeightGradTests(unittest.TestCase):
    def test_offsets(self):
        t,h,o=3,5,7
        x=list(range(4*t*h))
        g=[j-20 for j in range(4*t*o)]
        for i in range(o):
            for j in range(h):
                joined=sum(g[q*o+i]*x[q*h+j] for q in range(4*t))
                partial=[sum(g[b*t*o+q*o+i]*x[b*t*h+q*h+j] for q in range(t)) for b in range(4)]
                self.assertEqual(joined,sum(partial))

    def test_replay(self):
        with tempfile.TemporaryDirectory() as d:
            dest=Path(d)
            run_path(str(ROOT/"scripts/analyze.py"))["analyze"](ROOT/"data",dest)
            for name in ("dw.csv","builds.csv","seeds.csv"):
                self.assertEqual((dest/name).read_bytes(),(ROOT/"reports"/name).read_bytes())
            with (dest/"dw.csv").open() as f:
                rows=list(csv.DictReader(f))
            self.assertEqual(len(rows),6)
            for row in rows:
                t,h,o=[int(row[d]) for d in ("t","h","o")]
                self.assertEqual(int(row["tmp_bytes"]),4*h*o)
                self.assertAlmostEqual(float(row["beta_ratio"]),float(row["separate_us"])/float(row["beta_us"]),places=5)
                self.assertAlmostEqual(float(row["beta_tf"]),8*t*h*o/float(row["beta_us"])/1e6,places=3)
