"""Verify 02.8 replay, staging coverage, vector alignment and barrier comparisons."""
import csv
import tempfile
import unittest
from pathlib import Path
from runpy import run_path
from xml.etree import ElementTree

ROOT = Path(__file__).resolve().parents[1] / "experiments/02.8-ppu-shared"


class PpuSharedTests(unittest.TestCase):
    def test_replay(self):
        # Regenerate every table and the figure from archived measurements.
        with tempfile.TemporaryDirectory() as d:
            out = Path(d)
            run_path(str(ROOT/"scripts/analyze.py"))["analyze"](ROOT/"data", out)
            for name in ("main.csv","extra.csv","barriers.csv"):
                self.assertEqual((out/name).read_bytes(), (ROOT/"reports"/name).read_bytes())
            run_path(str(ROOT/"scripts/plot.py"))["plot"](out, ROOT/"data", out/"shared.svg")
            ElementTree.parse(out/"shared.svg")
            self.assertEqual((out/"shared.svg").read_bytes(), (ROOT/"figures/shared.svg").read_bytes())

    def test_copy(self):
        # Both input shapes, all padding levels, BF16 scalars and 16-byte vectors.
        for cols in (16,128):
            for pad in (0,8,16):
                for width in (1,8):
                    actual = []
                    for tid in range(128):
                        for p in range(0,2048,128*width):
                            row,col = divmod(p+tid*width,cols)
                            dst = row*(cols+pad)+col
                            self.assertEqual(dst % width,0)
                            self.assertLessEqual(col+width,cols)
                            actual.extend(range(dst,dst+width))
                    expected = [r*(cols+pad)+c for r in range(2048//cols) for c in range(cols)]
                    self.assertEqual(sorted(actual),expected)

    def test_barriers(self):
        # Archive-specific fingerprint comparison, not a cross-compiler requirement.
        with (ROOT/"reports/barriers.csv").open() as f:
            by_case = {r["case"]:r for r in csv.DictReader(f)}
        self.assertEqual(by_case["vec"]["sha256"],by_case["early"]["sha256"])
        self.assertNotEqual(by_case["pad8"]["sha256"],by_case["early8"]["sha256"])
        with (ROOT/"reports/extra.csv").open() as f:
            rows = {r["case"]:r for r in csv.DictReader(f)}
        for row in rows.values():
            self.assertAlmostEqual(float(row["vs_direct"]),float(rows["direct"]["ms"])/float(row["ms"]),places=5)
            self.assertAlmostEqual(float(row["tflops"]),137.438953472/float(row["ms"]),places=4)
