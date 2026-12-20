"""Verify independent conversion and four-GEMM timing reconstruction."""
import csv
from pathlib import Path
from runpy import run_path
import tempfile
import unittest

ROOT=Path(__file__).resolve().parents[1]/"experiments/02.34-ppu-cast"
M=run_path(str(ROOT/"scripts/analyze.py"))


class CastTests(unittest.TestCase):
    def test_replay(self):
        # Verify bandwidth units against the read and write payload in bytes.
        with tempfile.TemporaryDirectory() as d:
            dest=Path(d)
            M["analyze"](ROOT/"data",dest)
            for name in ("comparison.csv","runs.csv"):
                self.assertEqual((dest/name).read_bytes(),(ROOT/"reports"/name).read_bytes())
            with (dest/"comparison.csv").open() as f:
                rows=list(csv.DictReader(f))
            self.assertEqual(len(rows),9)
            for x in rows:
                self.assertAlmostEqual(float(x["logical_gbs"])*float(x["cast_us"])*1000,
                                       6*8192*4096,places=2)
