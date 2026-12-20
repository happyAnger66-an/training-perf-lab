"""Test first-gradient precedence and noncommuting timing statistics."""
import csv
from pathlib import Path
from runpy import run_path
import tempfile
import unittest

ROOT=Path(__file__).resolve().parents[1]/"experiments/02.27-ppu-gradient-order"
M=run_path(str(ROOT/"scripts/analyze.py"))


class GradientOrderTests(unittest.TestCase):
    def test_first_and_last(self):
        # A fork may finish with dW or dX, but front must precede G2.
        self.assertEqual(M["check"]([1,3,4,5,2,9,8],"front_fork")[-1],9)
        self.assertEqual(M["check"]([1,3,4,5,2,8,9],"front_fork")[-1],9)
        with self.assertRaises(AssertionError):
            M["check"]([1,3,4,5,4,8,9],"front")

    def test_replay(self):
        # Every fork window is included once in the completion tally.
        with tempfile.TemporaryDirectory() as d:
            dest=Path(d)
            M["analyze"](ROOT/"data",dest)
            for name in ("choice.csv","events.csv","comparison.csv","paired.csv","order.csv"):
                self.assertEqual((dest/name).read_bytes(),(ROOT/"reports"/name).read_bytes())
            with (dest/"order.csv").open() as f:
                rows=list(csv.DictReader(f))
            self.assertEqual(sum(int(x["count"]) for x in rows),3360)
            self.assertTrue(all(int(x["w_last"])+int(x["x_last"])==7 for x in rows))
