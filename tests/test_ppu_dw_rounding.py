"""Validate output-only rounding models and archived dW precision results."""
from pathlib import Path
from runpy import run_path
import tempfile
import unittest

ROOT=Path(__file__).resolve().parents[1]/"experiments/02.32-ppu-dw-rounding"
M=run_path(str(ROOT/"scripts/analyze.py"))


class RoundingTests(unittest.TestCase):
    def test_rounding(self):
        # BF16 spacing at one is 1/128, so both half-way cases target an even bit.
        self.assertEqual(M["bf"](1+1/256),1)
        self.assertEqual(M["bf"](1+3/256),1+2/128)
        self.assertEqual(M["bf"](-1-1/256),-1)
        self.assertEqual(M["bf"](2**-134),0)
        with self.assertRaises(ValueError):
            M["bf"](float("nan"))

    def test_between_calls(self):
        # Rounding a subtotal can erase a small contribution before cancellation.
        values=[1,1/512,-1,0]
        self.assertEqual(M["simulated"](values,"beta16"),0)
        self.assertEqual(M["simulated"](values,"join16"),1/512)
        self.assertEqual(M["simulated"](values,"reorder16"),1/512)

    def test_replay(self):
        # Recompute FP64 sample errors and timing gates with both independent builds.
        with tempfile.TemporaryDirectory() as d:
            dest=Path(d)
            M["analyze"](ROOT/"data",dest)
            for name in ("comparison.csv","runs.csv"):
                self.assertEqual((dest/name).read_bytes(),(ROOT/"reports"/name).read_bytes())
