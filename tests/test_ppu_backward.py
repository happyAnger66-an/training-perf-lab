"""Verify completion order, layout pairing and replay for both gradients."""
import csv
from pathlib import Path
from runpy import run_path
import tempfile
import unittest

ROOT=Path(__file__).resolve().parents[1]/"experiments/02.26-ppu-backward"
M=run_path(str(ROOT/"scripts/analyze.py"))


class BackwardTests(unittest.TestCase):
    def test_critical_path(self):
        # The endpoint can be either gradient, depending on launch order.
        self.assertEqual(M["check"]([1,2,3,4,2,5,7],"defer")[-1],7)
        self.assertEqual(M["check"]([1,2,3,4,7,8,6],"w_first")[-1],8)
        for mode,v in [("pairs",[1,3,4,5,2,6,7]),("beta",[1,2,3,4,2,3,7]),
                       ("full",[1,2,3,4,3,6,7]),("head",[1,2,3,4,2,6,float("nan")])]:
            with self.assertRaises(ValueError):
                M["check"](v,mode)

    def test_replay(self):
        # All mode ratios must use the local beta, including the split layout.
        with tempfile.TemporaryDirectory() as d:
            dest=Path(d)
            M["analyze"](ROOT/"data",dest)
            for name in ("choice.csv","comparison.csv","events.csv"):
                self.assertEqual((dest/name).read_bytes(),(ROOT/"reports"/name).read_bytes())
            with (dest/"comparison.csv").open() as f:
                rows=list(csv.DictReader(f))
            self.assertEqual(len(rows),72)
            def key(x):
                return x["t"],x["l"],x["layout"]
            baseline={key(x):float(x["total_us"]) for x in rows if x["mode"]=="beta"}
            for x in rows:
                self.assertAlmostEqual(float(x["total_ratio"]),
                                       baseline[key(x)]/float(x["total_us"]),places=6)
