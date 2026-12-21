"""Check the 02.315 H200 example, window protocol, and archived NCCL sweep."""
from pathlib import Path
from runpy import run_path
from tempfile import TemporaryDirectory
import unittest

ROOT = Path(__file__).resolve().parents[1]/"experiments/02.315-h200-nccl"
A = run_path(str(ROOT/"scripts/analyze.py"))


class NCCLTests(unittest.TestCase):
    def test_quiz(self):
        # The denominator is time per complete AllReduce, numerator is the full tensor.
        alg, bus = A["metrics"](4, "all_reduce", 300_000_000, 1200)
        self.assertEqual((alg, bus), (250, 375))
        self.assertAlmostEqual(bus/450, 5/6)
        self.assertEqual(A["metrics"](4, "reduce_scatter", 300_000_000, 1200), (250, 187.5))

    def test_windows(self):
        # Alternating slow ranks must not be averaged away.
        self.assertEqual(A["slowest"]([[8,2,2],[2,9,2]]), [8,9,2])

    def test_fit(self):
        # A synthetic 200 GB/s curve with 10 us intercept.
        records = [dict(size=s, us=10+s/200000, pct450=50, n=4, trial="A") for s in A["SIZES"]]
        fit = A["fit"](records)
        self.assertAlmostEqual(fit["alg_GBs"], 200)
        self.assertAlmostEqual(fit["alpha_us"], 10)
        self.assertEqual(fit["first90_bytes"], "")

    def test_replay(self):
        # Verify rank completeness and checksums before comparing each table.
        with TemporaryDirectory() as tmp:
            A["replay"](ROOT/"data", Path(tmp))
            for name in ("comparison.csv", "summary.csv", "fits.csv"):
                self.assertEqual((Path(tmp)/name).read_bytes(), (ROOT/"reports"/name).read_bytes())
            self.assertEqual(len((Path(tmp)/"summary.csv").read_text().splitlines()), 341)
