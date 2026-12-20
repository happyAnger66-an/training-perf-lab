"""Check the trace attribution, per-call counts and event comparisons."""
import csv
from pathlib import Path
from runpy import run_path
import tempfile
import unittest

ROOT=Path(__file__).resolve().parents[1]/"experiments/02.62-ppu-pack-q-trace"
M=run_path(str(ROOT/"scripts/analyze.py"))


class WeightAssemblyTraceTests(unittest.TestCase):
    def test_replay(self):
        # Verify real kernel counts, A/B attribution and timing agreement.
        with tempfile.TemporaryDirectory() as d:
            dest=Path(d)
            M["analyze"](ROOT/"data",dest)
            for name in ("summary.csv","calls.csv","attribution.csv"):
                self.assertEqual((dest/name).read_bytes(),(ROOT/"reports"/name).read_bytes())
            with (dest/"calls.csv").open() as f:
                self.assertEqual(len(list(csv.DictReader(f))),288)
            with (dest/"attribution.csv").open() as f:
                for r in csv.DictReader(f):
                    self.assertLess(float(r["max_bias"]),.05)
            with (dest/"summary.csv").open() as f:
                for r in csv.DictReader(f):
                    self.assertLessEqual(float(r["reduce_us"]),float(r["up_us"]))
                    if r["mode"] in ("wide","repack"):
                        self.assertEqual(int(r["reductions"]),0)
                    self.assertEqual(float(r["copy_us"])>0,r["mode"]=="repack")
                    if r["mode"]=="direct" and r["l"]=="256" and r["p"]=="64":
                        self.assertEqual(int(r["reductions"]),64 if r["t"]=="256" else 0)
