"""Check the trace attribution, per-call counts and event comparisons."""
import csv
from pathlib import Path
from runpy import run_path
import tempfile
import unittest

ROOT=Path(__file__).resolve().parents[1]/"experiments/02.58-ppu-pack-sweep-trace"
M=run_path(str(ROOT/"scripts/analyze.py"))


class PackSweepTraceTests(unittest.TestCase):
    def test_replay(self):
        # Verify real kernel counts, A/B attribution and timing agreement.
        with tempfile.TemporaryDirectory() as d:
            dest=Path(d)
            M["analyze"](ROOT/"data",dest)
            for name in ("summary.csv","calls.csv","attribution.csv"):
                self.assertEqual((dest/name).read_bytes(),(ROOT/"reports"/name).read_bytes())
            with (dest/"calls.csv").open() as f:
                self.assertEqual(len(list(csv.DictReader(f))),480)
            with (dest/"attribution.csv").open() as f:
                for r in csv.DictReader(f):
                    self.assertLess(float(r["max_bias"]),.05)
                    if r["p"]=="4" and r["t"]=="128":
                        self.assertLess(float(r["span_saved"]),0)
                    if r["p"]=="4" and r["t"]=="1024":
                        self.assertGreater(float(r["span_saved"]),20)
                    if r["p"]=="64":
                        self.assertGreater(float(r["span_saved"]),200)
