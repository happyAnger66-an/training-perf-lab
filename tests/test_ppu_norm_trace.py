"""Check the trace attribution, per-call counts and event comparisons."""
import csv
from pathlib import Path
from runpy import run_path
import tempfile
import unittest

ROOT=Path(__file__).resolve().parents[1]/"experiments/02.46-ppu-norm-trace"
M=run_path(str(ROOT/"scripts/analyze.py"))


class NormTraceTests(unittest.TestCase):
    def test_replay(self):
        # Verify real kernel counts, A/B attribution and timing agreement.
        with tempfile.TemporaryDirectory() as d:
            dest=Path(d)
            M["analyze"](ROOT/"data",dest)
            for name in ("summary.csv","calls.csv","attribution.csv"):
                self.assertEqual((dest/name).read_bytes(),(ROOT/"reports"/name).read_bytes())
            with (dest/"calls.csv").open() as f:
                self.assertEqual(len(list(csv.DictReader(f))),144)
            with (dest/"attribution.csv").open() as f:
                self.assertTrue(all(float(r["kernel_fraction"])>.8 for r in csv.DictReader(f)))
            with (dest/"summary.csv").open() as f:
                self.assertLess(max(abs(float(r["span_diff"])) for r in csv.DictReader(f)
                                    if r["tag"]=="both"),.05)
