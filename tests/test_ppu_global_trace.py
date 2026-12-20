"""Check the trace attribution, per-call counts and event comparisons."""
import csv
from pathlib import Path
from runpy import run_path
import tempfile
import unittest

ROOT=Path(__file__).resolve().parents[1]/"experiments/02.52-ppu-global-trace"
M=run_path(str(ROOT/"scripts/analyze.py"))


class GlobalTraceTests(unittest.TestCase):
    def test_replay(self):
        # Verify real kernel counts, A/B attribution and timing agreement.
        with tempfile.TemporaryDirectory() as d:
            dest=Path(d)
            M["analyze"](ROOT/"data",dest)
            for name in ("summary.csv","calls.csv","attribution.csv"):
                self.assertEqual((dest/name).read_bytes(),(ROOT/"reports"/name).read_bytes())
            with (dest/"calls.csv").open() as f:
                self.assertEqual(len(list(csv.DictReader(f))),128)
            with (dest/"attribution.csv").open() as f:
                self.assertTrue(all(r["passes"]=="True" for r in csv.DictReader(f)))
            with (dest/"summary.csv").open() as f:
                for r in csv.DictReader(f):
                    if r["mode"] in ("table","flat"):
                        self.assertEqual(float(r["post_kernels"]),3)
                    if r["p"]=="64" and r["mode"]=="loop":
                        self.assertEqual(float(r["post_kernels"]),197)
