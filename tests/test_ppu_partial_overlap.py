"""Check the trace attribution, per-call counts and event comparisons."""
import csv
from pathlib import Path
from runpy import run_path
import tempfile
import unittest

ROOT=Path(__file__).resolve().parents[1]/"experiments/02.43-ppu-partial-overlap"
M=run_path(str(ROOT/"scripts/analyze.py"))


class PartialOverlapTests(unittest.TestCase):
    def test_replay(self):
        # Verify real kernel counts, A/B attribution and timing agreement.
        with tempfile.TemporaryDirectory() as d:
            dest=Path(d)
            M["analyze"](ROOT/"data",dest)
            for name in ("summary.csv","calls.csv","attribution.csv"):
                self.assertEqual((dest/name).read_bytes(),(ROOT/"reports"/name).read_bytes())
            with (dest/"calls.csv").open() as f:
                self.assertEqual(len(list(csv.DictReader(f))),576)
            with (dest/"attribution.csv").open() as f:
                rows=list(csv.DictReader(f))
                self.assertTrue(all(float(r["total_saved"])>0 for r in rows))
                self.assertEqual(sum(r["same_direction"]=="True" for r in rows),3)
            with (dest/"summary.csv").open() as f:
                self.assertLess(max(abs(float(r["diff_pct"])) for r in csv.DictReader(f)
                                    if r["tag"]=="both"),5)
