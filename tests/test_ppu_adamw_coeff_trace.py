"""Check the trace attribution, per-call counts and event comparisons."""
import csv
from pathlib import Path
from runpy import run_path
import tempfile
import unittest

ROOT=Path(__file__).resolve().parents[1]/"experiments/02.96-ppu-adamw-coeff-trace"
M=run_path(str(ROOT/"scripts/analyze.py"))


class AdamCoeffTraceTests(unittest.TestCase):
    def test_replay(self):
        # Verify real kernel counts, A/B attribution and timing agreement.
        with tempfile.TemporaryDirectory() as d:
            dest=Path(d)
            M["analyze"](ROOT/"data",dest)
            for name in ("summary.csv","calls.csv","attribution.csv"):
                self.assertEqual((dest/name).read_bytes(),(ROOT/"reports"/name).read_bytes())
            with (dest/"calls.csv").open() as f:
                self.assertEqual(len(list(csv.DictReader(f))),2560)
            with (dest/"summary.csv").open() as f:
                rows=list(csv.DictReader(f))
            for r in rows:
                self.assertEqual(int(r["flag"]),int(abs(float(r["bias"]))>.05))
            self.assertEqual(sum(r["flag"]=="1" for r in rows if r["tag"]!="both"),19)
            self.assertEqual(sum(int(float(r["events"]))*128 for r in rows if r["tag"]!="both"),11776)
            for r in rows:
                self.assertEqual(int(float(r["events"])),4 if r["mode"] in ("join","combo") else 5)
                self.assertEqual(float(r["step_us"])==0,r["mode"] in ("join","combo"))
                self.assertGreater(float(r["adam_us"]),0)
