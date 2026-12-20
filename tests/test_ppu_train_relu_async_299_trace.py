"""Check the trace attribution, per-call counts and event comparisons."""
import csv
from pathlib import Path
from runpy import run_path
import tempfile
import unittest

ROOT=Path(__file__).resolve().parents[1]/"experiments/02.300-ppu-train-relu-async-299-trace"
M=run_path(str(ROOT/"scripts/analyze.py"))


class Sweep299TraceTests(unittest.TestCase):
    def test_replay(self):
        # Verify real kernel counts, A/B attribution and timing agreement.
        with tempfile.TemporaryDirectory() as d:
            dest=Path(d)
            M["analyze"](ROOT/"data",dest)
            for name in ("grids.csv","summary.csv","calls.csv","attribution.csv"):
                self.assertEqual((dest/name).read_bytes(),(ROOT/"reports"/name).read_bytes())
            with (dest/"calls.csv").open() as f:
                self.assertEqual(len(list(csv.DictReader(f))),6144)
            with (dest/"summary.csv").open() as f:
                rows=list(csv.DictReader(f))
            for r in rows:
                self.assertEqual(int(r["flag"]),int(abs(float(r["bias"]))>.05))
            self.assertEqual(sum(round(float(r["events"])*768) for r in rows if r["tag"]!="both"),55872)
            for row in rows:
                parts=("fwd_us","dw_us","dx_us","partial_us","finish_us","adam_us","gap_us","exposed_us")
                self.assertAlmostEqual(sum(float(row[k]) for k in parts),float(row["span_us"]))
                self.assertGreater(float(row["adam_us"]),0)
