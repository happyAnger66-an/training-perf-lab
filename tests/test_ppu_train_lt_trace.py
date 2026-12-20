"""Check the trace attribution, per-call counts and event comparisons."""
import csv
from pathlib import Path
from runpy import run_path
import tempfile
import unittest

ROOT=Path(__file__).resolve().parents[1]/"experiments/02.110-ppu-train-lt-trace"
M=run_path(str(ROOT/"scripts/analyze.py"))


class TrainLtTraceTests(unittest.TestCase):
    def test_replay(self):
        # Verify real kernel counts, A/B attribution and timing agreement.
        with tempfile.TemporaryDirectory() as d:
            dest=Path(d)
            M["analyze"](ROOT/"data",dest)
            for name in ("summary.csv","calls.csv","attribution.csv"):
                self.assertEqual((dest/name).read_bytes(),(ROOT/"reports"/name).read_bytes())
            with (dest/"calls.csv").open() as f:
                self.assertEqual(len(list(csv.DictReader(f))),2048)
            with (dest/"summary.csv").open() as f:
                rows=list(csv.DictReader(f))
            for r in rows:
                self.assertEqual(int(r["flag"]),int(abs(float(r["bias"]))>.05))
            self.assertEqual(sum(r["flag"]=="1" for r in rows if r["tag"]!="both"),4)
            self.assertEqual(sum(int(float(r["events"]))*256 for r in rows if r["tag"]!="both"),11264)
            for r in rows:
                self.assertEqual(int(float(r["events"])),5 if r["mode"].startswith("lt") else 6)
                self.assertEqual(float(r["label_copy_us"])==0,r["mode"].startswith("lt"))
                self.assertGreater(float(r["adam_us"]),0)
