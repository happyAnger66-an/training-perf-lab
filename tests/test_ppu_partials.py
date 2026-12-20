"""Check the gradient accuracy, workspace and speed gates."""
import csv
from pathlib import Path
from runpy import run_path
import tempfile
import unittest

ROOT=Path(__file__).resolve().parents[1]/"experiments/02.39-ppu-dw-partials"
M=run_path(str(ROOT/"scripts/analyze.py"))


class PartialTests(unittest.TestCase):
    def test_replay(self):
        # Reproduce medians at seed, build and aggregate level.
        with tempfile.TemporaryDirectory() as d:
            dest=Path(d)
            M["analyze"](ROOT/"data",dest)
            for name in ("comparison.csv","runs.csv"):
                self.assertEqual((dest/name).read_bytes(),(ROOT/"reports"/name).read_bytes())
            with (dest/"comparison.csv").open() as f:
                rows=list(csv.DictReader(f))
            self.assertEqual(len(rows),36)
            for r in rows:
                if r["mode"].startswith("p"):
                    self.assertEqual(r["accuracy_ok"],"True")
                    self.assertEqual(int(r["changed"]),0)
                    self.assertEqual(int(r["extra_mib"]),(int(r["mode"][1])-1)*128)
                    if r["mode"]!="p1":
                        self.assertEqual(r["increment_gate"],"faster")
                if r["mode"]=="step" and r["dist"]=="cancel":
                    self.assertGreater(float(r["sample_rel"]),.19)
