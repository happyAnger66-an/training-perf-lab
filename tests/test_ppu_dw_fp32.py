"""Check the gradient accuracy, workspace and speed gates."""
import csv
from pathlib import Path
from runpy import run_path
import tempfile
import unittest

ROOT=Path(__file__).resolve().parents[1]/"experiments/02.40-ppu-dw-fp32"
M=run_path(str(ROOT/"scripts/analyze.py"))


class FP32PartialTests(unittest.TestCase):
    def test_replay(self):
        # Reproduce medians at seed, build and aggregate level.
        with tempfile.TemporaryDirectory() as d:
            dest=Path(d)
            M["analyze"](ROOT/"data",dest)
            for name in ("comparison.csv","runs.csv"):
                self.assertEqual((dest/name).read_bytes(),(ROOT/"reports"/name).read_bytes())
            with (dest/"comparison.csv").open() as f:
                rows=list(csv.DictReader(f))
            self.assertEqual(len(rows),72)
            for r in rows:
                self.assertEqual(r["accuracy_ok"],"True")
                if r["mode"]=="pack":
                    self.assertEqual(int(r["extra_mib"]),8*int(r["t"])*(4096+int(r["o"]))//2**20)
                elif r["mode"]!="join":
                    self.assertEqual(int(r["changed"]),0)
                    self.assertEqual(int(r["extra_mib"]),(int(r["mode"][1])-1)*int(r["o"])//64)
                    if r["mode"]=="p2":
                        self.assertEqual(r["speed_gate"],"inconclusive")
                    if r["mode"]=="p4":
                        self.assertEqual(r["speed_gate"],"faster")
