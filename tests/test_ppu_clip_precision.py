"""Check the gradient statistic error and delivery speedups."""
import csv
from pathlib import Path
from runpy import run_path
import tempfile
import unittest

ROOT=Path(__file__).resolve().parents[1]/"experiments/02.69-ppu-dw-clip-precision"
M=run_path(str(ROOT/"scripts/analyze.py"))


class ClipPrecisionTests(unittest.TestCase):
    def test_replay(self):
        # Reproduce medians at seed, build and aggregate level.
        with tempfile.TemporaryDirectory() as d:
            dest=Path(d)
            M["analyze"](ROOT/"data",dest)
            for name in ("comparison.csv","runs.csv","precision.csv"):
                self.assertEqual((dest/name).read_bytes(),(ROOT/"reports"/name).read_bytes())
            with (dest/"comparison.csv").open() as f:
                rows=list(csv.DictReader(f))
            self.assertEqual(len(rows),12)
            for r in rows:
                self.assertAlmostEqual(float(r["tail64_speed"]),float(r["base_us"])/float(r["tail64_us"]))
            with (dest/"precision.csv").open() as f:
                d={(r["case"],r["mode"]):r for r in csv.DictReader(f)}
            for case,count in (("mixed",6797),("equal",6)):
                self.assertEqual(int(d[case,"base"]["vs32"]),count)
                self.assertEqual(int(d[case,"tail64"]["vs32"]),0)
            self.assertEqual(float(d["above","base"]["scale"]),1.)
            self.assertLess(float(d["above","tail64"]["scale"]),1.)

    def test_unwritten_scale(self):
        # The norm-only phase must also initialize the clip coefficient.
        import json
        rows=map(json.loads,(ROOT/"data/measure/run-42.jsonl").read_text().splitlines())
        x=next(x for x in rows if x["stage"]=="norm" and x["mode"]=="base")
        M["check"](x)
        with self.assertRaises(AssertionError):
            M["check"](dict(x,scale=float("nan")))
        with self.assertRaises(AssertionError):
            M["check"](dict(x,actual_bad=1))
