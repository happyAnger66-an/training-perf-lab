"""Check the gradient statistic error and delivery speedups."""
import csv
from pathlib import Path
from runpy import run_path
import tempfile
import unittest

ROOT=Path(__file__).resolve().parents[1]/"experiments/02.71-ppu-clip-stress"
M=run_path(str(ROOT/"scripts/analyze.py"))


class ClipStressTests(unittest.TestCase):
    def test_replay(self):
        # Reproduce medians at seed, build and aggregate level.
        with tempfile.TemporaryDirectory() as d:
            dest=Path(d)
            M["analyze"](ROOT/"data",dest)
            for name in ("comparison.csv","runs.csv","precision.csv"):
                self.assertEqual((dest/name).read_bytes(),(ROOT/"reports"/name).read_bytes())
            with (dest/"comparison.csv").open() as f:
                rows=list(csv.DictReader(f))
            self.assertEqual(len(rows),10)
            for r in rows:
                self.assertAlmostEqual(float(r["tail64_speed"]),float(r["base_us"])/float(r["tail64_us"]))
            with (dest/"precision.csv").open() as f:
                d={(r["case"],r["mode"]):r for r in csv.DictReader(f)}
            self.assertEqual(int(d["packed","tail64"]["vs64"]),29377091)
            self.assertEqual(int(d["isolated","tail64"]["vs64"]),0)
            self.assertEqual(int(d["tie3","both64"]["vs32"]),0)
            self.assertEqual(int(d["tie3","both64"]["vs64"]),16646905)
            self.assertEqual(int(d["tie17","strict"]["vs32"]),16646907)
            self.assertTrue(all(int(d[c,"strict"]["vs64"])==0 for c in M["CASES"]))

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
