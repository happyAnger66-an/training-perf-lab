"""Check the gradient statistic error and delivery speedups."""
import csv
from pathlib import Path
from runpy import run_path
import tempfile
import unittest

ROOT=Path(__file__).resolve().parents[1]/"experiments/02.75-ppu-clip-vector"
M=run_path(str(ROOT/"scripts/analyze.py"))


class VectorGuardTests(unittest.TestCase):
    def test_replay(self):
        # Reproduce medians at seed, build and aggregate level.
        with tempfile.TemporaryDirectory() as d:
            dest=Path(d)
            M["analyze"](ROOT/"data",dest)
            for name in ("comparison.csv","runs.csv","precision.csv"):
                self.assertEqual((dest/name).read_bytes(),(ROOT/"reports"/name).read_bytes())
            with (dest/"comparison.csv").open() as f:
                rows=list(csv.DictReader(f))
            self.assertEqual(len(rows),9)
            for r in rows:
                self.assertAlmostEqual(float(r["guarded_speed"]),float(r["base_us"])/float(r["guarded_us"]))
            with (dest/"precision.csv").open() as f:
                d={(r["case"],r["mode"]):r for r in csv.DictReader(f)}
            self.assertTrue(all(int(v["vs64"])==0 for v in d.values() if v["mode"] in ("guarded","wide8","wide16")))
            self.assertEqual(int(d["equal","guarded"]["near"]),6)
            self.assertEqual(int(d["tie3","guarded"]["vs32"]),16646905)

    def test_strict_reference(self):
        # An incorrect direct-rounding output cannot pass a comparison to the FP32 reference alone.
        import json
        rows=map(json.loads,(ROOT/"data/measure/run-42.jsonl").read_text().splitlines())
        x=next(x for x in rows if x["mode"]=="wide16")
        M["check"](x)
        with self.assertRaises(AssertionError):
            M["check"](dict(x,vs64=1))
