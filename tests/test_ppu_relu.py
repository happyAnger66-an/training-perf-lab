"""Validate downstream stream assignment and event-free control labels."""
import json
from pathlib import Path
from runpy import run_path
import tempfile
import unittest

ROOT=Path(__file__).resolve().parents[1]/"experiments/02.30-ppu-relu"
M=run_path(str(ROOT/"scripts/analyze.py"))


class ReluTimingTests(unittest.TestCase):
    def test_modes(self):
        # Match C++ integer IDs and keep the no-marker sentinel out of elapsed times.
        for line in (ROOT/"data/measure/events.jsonl").read_text().splitlines():
            r=json.loads(line)
            self.assertEqual(M["MODES"][r["policy_id"]],r["mode"])
            for v in r["during"]:
                self.assertEqual(v[2]==-1,r["mode"].endswith("_plain"))

    def test_replay(self):
        # The invalid first archive must never enter the analysis.
        with tempfile.TemporaryDirectory() as d:
            dest=Path(d)
            M["analyze"](ROOT/"data",dest)
            for n in ("calls.csv","builds.csv","comparison.csv"):
                self.assertEqual((dest/n).read_bytes(),(ROOT/"reports"/n).read_bytes())
            with self.assertRaises((AssertionError,KeyError)):
                M["parse"](ROOT/"excluded/data/measure",42)
