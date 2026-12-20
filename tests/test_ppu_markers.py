"""Verify paired timestamp subtraction and strict ten-microsecond gates."""
from pathlib import Path
from runpy import run_path
import tempfile
import unittest

ROOT=Path(__file__).resolve().parents[1]/"experiments/02.29-ppu-markers"
M=run_path(str(ROOT/"scripts/analyze.py"))


class MarkerTests(unittest.TestCase):
    def test_gate(self):
        # Both builds must disagree with zero in the same direction.
        for a,b,want in [(11,10,"inconclusive"),(11,-12,"inconclusive"),
                         (11,12,"later"),(-11,-12,"earlier")]:
            self.assertEqual(M["gate"](a,b),want)

    def test_replay(self):
        # Absolute time origins must cancel within each pair.
        rows=M["parse"](ROOT/"data/measure",42)
        for calls in rows.values():
            for r in calls:
                self.assertAlmostEqual(r["first_gap"],r["g1_to_dx_event"]-r["g1_to_dx_kernel"])
        with tempfile.TemporaryDirectory() as d:
            dest=Path(d)
            M["analyze"](ROOT/"data",dest)
            for n in ("calls.csv","builds.csv","comparison.csv"):
                self.assertEqual((dest/n).read_bytes(),(ROOT/"reports"/n).read_bytes())
