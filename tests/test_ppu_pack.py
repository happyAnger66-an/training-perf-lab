import csv
from pathlib import Path
from runpy import run_path
import tempfile
import unittest

ROOT=Path(__file__).resolve().parents[1]/"experiments/02.20-ppu-pack"


class PackTests(unittest.TestCase):
    def test_replay(self):
        with tempfile.TemporaryDirectory() as d:
            dest=Path(d)
            run_path(str(ROOT/"scripts/analyze.py"))["analyze"](ROOT/"data",dest)
            for name in ("pack.csv","builds.csv","seeds.csv"):
                self.assertEqual((dest/name).read_bytes(),(ROOT/"reports"/name).read_bytes())
            with (dest/"pack.csv").open() as f:
                rows=list(csv.DictReader(f))
            self.assertEqual(len(rows),6)
            for row in rows:
                self.assertEqual(int(row["pack4_bytes"]),8*int(row["t"])*(int(row["o"])+int(row["h"])))
                self.assertAlmostEqual(float(row["pack4_ratio"]),float(row["beta_us"])/float(row["pack4_us"]),places=5)
