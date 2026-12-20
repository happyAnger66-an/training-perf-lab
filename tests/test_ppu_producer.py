"""Check two-stream event order, complete archives and the counterfactual baseline."""
import csv
from pathlib import Path
from runpy import run_path
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]/"experiments/02.22-ppu-producer"
MODULE = run_path(str(ROOT/"scripts/analyze.py"))


class ProducerTests(unittest.TestCase):
    def test_timing(self):
        # A final write must follow the last release on every measured call.
        self.assertEqual(MODULE["timing"]([1,3,6,9,15])[-1],6)
        for v in ([1,3,2,4,5], [1,2,3,4,4], [1,2,3,4,float("nan")], [1,2,3]):
            with self.assertRaises(ValueError):
                MODULE["timing"](v)

    def test_replay(self):
        # A pack requires the fourth serial release plus one complete group.
        with tempfile.TemporaryDirectory() as d:
            dest = Path(d)
            MODULE["analyze"](ROOT/"data",dest)
            for name in ("events.csv","prediction.csv","comparison.csv"):
                self.assertEqual((dest/name).read_bytes(),(ROOT/"reports"/name).read_bytes())
            with (dest/"prediction.csv").open() as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(len(rows),6*7*3)
            with (dest/"events.csv").open() as f:
                serial = {(x["t"],x["l"],x["tag"]):float(x["g4"]) for x in csv.DictReader(f)
                          if x["mode"]=="serial"}
            with (MODULE["PREV"]/"reports/stages.csv").open() as f:
                svc = {(x["t"],x["tag"]):float(x["stage1_us"]) for x in csv.DictReader(f)
                       if x["plan"]=="4" and x["o"]=="8192"}
            for row in rows:
                if row["mode"]=="pack":
                    t,l,tag = (row[k] for k in ("t","l","tag"))
                    self.assertAlmostEqual(float(row["predicted_us"]),serial[t,l,tag]+svc[t,tag],places=5)
