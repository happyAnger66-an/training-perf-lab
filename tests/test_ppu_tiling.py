"""Check 02.7 sampled data, calculations, rendering and rejection of invalid runs."""
import csv
import json
import tempfile
import unittest
from pathlib import Path
from runpy import run_path
from xml.etree import ElementTree

ROOT = Path(__file__).resolve().parents[1] / "experiments/02.7-ppu-tiling"
MOD = run_path(str(ROOT / "scripts/analyze.py"))


class TilingTests(unittest.TestCase):
    def test_replay(self):
        # Rebuild both tables and the figure from SHA-verified original files.
        with tempfile.TemporaryDirectory() as d:
            out = Path(d)
            MOD["analyze"](ROOT / "data", out)
            for name in ("main.csv", "extended.csv"):
                self.assertEqual((out / name).read_bytes(), (ROOT / "reports" / name).read_bytes())
            run_path(str(ROOT / "scripts/plot.py"))["plot"](out / "extended.csv", out / "plot.svg")
            ElementTree.parse(out / "plot.svg")
            self.assertEqual((out / "plot.svg").read_bytes(), (ROOT / "figures/tiling.svg").read_bytes())

    def test_units(self):
        # Use per-step BF16 fragment sizes, not full matrix traffic.
        with (ROOT / "reports/extended.csv").open() as f:
            rows = list(csv.DictReader(f))
        for row in rows:
            r, c = map(int, row["tile"].split("x"))
            self.assertAlmostEqual(float(row["input_AI"]), r*c*8192/((r+c)*512), places=5)
            self.assertAlmostEqual(float(row["vs_1x1"]), float(rows[0]["ms"])/float(row["ms"]), places=5)
            self.assertAlmostEqual(float(row["tflops"]), 137.438953472/float(row["ms"]), places=5)
            self.assertAlmostEqual(float(row["runtime_limit_pct"]), 100*int(row["blocks"])/16)

    def test_duplicate_round(self):
        # An extra copy of any observation would bias the medians.
        with tempfile.TemporaryDirectory() as d:
            line = (ROOT / "data/main/run-42.jsonl").read_text().splitlines()[0]
            (Path(d) / "run-42.jsonl").write_text((line+"\n")*2)
            with self.assertRaises(AssertionError):
                MOD["parse_runs"](Path(d), [json.loads(line)["kernel"]])
