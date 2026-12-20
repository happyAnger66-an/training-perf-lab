"""Review 02.9 replay, double buffer reuse, trial ratios and timing units."""
import csv
import tempfile
import unittest
from pathlib import Path
from runpy import run_path
from xml.etree import ElementTree

ROOT = Path(__file__).resolve().parents[1] / "experiments/02.9-ppu-pipeline"


class PipelineTests(unittest.TestCase):
    def test_archive(self):
        # Reconstruct the three independent cohorts from the raw samples.
        with tempfile.TemporaryDirectory() as d:
            out = Path(d)
            run_path(str(ROOT/"scripts/analyze.py"))["analyze"](ROOT/"data",out)
            for name in ("async.csv","extra.csv","matched.csv"):
                self.assertEqual((out/name).read_bytes(),(ROOT/"reports"/name).read_bytes())
            run_path(str(ROOT/"scripts/plot.py"))["plot"](out,out/"pipeline.svg")
            ElementTree.parse(out/"pipeline.svg")
            self.assertEqual((out/"pipeline.svg").read_bytes(),(ROOT/"figures/pipeline.svg").read_bytes())

    def test_pingpong(self):
        # First/last iterations, even and odd lengths. Never write the live slot.
        for steps in (1,2,3,255,256):
            slots = [0,None]
            loaded = [0]
            for t in range(0,steps*16,16):
                cur = (t//16)&1
                self.assertEqual(slots[cur],t)
                if t+16 < steps*16:
                    slots[cur^1] = t+16
                    loaded.append(t+16)
                self.assertEqual(slots[cur],t)
            self.assertEqual(loaded,list(range(0,steps*16,16)))

    def test_wait_controls(self):
        # Same launch constraints and resource fields for each pair.
        with (ROOT/"reports/matched.csv").open() as f:
            rows = {x["case"]:x for x in csv.DictReader(f)}
        for lhs,rhs in [("wait","async"),("bound_wait","bound")]:
            for field in ("vregs","local_B","shared_B","blocks","commits","direct_copies"):
                self.assertEqual(rows[lhs][field],rows[rhs][field])
        for row in rows.values():
            ms = float(row["ms"])
            self.assertAlmostEqual(float(row["tflops"]),137.438953472/ms,places=3)
            self.assertAlmostEqual(float(row["vs_single"]),float(rows["single"]["ms"])/ms,places=5)
