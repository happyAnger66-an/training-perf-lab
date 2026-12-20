"""Check triangle-inequality bounds and the generated comparison figure."""
import csv
from pathlib import Path
from runpy import run_path
import unittest
from xml.etree import ElementTree

ROOT=Path(__file__).resolve().parents[1]
M=run_path(str(ROOT/"scripts/plot_lt_transfer_20261220.py"))


class GradientBoundTests(unittest.TestCase):
    def test_bounds(self):
        # Check every seed, gradient, and paired unrounded error magnitude.
        rows=M["bounds"]()
        with (ROOT/"reports/gradient-bounds-20261220.csv").open() as stream:
            saved=list(csv.DictReader(stream))
        self.assertEqual(len(saved),80)
        for x,y in zip(rows,saved,strict=True):
            self.assertEqual({k:str(v) for k,v in x.items()},y)
            self.assertLessEqual(x["reference_min"],x["reference_max"])
            self.assertAlmostEqual(x["reference_min"]+x["lt_min"],x["reference_max"]-x["lt_max"])
            self.assertAlmostEqual(x["separate_min"]/x["lt_min"],x["separate_max"]/x["lt_max"])

    def test_figure(self):
        # Recreate the exact image and check its XML root.
        svg=M["figure"](M["bounds"]())
        self.assertEqual((ROOT/"reports/lt-transfer-20261220.svg").read_text(),svg)
        self.assertEqual(ElementTree.fromstring(svg).tag,"{http://www.w3.org/2000/svg}svg")
