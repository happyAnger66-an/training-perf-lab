"""Validate release constraints, partition enumeration and measured dW replay."""
import csv
from pathlib import Path
from runpy import run_path
import tempfile
import unittest
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[1]/"experiments/02.21-ppu-arrival"
MODULE = run_path(str(ROOT/"scripts/analyze.py"))


class ArrivalTests(unittest.TestCase):
    def test_completion(self):
        finish = MODULE["finish"]
        # A large gap leaves just the last service exposed.
        self.assertEqual(finish("1111", [2, 3, 4, 5], [0, 20, 40, 60]), 65)
        # Queueing and waiting for the last release are both required.
        self.assertEqual(finish("22", [30, 4], [0, 1, 2, 3]), 35)
        self.assertEqual(finish("4", [10], [0, 4, 6, 9]), 19)
        self.assertEqual(len(set(MODULE["PLANS"])), 8)
        self.assertTrue(all(sum(map(int, p)) == 4 for p in MODULE["PLANS"]))

    def test_reject_bad_release_or_service(self):
        # Reject out-of-order arrival, invalid cost or incomplete groups.
        for p, v, a in [("4", [1], [0,2,3,1]), ("4", [float("nan")], [0]*4),
                        ("31", [2], [0]*4), ("5", [1], [0]*4)]:
            with self.assertRaises(ValueError):
                MODULE["finish"](p, v, a)

    def test_replay(self):
        # Every shape must cover the full 5-us grid exactly once.
        with tempfile.TemporaryDirectory() as d:
            dest = Path(d)
            MODULE["analyze"](ROOT/"data",dest)
            for name in ("model.csv","stages.csv","ranges.csv"):
                self.assertEqual((dest/name).read_bytes(), (ROOT/"reports"/name).read_bytes())
            with (dest/"ranges.csv").open() as f:
                rows = list(csv.DictReader(f))
            for shape in MODULE["SHAPES"]:
                self.assertEqual([g for x in rows if tuple(int(x[k]) for k in "tho") == shape
                                  for g in range(int(x["from_us"]), int(x["to_us"])+1,5)],
                                 list(MODULE["GAPS"]))
            ET.parse(ROOT/"reports/timeline.svg")
