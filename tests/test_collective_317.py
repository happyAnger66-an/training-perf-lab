"""Replay paired platform comparison, ratios and SVG from the exact inputs."""
from pathlib import Path
from runpy import run_path
from tempfile import TemporaryDirectory
import unittest
import xml.etree.ElementTree as ET

ROOT=Path(__file__).resolve().parents[1]/"experiments/02.317-collective-model"


class Comparison(unittest.TestCase):
    def test_replay(self):
        # Check all 112 comparisons, holdouts and valid SVG.
        with TemporaryDirectory() as tmp:
            run_path(str(ROOT/'scripts/compare.py'))['analyze'](Path(tmp))
            ET.parse(Path(tmp)/'ratio.svg')
            for name in ('ratio.svg','matched.csv','holdout.csv','errors.csv'):
                self.assertEqual((Path(tmp)/name).read_bytes(),(ROOT/'reports'/name).read_bytes())
