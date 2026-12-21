"""Check all same-device overlaps and relative traces."""
import csv
from pathlib import Path
from runpy import run_path
from tempfile import TemporaryDirectory
import unittest
import xml.etree.ElementTree as ET

ROOT=Path(__file__).resolve().parents[1]/'experiments/02.322-overlap-trace'


class Traces(unittest.TestCase):
    def test_replay(self):
        # Serialized runs cannot overlap, concurrent runs have positive medians.
        with TemporaryDirectory() as d:
            run_path(str(ROOT/'scripts/analyze.py'))['main'](Path(d))
            summary=Path(d)/'summary.csv'
            self.assertEqual(summary.read_bytes(),(ROOT/'reports/summary.csv').read_bytes())
            rows=list(csv.DictReader(summary.read_text().splitlines()))
            self.assertEqual(len(rows),24)
            self.assertTrue(all((float(r['intersection_us'])>0)==(r['mode']=='async') for r in rows))
            run_path(str(ROOT/'scripts/plot.py'))['plot'](Path(d)/'timeline.svg')
            ET.parse(Path(d)/'timeline.svg')
            self.assertEqual((Path(d)/'timeline.svg').read_bytes(),(ROOT/'reports/timeline.svg').read_bytes())
